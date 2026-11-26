#include "../agents/agent.h"
#include "../core/callbreak.h"
#include "../nn/nn.h"
#include "encoder.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#include <direct.h>
#define CB_MKDIR(path) _mkdir(path)
#else
#include <sys/stat.h>
#define CB_MKDIR(path) mkdir((path), 0755)
#endif

#define STEPS_PER_ROUND  14 /* 1 bid + 13 cards */
#define POOL_MAX         8
#define TRAIN_META_MAGIC 0x4342544DU /* "CBTM" */
#define TRAIN_META_VER   1

typedef struct {
    float obs[CB_OBS_DIM];
    uint8_t mask[CB_ACTION_DIM];
    int action;
    float prob;  /* pi_old(a|s), ready for PPO importance ratio */
    float value; /* V_old(s) */
} Transition;

typedef struct {
    uint32_t magic;
    int32_t version;
    int32_t total_rounds_trained;
    int32_t pool_count;
    int32_t pool_cursor;
    int32_t reserved;
    uint64_t train_rng;
} TrainMeta;

typedef struct {
    int total_rounds;
    int warmup_rounds;
    bool warmup_explicit;
    int batch_rounds;
    int log_every;
    int ckpt_every;
    float lr;
    float ent_coef;
    float value_coef;
    float max_grad_norm;
    uint64_t seed;
    const char *out_path;
    const char *resume_path;
    bool resume_explicit;
    bool fresh;
} TrainConfig;

static bool file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (f != NULL) {
        fclose(f);
        return true;
    }
    return false;
}

static bool save_train_meta(const char *path, int total_rounds_trained,
                            int pool_count, int pool_cursor, uint64_t train_rng) {
    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        return false;
    }
    TrainMeta meta;
    meta.magic = TRAIN_META_MAGIC;
    meta.version = TRAIN_META_VER;
    meta.total_rounds_trained = (int32_t)total_rounds_trained;
    meta.pool_count = (int32_t)pool_count;
    meta.pool_cursor = (int32_t)pool_cursor;
    meta.reserved = 0;
    meta.train_rng = train_rng;
    bool ok = (fwrite(&meta, sizeof(meta), 1, f) == 1);
    fclose(f);
    return ok;
}

static bool load_train_meta(const char *path, int *total_rounds_out,
                            int *pool_count_out, int *pool_cursor_out, uint64_t *train_rng_out) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return false;
    }
    TrainMeta meta;
    bool ok = (fread(&meta, sizeof(meta), 1, f) == 1) &&
              (meta.magic == TRAIN_META_MAGIC) &&
              (meta.version == TRAIN_META_VER);
    fclose(f);
    if (!ok) {
        return false;
    }
    *total_rounds_out = (int)meta.total_rounds_trained;
    *pool_count_out = (int)meta.pool_count;
    *pool_cursor_out = (int)meta.pool_cursor;
    *train_rng_out = meta.train_rng;
    return true;
}

static void make_sidecar_paths(const char *model_path, char *adam_path, size_t adam_sz,
                               char *meta_path, size_t meta_sz) {
    snprintf(adam_path, adam_sz, "%s.adam", model_path);
    snprintf(meta_path, meta_sz, "%s.meta", model_path);
}

static void parse_args(int argc, char **argv, TrainConfig *cfg) {
    cfg->total_rounds = 10000;
    cfg->warmup_rounds = -1;
    cfg->warmup_explicit = false;
    cfg->batch_rounds = 8;
    cfg->log_every = 1000;
    cfg->ckpt_every = 500;
    cfg->lr = 3e-4f;
    cfg->ent_coef = 0.02f;
    cfg->value_coef = 0.5f;
    cfg->max_grad_norm = 1.0f;
    cfg->seed = UINT64_C(0x5EED20261125);
    cfg->out_path = "models/callbreak_latest.bin";
    cfg->resume_path = NULL;
    cfg->resume_explicit = false;
    cfg->fresh = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
            cfg->total_rounds = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            cfg->warmup_rounds = atoi(argv[++i]);
            cfg->warmup_explicit = true;
        } else if (strcmp(argv[i], "--batch") == 0 && i + 1 < argc) {
            cfg->batch_rounds = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--lr") == 0 && i + 1 < argc) {
            cfg->lr = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--ent") == 0 && i + 1 < argc) {
            cfg->ent_coef = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            cfg->seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            cfg->out_path = argv[++i];
        } else if (strcmp(argv[i], "--resume") == 0) {
            cfg->resume_explicit = true;
            if (i + 1 < argc && strncmp(argv[i + 1], "--", 2) != 0) {
                cfg->resume_path = argv[++i];
            }
        } else if (strcmp(argv[i], "--fresh") == 0) {
            cfg->fresh = true;
        }
    }

    if (cfg->total_rounds < 1) {
        cfg->total_rounds = 1;
    }
    if (cfg->batch_rounds < 1) {
        cfg->batch_rounds = 1;
    }
    if (cfg->resume_explicit && cfg->resume_path == NULL) {
        cfg->resume_path = cfg->out_path;
    }
}

static int select_nn_action(PolicyValueNet *net, const CallbreakState *state, int player,
                            uint64_t *rng, bool sample, Transition *tr_out) {
    float obs[CB_OBS_DIM];
    uint8_t mask[CB_ACTION_DIM];
    float probs[CB_ACTION_DIM];
    float value = 0.0f;

    cb_encode_obs(state, player, obs);
    cb_encode_legal_mask(state, mask);
    nn_net_forward(net, obs, mask, probs, &value);

    int action = sample
                     ? nn_sample_action(probs, mask, CB_ACTION_DIM, rng)
                     : nn_masked_argmax(probs, mask, CB_ACTION_DIM);

    if (tr_out != NULL) {
        memcpy(tr_out->obs, obs, sizeof(obs));
        memcpy(tr_out->mask, mask, sizeof(mask));
        tr_out->action = action;
        tr_out->prob = probs[action];
        tr_out->value = value;
    }

    return action;
}

static int is_finite_float(float x) {
    return isfinite((double)x);
}

static bool save_checkpoint_bundle(const char *out_path, const char *adam_path, const char *meta_path,
                                   const PolicyValueNet *learner, int total_rounds_trained,
                                   int pool_count, int pool_cursor, uint64_t train_rng) {
    bool ok_w = nn_save(out_path, learner);
    bool ok_a = nn_save_adam(adam_path, learner);
    bool ok_m = save_train_meta(meta_path, total_rounds_trained, pool_count, pool_cursor, train_rng);
    return ok_w && ok_a && ok_m;
}

int main(int argc, char **argv) {
    TrainConfig cfg;
    parse_args(argc, argv, &cfg);

    CB_MKDIR("models");

    PolicyValueNet learner;
    if (!nn_net_init(&learner, cfg.seed)) {
        fprintf(stderr, "Failed to initialize PolicyValueNet.\n");
        return 1;
    }

    PolicyValueNet pool[POOL_MAX];
    memset(pool, 0, sizeof(pool));
    int pool_count = 0;
    int pool_cursor = 0;
    int start_round = 0;
    uint64_t train_rng = cfg.seed ^ UINT64_C(0x9E3779B97F4A7C15);

    const char *load_path = NULL;
    if (!cfg.fresh) {
        if (cfg.resume_explicit) {
            load_path = cfg.resume_path;
        } else if (file_exists(cfg.out_path)) {
            load_path = cfg.out_path;
        }
    }

    bool resumed = false;
    if (load_path != NULL) {
        if (!nn_load(load_path, &learner)) {
            fprintf(stderr, "Failed to load checkpoint '%s'.\n", load_path);
            nn_net_free(&learner);
            return 1;
        }
        resumed = true;

        char load_adam[512], load_meta[512];
        make_sidecar_paths(load_path, load_adam, sizeof(load_adam), load_meta, sizeof(load_meta));
        if (!nn_load_adam(load_adam, &learner)) {
            fprintf(stderr, "Note: '%s' not found; starting with fresh Adam moments.\n", load_adam);
        }
        if (load_train_meta(load_meta, &start_round, &pool_count, &pool_cursor, &train_rng)) {
            if (pool_count > POOL_MAX) {
                pool_count = POOL_MAX;
            }
            if (pool_count < 0) {
                pool_count = 0;
            }
            if (pool_cursor < 0 || pool_cursor >= POOL_MAX) {
                pool_cursor = 0;
            }
            int loaded_pool = 0;
            for (int i = 0; i < pool_count; ++i) {
                char ckpt_path[128];
                snprintf(ckpt_path, sizeof(ckpt_path), "models/ckpt_%d.bin", i);
                if (nn_load(ckpt_path, &pool[loaded_pool])) {
                    loaded_pool++;
                }
            }
            pool_count = loaded_pool;
            if (pool_count == 0) {
                pool_cursor = 0;
            } else {
                pool_cursor %= POOL_MAX;
            }
        }
    }

    if (!cfg.warmup_explicit) {
        if (resumed) {
            cfg.warmup_rounds = (pool_count > 0) ? 0 : (cfg.total_rounds / 2);
        } else {
            cfg.warmup_rounds = cfg.total_rounds / 2;
        }
    }

    char out_adam[512], out_meta[512];
    make_sidecar_paths(cfg.out_path, out_adam, sizeof(out_adam), out_meta, sizeof(out_meta));

    CallbreakAgent random_bots[CB_NUM_PLAYERS];
    for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
        cb_random_bot_init(&random_bots[p], "RandomBot",
                           cfg.seed ^ (UINT64_C(0x1111111111111111) * (uint64_t)(p + 1)));
    }

    Transition *batch_traj = (Transition *)calloc((size_t)cfg.batch_rounds * STEPS_PER_ROUND, sizeof(Transition));
    float *batch_rewards = (float *)calloc((size_t)cfg.batch_rounds, sizeof(float));
    if (!batch_traj || !batch_rewards) {
        fprintf(stderr, "Failed to allocate trajectory batch buffer.\n");
        free(batch_traj);
        free(batch_rewards);
        for (int i = 0; i < pool_count; ++i) {
            nn_net_free(&pool[i]);
        }
        nn_net_free(&learner);
        return 1;
    }

    int batch_fill = 0;
    long long illegal_moves = 0;
    long long nan_errors = 0;

    int win_wins = 0;
    double win_bids = 0.0;
    double win_tricks = 0.0;
    double win_scores = 0.0;
    double win_rewards = 0.0;
    double win_ploss = 0.0;
    double win_vloss = 0.0;
    double win_entropy = 0.0;
    int win_updates = 0;
    int win_rounds = 0;

    clock_t start_t = clock();

    printf("Callbreak A2C Trainer\n");
    printf("=====================\n");
    if (resumed) {
        printf("Resumed from: %s (round %d, adam_step %d, pool %d)\n",
               load_path, start_round, learner.adam_step_count, pool_count);
    } else {
        printf("Starting fresh training run\n");
    }
    printf("Session rounds: %d (global %d -> %d) | Warmup: %d | Batch: %d | LR: %.2e | Ent: %.3f\n",
           cfg.total_rounds, start_round + 1, start_round + cfg.total_rounds,
           cfg.warmup_rounds, cfg.batch_rounds, cfg.lr, cfg.ent_coef);

    int last_global_round = start_round;
    for (int step = 1; step <= cfg.total_rounds; ++step) {
        int global_round = start_round + step;
        last_global_round = global_round;

        bool use_self_play = (step > cfg.warmup_rounds) && (pool_count > 0);
        int opp_idx[CB_NUM_PLAYERS];
        for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
            opp_idx[p] = (pool_count > 0) ? (int)cb_rng_range(&train_rng, (uint32_t)pool_count) : 0;
        }

        CallbreakState state;
        uint64_t round_seed = cfg.seed ^ (UINT64_C(0xBF58476D1CE4E5B9) * (uint64_t)global_round);
        cb_init_match(&state, 1, round_seed);
        state.dealer = (global_round - 1) % CB_NUM_PLAYERS;
        cb_start_round(&state);

        int learner_seat = 0;
        Transition *traj = &batch_traj[batch_fill * STEPS_PER_ROUND];
        int step_count = 0;

        while (state.phase != CB_PHASE_ROUND_OVER && state.phase != CB_PHASE_MATCH_OVER) {
            int p = state.current_player;
            if (state.phase == CB_PHASE_BIDDING) {
                int bid = 1;
                if (p == learner_seat) {
                    Transition tr;
                    int action = select_nn_action(&learner, &state, p, &train_rng, true, &tr);
                    if (!is_finite_float(tr.prob) || !is_finite_float(tr.value)) {
                        nan_errors++;
                    }
                    if (step_count < STEPS_PER_ROUND) {
                        traj[step_count++] = tr;
                    }
                    bid = cb_action_to_bid(action);
                    win_bids += (double)bid;
                } else if (use_self_play) {
                    int action = select_nn_action(&pool[opp_idx[p]], &state, p, &train_rng, true, NULL);
                    bid = cb_action_to_bid(action);
                } else {
                    bid = random_bots[p].choose_bid(&random_bots[p], &state, cb_get_legal_bids(&state));
                }

                if (!cb_apply_bid(&state, bid)) {
                    illegal_moves++;
                    break;
                }
            } else if (state.phase == CB_PHASE_PLAYING) {
                int card = 0;
                if (p == learner_seat) {
                    Transition tr;
                    int action = select_nn_action(&learner, &state, p, &train_rng, true, &tr);
                    if (!is_finite_float(tr.prob) || !is_finite_float(tr.value)) {
                        nan_errors++;
                    }
                    if (step_count < STEPS_PER_ROUND) {
                        traj[step_count++] = tr;
                    }
                    card = cb_action_to_card(action);
                } else if (use_self_play) {
                    int action = select_nn_action(&pool[opp_idx[p]], &state, p, &train_rng, true, NULL);
                    card = cb_action_to_card(action);
                } else {
                    card = random_bots[p].choose_card(&random_bots[p], &state, cb_get_legal_moves(&state));
                }

                if (!cb_apply_card(&state, card)) {
                    illegal_moves++;
                    break;
                }
            }
        }

        if (illegal_moves > 0 || step_count != STEPS_PER_ROUND) {
            fprintf(stderr, "Aborting: illegal_moves=%lld step_count=%d\n", illegal_moves, step_count);
            break;
        }

        float self_score = state.round_scores[0][learner_seat];
        float opp_sum = 0.0f;
        int best_seat = learner_seat;
        float best_score = self_score;
        for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
            if (p != learner_seat) {
                opp_sum += state.round_scores[0][p];
            }
            if (state.round_scores[0][p] > best_score) {
                best_score = state.round_scores[0][p];
                best_seat = p;
            }
        }
        float opp_mean = opp_sum / 3.0f;
        float reward = (self_score - opp_mean) / 10.0f;

        if (best_seat == learner_seat) {
            win_wins++;
        }
        win_tricks += (double)state.tricks_won[learner_seat];
        win_scores += (double)self_score;
        win_rewards += (double)reward;
        win_rounds++;

        batch_rewards[batch_fill] = reward;
        batch_fill++;

        /* A2C batch gradient update (hook for PPO: loop K epochs here using tr->prob as pi_old) */
        if (batch_fill >= cfg.batch_rounds || step == cfg.total_rounds) {
            nn_net_zero_grad(&learner);
            float inv_n = 1.0f / (float)(batch_fill * STEPS_PER_ROUND);
            double batch_ploss = 0.0;
            double batch_vloss = 0.0;
            double batch_ent = 0.0;

            for (int b = 0; b < batch_fill; ++b) {
                float R = batch_rewards[b];
                Transition *b_traj = &batch_traj[b * STEPS_PER_ROUND];

                for (int t = 0; t < STEPS_PER_ROUND; ++t) {
                    float probs[CB_ACTION_DIM];
                    float val = 0.0f;
                    nn_net_forward(&learner, b_traj[t].obs, b_traj[t].mask, probs, &val);

                    int a = b_traj[t].action;
                    float p_a = probs[a];
                    if (p_a < 1e-8f) {
                        p_a = 1e-8f;
                    }

                    float adv = R - val;
                    batch_ploss += -(double)adv * (double)logf(p_a);
                    batch_vloss += (double)((val - R) * (val - R));

                    float entropy = 0.0f;
                    for (int i = 0; i < CB_ACTION_DIM; ++i) {
                        if (b_traj[t].mask[i] && probs[i] > 1e-8f) {
                            entropy -= probs[i] * logf(probs[i]);
                        }
                    }
                    batch_ent += (double)entropy;

                    float d_logits[CB_ACTION_DIM];
                    memset(d_logits, 0, sizeof(d_logits));
                    for (int i = 0; i < CB_ACTION_DIM; ++i) {
                        if (b_traj[t].mask[i]) {
                            float ind = (i == a) ? 1.0f : 0.0f;
                            float d_pol = (probs[i] - ind) * adv;
                            float log_p = (probs[i] > 1e-8f) ? logf(probs[i]) : -18.4207f;
                            float d_ent = cfg.ent_coef * probs[i] * (log_p + entropy);
                            d_logits[i] = (d_pol + d_ent) * inv_n;
                        }
                    }
                    float d_value = cfg.value_coef * 2.0f * (val - R) * inv_n;

                    nn_net_backward(&learner, d_logits, d_value);
                }
            }

            float gnorm = nn_net_clip_grad_norm(&learner, cfg.max_grad_norm);
            if (!is_finite_float(gnorm)) {
                nan_errors++;
            }
            nn_net_adam_step(&learner, cfg.lr);

            win_ploss += batch_ploss * (double)inv_n;
            win_vloss += batch_vloss * (double)inv_n;
            win_entropy += batch_ent * (double)inv_n;
            win_updates++;
            batch_fill = 0;
        }

        if ((step == cfg.warmup_rounds) || (step % cfg.ckpt_every == 0) || (step == cfg.total_rounds)) {
            if (step >= cfg.warmup_rounds) {
                char ckpt_path[128];
                snprintf(ckpt_path, sizeof(ckpt_path), "models/ckpt_%d.bin", pool_cursor);
                if (nn_save(ckpt_path, &learner) && nn_load(ckpt_path, &pool[pool_cursor])) {
                    pool_cursor = (pool_cursor + 1) % POOL_MAX;
                    if (pool_count < POOL_MAX) {
                        pool_count++;
                    }
                }
            }
            if (!save_checkpoint_bundle(cfg.out_path, out_adam, out_meta,
                                        &learner, global_round, pool_count, pool_cursor, train_rng)) {
                fprintf(stderr, "Warning: failed to save checkpoint bundle for '%s'\n", cfg.out_path);
            }
        }

        if (step % cfg.log_every == 0 || step == cfg.total_rounds) {
            double denom_r = (win_rounds > 0) ? (double)win_rounds : 1.0;
            double denom_u = (win_updates > 0) ? (double)win_updates : 1.0;
            printf("[Round %6d | %-8s] WinRate: %5.1f%% | AvgBid: %.2f | AvgWon: %.2f | "
                   "Score: %+5.2f | R: %+6.3f | VLoss: %.4f | Ent: %.3f\n",
                   global_round,
                   use_self_play ? "SelfPlay" : "vsRandom",
                   100.0 * (double)win_wins / denom_r,
                   win_bids / denom_r,
                   win_tricks / denom_r,
                   win_scores / denom_r,
                   win_rewards / denom_r,
                   win_vloss / denom_u,
                   win_entropy / denom_u);
            fflush(stdout);

            win_wins = 0;
            win_bids = 0.0;
            win_tricks = 0.0;
            win_scores = 0.0;
            win_rewards = 0.0;
            win_ploss = 0.0;
            win_vloss = 0.0;
            win_entropy = 0.0;
            win_updates = 0;
            win_rounds = 0;
        }
    }

    clock_t end_t = clock();
    double elapsed = (double)(end_t - start_t) / (double)CLOCKS_PER_SEC;
    printf("\nTraining complete in %.2f s (%.1f rounds/sec) | Total rounds trained: %d\n",
           elapsed, (elapsed > 1e-6) ? ((double)cfg.total_rounds / elapsed) : 0.0, last_global_round);
    printf("Saved latest model: %s (+ %s, %s)\n", cfg.out_path, out_adam, out_meta);
    printf("Illegal moves: %lld | NaN errors: %lld\n", illegal_moves, nan_errors);

    for (int i = 0; i < pool_count; ++i) {
        nn_net_free(&pool[i]);
    }
    nn_net_free(&learner);
    free(batch_traj);
    free(batch_rewards);

    return (illegal_moves == 0 && nan_errors == 0) ? 0 : 1;
}
