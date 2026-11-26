#include "../agents/agent.h"
#include "../core/callbreak.h"
#include "../nn/nn.h"
#include "encoder.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <direct.h>
#include <process.h>
#include <windows.h>
#define CB_MKDIR(path) _mkdir(path)
#else
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#define CB_MKDIR(path) mkdir((path), 0755)
#endif

#define STEPS_PER_ROUND  14 /* 1 bid + 13 cards */
#define POOL_MAX         8
#define MAX_WORKERS      16
#define TRAIN_META_MAGIC 0x4342544DU /* "CBTM" */
#define TRAIN_META_VER   1

typedef struct {
    float obs[CB_OBS_DIM];
    uint8_t mask[CB_ACTION_DIM];
    int action;
    float prob;  /* pi_old(a|s) */
    float value; /* V_old(s) */
    float reward;
    float adv;   /* normalized advantage */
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
    int ppo_epochs;
    int minibatch_size;
    int log_every;
    int ckpt_every;
    int num_threads;
    float lr;
    float ent_coef;
    float value_coef;
    float clip_eps;
    float max_grad_norm;
    uint64_t seed;
    const char *out_path;
    const char *resume_path;
    bool resume_explicit;
    bool fresh;
} TrainConfig;

typedef struct {
    const PolicyValueNet *learner;
    const PolicyValueNet *pool;
    int pool_count;
    int start_idx; /* inclusive round index within batch */
    int end_idx;   /* exclusive round index within batch */
    int batch_base_global_round;
    int batch_base_step;
    int warmup_rounds;
    uint64_t seed;
    uint64_t worker_rng;

    Transition *batch_traj; /* shared disjoint output buffer */

    /* Per-worker aggregated stats */
    int wins;
    double sum_bids;
    double sum_tricks;
    double sum_scores;
    double sum_rewards;
    long long illegal_moves;
    long long nan_errors;
} WorkerJob;

static double get_wall_seconds(void) {
#ifdef _WIN32
    static LARGE_INTEGER freq;
    static int init = 0;
    if (!init) {
        QueryPerformanceFrequency(&freq);
        init = 1;
    }
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    return (double)now.QuadPart / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
}

static int detect_default_threads(void) {
    int n = 4;
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    n = (int)si.dwNumberOfProcessors;
#else
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (cpus > 0) {
        n = (int)cpus;
    }
#endif
    if (n < 1) {
        n = 1;
    }
    if (n > 8) {
        n = 8;
    }
    return n;
}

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
    cfg->total_rounds = 20000;
    cfg->warmup_rounds = -1;
    cfg->warmup_explicit = false;
    cfg->batch_rounds = 64;
    cfg->ppo_epochs = 4;
    cfg->minibatch_size = 224;
    cfg->log_every = 1000;
    cfg->ckpt_every = 1000;
    cfg->num_threads = detect_default_threads();
    cfg->lr = 3e-4f;
    cfg->ent_coef = 0.02f;
    cfg->value_coef = 0.5f;
    cfg->clip_eps = 0.2f;
    cfg->max_grad_norm = 0.5f;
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
        } else if (strcmp(argv[i], "--epochs") == 0 && i + 1 < argc) {
            cfg->ppo_epochs = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--minibatch") == 0 && i + 1 < argc) {
            cfg->minibatch_size = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            cfg->num_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--clip") == 0 && i + 1 < argc) {
            cfg->clip_eps = (float)atof(argv[++i]);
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
    if (cfg->ppo_epochs < 1) {
        cfg->ppo_epochs = 1;
    }
    if (cfg->minibatch_size < 16) {
        cfg->minibatch_size = 16;
    }
    if (cfg->num_threads < 1) {
        cfg->num_threads = 1;
    } else if (cfg->num_threads > MAX_WORKERS) {
        cfg->num_threads = MAX_WORKERS;
    }
    if (cfg->resume_explicit && cfg->resume_path == NULL) {
        cfg->resume_path = cfg->out_path;
    }
}

static int select_nn_action_const(const PolicyValueNet *net, const CallbreakState *state, int player,
                                  uint64_t *rng, bool sample, Transition *tr_out) {
    float obs[CB_OBS_DIM];
    uint8_t mask[CB_ACTION_DIM];
    float probs[CB_ACTION_DIM];
    float value = 0.0f;

    cb_encode_obs(state, player, obs);
    cb_encode_legal_mask(state, mask);
    nn_net_infer(net, obs, mask, probs, &value);

    int action = sample
                     ? nn_sample_action(probs, mask, CB_ACTION_DIM, rng)
                     : nn_masked_argmax(probs, mask, CB_ACTION_DIM);

    if (tr_out != NULL) {
        memcpy(tr_out->obs, obs, sizeof(obs));
        memcpy(tr_out->mask, mask, sizeof(mask));
        tr_out->action = action;
        tr_out->prob = probs[action];
        tr_out->value = value;
        tr_out->reward = 0.0f;
        tr_out->adv = 0.0f;
    }

    return action;
}

static int is_finite_float(float x) {
    return isfinite((double)x);
}

static void run_worker_rollouts(WorkerJob *job) {
    CallbreakAgent random_bots[CB_NUM_PLAYERS];
    for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
        cb_random_bot_init(&random_bots[p], "RandomBot",
                           job->worker_rng ^ (UINT64_C(0x9E3779B97F4A7C15) * (uint64_t)(p + 1)));
    }

    for (int b = job->start_idx; b < job->end_idx; ++b) {
        int step = job->batch_base_step + b;
        int global_round = job->batch_base_global_round + b;
        bool use_self_play = (step > job->warmup_rounds) && (job->pool_count > 0);

        int opp_idx[CB_NUM_PLAYERS];
        for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
            opp_idx[p] = (job->pool_count > 0)
                             ? (int)cb_rng_range(&job->worker_rng, (uint32_t)job->pool_count)
                             : 0;
        }

        CallbreakState state;
        uint64_t round_seed = job->seed ^ (UINT64_C(0xBF58476D1CE4E5B9) * (uint64_t)global_round);
        cb_init_match(&state, 1, round_seed);
        state.dealer = (global_round - 1) % CB_NUM_PLAYERS;
        cb_start_round(&state);

        int learner_seat = 0;
        Transition *traj = &job->batch_traj[b * STEPS_PER_ROUND];
        int step_count = 0;

        while (state.phase != CB_PHASE_ROUND_OVER && state.phase != CB_PHASE_MATCH_OVER) {
            int p = state.current_player;
            if (state.phase == CB_PHASE_BIDDING) {
                int bid = 1;
                if (p == learner_seat) {
                    Transition tr;
                    int action = select_nn_action_const(job->learner, &state, p, &job->worker_rng, true, &tr);
                    if (!is_finite_float(tr.prob) || !is_finite_float(tr.value)) {
                        job->nan_errors++;
                    }
                    if (step_count < STEPS_PER_ROUND) {
                        traj[step_count++] = tr;
                    }
                    bid = cb_action_to_bid(action);
                    job->sum_bids += (double)bid;
                } else if (use_self_play) {
                    int action = select_nn_action_const(&job->pool[opp_idx[p]], &state, p, &job->worker_rng, true, NULL);
                    bid = cb_action_to_bid(action);
                } else {
                    bid = random_bots[p].choose_bid(&random_bots[p], &state, cb_get_legal_bids(&state));
                }

                if (!cb_apply_bid(&state, bid)) {
                    job->illegal_moves++;
                    break;
                }
            } else if (state.phase == CB_PHASE_PLAYING) {
                int card = 0;
                if (p == learner_seat) {
                    Transition tr;
                    int action = select_nn_action_const(job->learner, &state, p, &job->worker_rng, true, &tr);
                    if (!is_finite_float(tr.prob) || !is_finite_float(tr.value)) {
                        job->nan_errors++;
                    }
                    if (step_count < STEPS_PER_ROUND) {
                        traj[step_count++] = tr;
                    }
                    card = cb_action_to_card(action);
                } else if (use_self_play) {
                    int action = select_nn_action_const(&job->pool[opp_idx[p]], &state, p, &job->worker_rng, true, NULL);
                    card = cb_action_to_card(action);
                } else {
                    card = random_bots[p].choose_card(&random_bots[p], &state, cb_get_legal_moves(&state));
                }

                if (!cb_apply_card(&state, card)) {
                    job->illegal_moves++;
                    break;
                }
            }
        }

        if (job->illegal_moves > 0 || step_count != STEPS_PER_ROUND) {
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
        float reward = (self_score - (opp_sum / 3.0f)) / 10.0f;

        if (best_seat == learner_seat) {
            job->wins++;
        }
        job->sum_tricks += (double)state.tricks_won[learner_seat];
        job->sum_scores += (double)self_score;
        job->sum_rewards += (double)reward;

        for (int t = 0; t < STEPS_PER_ROUND; ++t) {
            traj[t].reward = reward;
        }
    }
}

#ifdef _WIN32
static unsigned __stdcall worker_thread_entry(void *arg) {
    run_worker_rollouts((WorkerJob *)arg);
    return 0;
}
#else
static void *worker_thread_entry(void *arg) {
    run_worker_rollouts((WorkerJob *)arg);
    return NULL;
}
#endif

static void collect_rollouts_parallel(const PolicyValueNet *learner, const PolicyValueNet *pool,
                                      int pool_count, int batch_rounds,
                                      int batch_base_global_round, int batch_base_step,
                                      int warmup_rounds, uint64_t seed, uint64_t *train_rng,
                                      int num_threads, Transition *batch_traj,
                                      int *wins_out, double *bids_out, double *tricks_out,
                                      double *scores_out, double *rewards_out,
                                      long long *illegal_out, long long *nan_out) {
    int workers = (num_threads > batch_rounds) ? batch_rounds : num_threads;
    if (workers < 1) {
        workers = 1;
    }

    WorkerJob jobs[MAX_WORKERS];
    memset(jobs, 0, sizeof(jobs));

    int base_chunk = batch_rounds / workers;
    int rem = batch_rounds % workers;
    int cursor = 0;

    for (int w = 0; w < workers; ++w) {
        int cnt = base_chunk + (w < rem ? 1 : 0);
        jobs[w].learner = learner;
        jobs[w].pool = pool;
        jobs[w].pool_count = pool_count;
        jobs[w].start_idx = cursor;
        jobs[w].end_idx = cursor + cnt;
        jobs[w].batch_base_global_round = batch_base_global_round;
        jobs[w].batch_base_step = batch_base_step;
        jobs[w].warmup_rounds = warmup_rounds;
        jobs[w].seed = seed;
        jobs[w].worker_rng = cb_rng_next(train_rng) ^ UINT64_C(0x9E3779B97F4A7C15);
        jobs[w].batch_traj = batch_traj;
        cursor += cnt;
    }

    if (workers == 1) {
        run_worker_rollouts(&jobs[0]);
    } else {
#ifdef _WIN32
        HANDLE handles[MAX_WORKERS];
        for (int w = 0; w < workers; ++w) {
            handles[w] = (HANDLE)_beginthreadex(NULL, 0, worker_thread_entry, &jobs[w], 0, NULL);
            if (handles[w] == NULL) {
                run_worker_rollouts(&jobs[w]);
            }
        }
        for (int w = 0; w < workers; ++w) {
            if (handles[w] != NULL) {
                WaitForSingleObject(handles[w], INFINITE);
                CloseHandle(handles[w]);
            }
        }
#else
        pthread_t threads[MAX_WORKERS];
        int started[MAX_WORKERS] = {0};
        for (int w = 0; w < workers; ++w) {
            if (pthread_create(&threads[w], NULL, worker_thread_entry, &jobs[w]) == 0) {
                started[w] = 1;
            } else {
                run_worker_rollouts(&jobs[w]);
            }
        }
        for (int w = 0; w < workers; ++w) {
            if (started[w]) {
                pthread_join(threads[w], NULL);
            }
        }
#endif
    }

    for (int w = 0; w < workers; ++w) {
        *wins_out += jobs[w].wins;
        *bids_out += jobs[w].sum_bids;
        *tricks_out += jobs[w].sum_tricks;
        *scores_out += jobs[w].sum_scores;
        *rewards_out += jobs[w].sum_rewards;
        *illegal_out += jobs[w].illegal_moves;
        *nan_out += jobs[w].nan_errors;
    }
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
            if (cfg.resume_explicit) {
                fprintf(stderr, "Failed to load checkpoint '%s' (dimension mismatch or missing).\n", load_path);
                nn_net_free(&learner);
                return 1;
            }
            fprintf(stderr, "Note: existing '%s' has incompatible dimensions; starting fresh %d-dim model.\n",
                    load_path, CB_OBS_DIM);
            nn_net_init(&learner, cfg.seed);
        } else {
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
                pool_cursor = (pool_count == 0) ? 0 : (pool_cursor % POOL_MAX);
            }
        }
    }

    if (!cfg.warmup_explicit) {
        if (resumed) {
            cfg.warmup_rounds = (pool_count > 0) ? 0 : (cfg.total_rounds / 4);
        } else {
            cfg.warmup_rounds = cfg.total_rounds / 4;
        }
    }

    char out_adam[512], out_meta[512];
    make_sidecar_paths(cfg.out_path, out_adam, sizeof(out_adam), out_meta, sizeof(out_meta));

    int max_transitions = cfg.batch_rounds * STEPS_PER_ROUND;
    Transition *batch_traj = (Transition *)calloc((size_t)max_transitions, sizeof(Transition));
    int *perm = (int *)calloc((size_t)max_transitions, sizeof(int));
    if (!batch_traj || !perm) {
        fprintf(stderr, "Failed to allocate trajectory batch buffer.\n");
        free(batch_traj);
        free(perm);
        for (int i = 0; i < pool_count; ++i) {
            nn_net_free(&pool[i]);
        }
        nn_net_free(&learner);
        return 1;
    }

    long long illegal_moves = 0;
    long long nan_errors = 0;

    int win_wins = 0;
    double win_bids = 0.0;
    double win_tricks = 0.0;
    double win_scores = 0.0;
    double win_rewards = 0.0;
    double win_vloss = 0.0;
    double win_entropy = 0.0;
    double win_clipfrac = 0.0;
    int win_minibatches = 0;
    int win_rounds = 0;

    double start_wall = get_wall_seconds();

    printf("Callbreak PPO Self-Play Trainer\n");
    printf("===============================\n");
    printf("Net: %d -> %d -> %d -> %d+1 | Threads: %d | Batch: %d rds (%d steps) | Epochs: %d | MB: %d | Clip: %.2f\n",
           CB_OBS_DIM, NN_HIDDEN_DIM, NN_HIDDEN_DIM, CB_ACTION_DIM,
           cfg.num_threads, cfg.batch_rounds, max_transitions, cfg.ppo_epochs, cfg.minibatch_size, cfg.clip_eps);
    if (resumed) {
        printf("Resumed from: %s (round %d, adam_step %d, pool %d)\n",
               load_path, start_round, learner.adam_step_count, pool_count);
    } else {
        printf("Starting fresh training run\n");
    }
    printf("Session rounds: %d (global %d -> %d) | Warmup: %d | LR: %.2e->%.2e | Ent: %.3f->%.3f\n",
           cfg.total_rounds, start_round + 1, start_round + cfg.total_rounds,
           cfg.warmup_rounds, cfg.lr, cfg.lr * 0.25f, cfg.ent_coef, cfg.ent_coef * 0.25f);

    int steps_done = 0;
    int next_log_at = cfg.log_every;
    int next_ckpt_at = cfg.ckpt_every;
    bool warmup_ckpt_done = (cfg.warmup_rounds <= 0);
    int last_global_round = start_round;

    while (steps_done < cfg.total_rounds) {
        int cur_batch = cfg.total_rounds - steps_done;
        if (cur_batch > cfg.batch_rounds) {
            cur_batch = cfg.batch_rounds;
        }
        int cur_trans = cur_batch * STEPS_PER_ROUND;

        int batch_base_step = steps_done + 1;
        int batch_base_global = start_round + steps_done + 1;

        collect_rollouts_parallel(&learner, pool, pool_count, cur_batch,
                                  batch_base_global, batch_base_step,
                                  cfg.warmup_rounds, cfg.seed, &train_rng,
                                  cfg.num_threads, batch_traj,
                                  &win_wins, &win_bids, &win_tricks, &win_scores, &win_rewards,
                                  &illegal_moves, &nan_errors);

        if (illegal_moves > 0) {
            fprintf(stderr, "Aborting: illegal_moves=%lld\n", illegal_moves);
            break;
        }

        win_rounds += cur_batch;
        steps_done += cur_batch;
        last_global_round = start_round + steps_done;

        /* Normalize advantages across the batch */
        double adv_sum = 0.0;
        for (int k = 0; k < cur_trans; ++k) {
            batch_traj[k].adv = batch_traj[k].reward - batch_traj[k].value;
            adv_sum += (double)batch_traj[k].adv;
        }
        double adv_mean = adv_sum / (double)cur_trans;
        double adv_sq = 0.0;
        for (int k = 0; k < cur_trans; ++k) {
            double d = (double)batch_traj[k].adv - adv_mean;
            adv_sq += d * d;
        }
        float adv_std = (float)sqrt(adv_sq / (double)cur_trans);
        if (adv_std < 1e-6f) {
            adv_std = 1e-6f;
        }
        for (int k = 0; k < cur_trans; ++k) {
            batch_traj[k].adv = (batch_traj[k].adv - (float)adv_mean) / adv_std;
            perm[k] = k;
        }

        /* Linear LR and entropy annealing over session progress */
        float progress = (float)steps_done / (float)cfg.total_rounds;
        float cur_lr = cfg.lr * (1.0f - 0.75f * progress);
        float cur_ent = cfg.ent_coef * (1.0f - 0.75f * progress);

        /* PPO Clipped Surrogate Epochs */
        for (int epoch = 0; epoch < cfg.ppo_epochs; ++epoch) {
            for (int k = cur_trans - 1; k > 0; --k) {
                int j = (int)cb_rng_range(&train_rng, (uint32_t)(k + 1));
                int tmp = perm[k];
                perm[k] = perm[j];
                perm[j] = tmp;
            }

            for (int mb_start = 0; mb_start < cur_trans; mb_start += cfg.minibatch_size) {
                int mb_end = mb_start + cfg.minibatch_size;
                if (mb_end > cur_trans) {
                    mb_end = cur_trans;
                }
                int mb_len = mb_end - mb_start;
                float inv_mb = 1.0f / (float)mb_len;

                nn_net_zero_grad(&learner);
                double mb_vloss = 0.0;
                double mb_ent = 0.0;
                int mb_clipped = 0;

                for (int idx = mb_start; idx < mb_end; ++idx) {
                    const Transition *tr = &batch_traj[perm[idx]];
                    float probs[CB_ACTION_DIM];
                    float val = 0.0f;
                    nn_net_forward(&learner, tr->obs, tr->mask, probs, &val);

                    int a = tr->action;
                    float p_a = (probs[a] > 1e-8f) ? probs[a] : 1e-8f;
                    float old_p = (tr->prob > 1e-8f) ? tr->prob : 1e-8f;
                    float ratio = p_a / old_p;
                    float adv = tr->adv;

                    bool is_clipped = ((adv >= 0.0f && ratio > (1.0f + cfg.clip_eps)) ||
                                       (adv < 0.0f && ratio < (1.0f - cfg.clip_eps)));
                    if (is_clipped) {
                        mb_clipped++;
                    }

                    float entropy = 0.0f;
                    for (int i = 0; i < CB_ACTION_DIM; ++i) {
                        if (tr->mask[i] && probs[i] > 1e-8f) {
                            entropy -= probs[i] * logf(probs[i]);
                        }
                    }
                    mb_ent += (double)entropy;

                    float dv = val - tr->reward;
                    mb_vloss += (double)(dv * dv);

                    float d_logits[CB_ACTION_DIM];
                    memset(d_logits, 0, sizeof(d_logits));
                    for (int i = 0; i < CB_ACTION_DIM; ++i) {
                        if (tr->mask[i]) {
                            float d_pol = 0.0f;
                            if (!is_clipped) {
                                float ind = (i == a) ? 1.0f : 0.0f;
                                d_pol = ratio * adv * (probs[i] - ind);
                            }
                            float log_p = (probs[i] > 1e-8f) ? logf(probs[i]) : -18.4207f;
                            float d_ent = cur_ent * probs[i] * (log_p + entropy);
                            d_logits[i] = (d_pol + d_ent) * inv_mb;
                        }
                    }
                    float d_value = cfg.value_coef * 2.0f * dv * inv_mb;
                    nn_net_backward(&learner, d_logits, d_value);
                }

                float gnorm = nn_net_clip_grad_norm(&learner, cfg.max_grad_norm);
                if (!is_finite_float(gnorm)) {
                    nan_errors++;
                }
                nn_net_adam_step(&learner, cur_lr);

                win_vloss += mb_vloss * (double)inv_mb;
                win_entropy += mb_ent * (double)inv_mb;
                win_clipfrac += (double)mb_clipped * (double)inv_mb;
                win_minibatches++;
            }
        }

        bool need_warmup_ckpt = (!warmup_ckpt_done && steps_done >= cfg.warmup_rounds);
        bool need_periodic_ckpt = (steps_done >= next_ckpt_at) || (steps_done >= cfg.total_rounds);
        if (need_warmup_ckpt || need_periodic_ckpt) {
            if (need_warmup_ckpt) {
                warmup_ckpt_done = true;
            }
            if (steps_done >= next_ckpt_at) {
                while (next_ckpt_at <= steps_done) {
                    next_ckpt_at += cfg.ckpt_every;
                }
            }
            if (steps_done >= cfg.warmup_rounds) {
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
                                        &learner, last_global_round, pool_count, pool_cursor, train_rng)) {
                fprintf(stderr, "Warning: failed to save checkpoint bundle for '%s'\n", cfg.out_path);
            }
        }

        if (steps_done >= next_log_at || steps_done >= cfg.total_rounds) {
            while (next_log_at <= steps_done) {
                next_log_at += cfg.log_every;
            }
            double denom_r = (win_rounds > 0) ? (double)win_rounds : 1.0;
            double denom_mb = (win_minibatches > 0) ? (double)win_minibatches : 1.0;
            bool in_sp = (steps_done > cfg.warmup_rounds) && (pool_count > 0);
            printf("[Round %6d | %-8s] WinRate: %5.1f%% | AvgBid: %.2f | AvgWon: %.2f | "
                   "Score: %+5.2f | R: %+6.3f | VLoss: %.4f | Ent: %.3f | Clip: %4.1f%%\n",
                   last_global_round,
                   in_sp ? "SelfPlay" : "vsRandom",
                   100.0 * (double)win_wins / denom_r,
                   win_bids / denom_r,
                   win_tricks / denom_r,
                   win_scores / denom_r,
                   win_rewards / denom_r,
                   win_vloss / denom_mb,
                   win_entropy / denom_mb,
                   100.0 * (win_clipfrac / denom_mb));
            fflush(stdout);

            win_wins = 0;
            win_bids = 0.0;
            win_tricks = 0.0;
            win_scores = 0.0;
            win_rewards = 0.0;
            win_vloss = 0.0;
            win_entropy = 0.0;
            win_clipfrac = 0.0;
            win_minibatches = 0;
            win_rounds = 0;
        }
    }

    double elapsed = get_wall_seconds() - start_wall;
    printf("\nTraining complete in %.2f s wall time (%.1f rounds/sec) | Total rounds trained: %d\n",
           elapsed, (elapsed > 1e-6) ? ((double)cfg.total_rounds / elapsed) : 0.0, last_global_round);
    printf("Saved latest model: %s (+ %s, %s)\n", cfg.out_path, out_adam, out_meta);
    printf("Illegal moves: %lld | NaN errors: %lld\n", illegal_moves, nan_errors);

    for (int i = 0; i < pool_count; ++i) {
        nn_net_free(&pool[i]);
    }
    nn_net_free(&learner);
    free(batch_traj);
    free(perm);

    return (illegal_moves == 0 && nan_errors == 0) ? 0 : 1;
}
