#include "agent.h"
#include "../nn/nn.h"
#include "../train/encoder.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEFAULT_DETERMINIZATIONS 16

typedef struct {
    PolicyValueNet net;
    int num_determinizations;
    uint64_t rng_state;
} NNBotCtx;

static int first_legal_bit(uint64_t mask, int min_bit, int max_bit) {
    for (int b = min_bit; b <= max_bit; ++b) {
        if ((mask & (UINT64_C(1) << b)) != 0) {
            return b;
        }
    }
    return min_bit;
}

static int greedy_nn_card(const PolicyValueNet *net, const CallbreakState *state, int player) {
    float obs[CB_OBS_DIM];
    uint8_t mask[CB_ACTION_DIM];
    float probs[CB_ACTION_DIM];
    float value = 0.0f;

    cb_encode_obs(state, player, obs);
    cb_encode_legal_mask(state, mask);
    nn_net_infer(net, obs, mask, probs, &value);

    int action = nn_masked_argmax(probs, mask, CB_ACTION_DIM);
    int card = cb_action_to_card(action);
    uint64_t legal_mask = cb_get_legal_moves(state);
    if (card < 0 || card >= CB_NUM_CARDS || (legal_mask & cb_card_bit(card)) == 0) {
        return first_legal_bit(legal_mask, 0, CB_NUM_CARDS - 1);
    }
    return card;
}

static float compute_relative_round_reward(const CallbreakState *state, int self_p) {
    int r = state->current_round;
    float self_score = state->round_scores[r][self_p];
    float opp_sum = 0.0f;
    for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
        if (p != self_p) {
            opp_sum += state->round_scores[r][p];
        }
    }
    return (self_score - (opp_sum / 3.0f)) / 10.0f;
}

/* Sample opponent hands consistent with played_mask, card counts, and revealed void_suits. */
static void sample_determinized_hands(const CallbreakState *state, int self_p,
                                      uint64_t *rng, uint64_t out_hands[CB_NUM_PLAYERS]) {
    uint64_t all_cards = (UINT64_C(1) << CB_NUM_CARDS) - UINT64_C(1);
    uint64_t unseen_mask = all_cards & ~(state->played_mask | state->hands[self_p]);

    int unseen[39];
    int n_unseen = 0;
    for (int c = 0; c < CB_NUM_CARDS && n_unseen < 39; ++c) {
        if ((unseen_mask & cb_card_bit(c)) != 0) {
            unseen[n_unseen++] = c;
        }
    }

    int need[CB_NUM_PLAYERS];
    for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
        need[p] = (p == self_p) ? 0 : cb_popcount64(state->hands[p]);
    }

    for (int attempt = 0; attempt < 16; ++attempt) {
        for (int i = n_unseen - 1; i > 0; --i) {
            uint32_t j = cb_rng_range(rng, (uint32_t)(i + 1));
            int tmp = unseen[i];
            unseen[i] = unseen[j];
            unseen[j] = tmp;
        }

        /* MRV ordering: assign cards with fewest eligible opponents first */
        int ordered[39];
        int ord_len = 0;
        for (int elig_target = 1; elig_target <= 3; ++elig_target) {
            for (int i = 0; i < n_unseen; ++i) {
                int suit = cb_card_suit(unseen[i]);
                int elig = 0;
                for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
                    if (p != self_p && need[p] > 0 && (state->void_suits[p] & (1U << suit)) == 0) {
                        elig++;
                    }
                }
                if (elig == elig_target) {
                    ordered[ord_len++] = unseen[i];
                }
            }
        }
        /* Include any zero-eligible fallback cards if ever encountered */
        if (ord_len < n_unseen) {
            for (int i = 0; i < n_unseen; ++i) {
                int suit = cb_card_suit(unseen[i]);
                int elig = 0;
                for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
                    if (p != self_p && need[p] > 0 && (state->void_suits[p] & (1U << suit)) == 0) {
                        elig++;
                    }
                }
                if (elig == 0) {
                    ordered[ord_len++] = unseen[i];
                }
            }
        }

        int rem[CB_NUM_PLAYERS];
        for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
            rem[p] = need[p];
            out_hands[p] = (p == self_p) ? state->hands[self_p] : 0;
        }

        bool ok = true;
        for (int i = 0; i < ord_len; ++i) {
            int c = ordered[i];
            int suit = cb_card_suit(c);
            int choices[3];
            int n_choices = 0;

            for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
                if (p != self_p && rem[p] > 0 && (state->void_suits[p] & (1U << suit)) == 0) {
                    choices[n_choices++] = p;
                }
            }
            if (n_choices == 0) {
                ok = false;
                break;
            }
            int pick = choices[cb_rng_range(rng, (uint32_t)n_choices)];
            out_hands[pick] |= cb_card_bit(c);
            rem[pick]--;
        }

        if (ok) {
            return;
        }
    }

    /* Unconstrained fallback guaranteeing exact card counts */
    int rem[CB_NUM_PLAYERS];
    for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
        rem[p] = need[p];
        out_hands[p] = (p == self_p) ? state->hands[self_p] : 0;
    }
    for (int i = 0; i < n_unseen; ++i) {
        int c = unseen[i];
        for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
            if (p != self_p && rem[p] > 0) {
                out_hands[p] |= cb_card_bit(c);
                rem[p]--;
                break;
            }
        }
    }
}

static float evaluate_candidate_rollout(const PolicyValueNet *net, const CallbreakState *root,
                                        const uint64_t det_hands[CB_NUM_PLAYERS],
                                        int self_p, int candidate_card) {
    CallbreakState sim = *root;
    for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
        sim.hands[p] = det_hands[p];
    }

    if (!cb_apply_card(&sim, candidate_card)) {
        return -10.0f;
    }

    bool full_endgame = (root->tricks_played >= CB_HAND_SIZE - 4);
    int start_tricks = root->tricks_played;

    while (sim.phase == CB_PHASE_PLAYING) {
        if (!full_endgame && sim.tricks_played > start_tricks && sim.current_player == self_p) {
            /* Current trick finished and play returned to us: evaluate Critic V(s') */
            float obs[CB_OBS_DIM];
            uint8_t mask[CB_ACTION_DIM];
            float probs[CB_ACTION_DIM];
            float val = 0.0f;
            cb_encode_obs(&sim, self_p, obs);
            cb_encode_legal_mask(&sim, mask);
            nn_net_infer(net, obs, mask, probs, &val);
            return val;
        }

        int p = sim.current_player;
        int next_card = greedy_nn_card(net, &sim, p);
        if (!cb_apply_card(&sim, next_card)) {
            break;
        }
    }

    return compute_relative_round_reward(&sim, self_p);
}

static int nn_bot_choose_bid(CallbreakAgent *self, const CallbreakState *state, uint64_t legal_mask) {
    NNBotCtx *ctx = (NNBotCtx *)self->user_data;
    float obs[CB_OBS_DIM];
    uint8_t mask[CB_ACTION_DIM];
    float probs[CB_ACTION_DIM];
    float value = 0.0f;

    cb_encode_obs(state, state->current_player, obs);
    cb_encode_legal_mask(state, mask);
    nn_net_infer(&ctx->net, obs, mask, probs, &value);

    int action = nn_masked_argmax(probs, mask, CB_ACTION_DIM);
    int bid = cb_action_to_bid(action);
    if (bid < CB_MIN_BID || bid > CB_MAX_BID || (legal_mask & (UINT64_C(1) << bid)) == 0) {
        return first_legal_bit(legal_mask, CB_MIN_BID, CB_MAX_BID);
    }
    return bid;
}

static int nn_bot_choose_card(CallbreakAgent *self, const CallbreakState *state, uint64_t legal_mask) {
    NNBotCtx *ctx = (NNBotCtx *)self->user_data;
    int self_p = state->current_player;

    int legal_cards[CB_HAND_SIZE];
    int n_legal = cb_extract_hand_cards(legal_mask, legal_cards);
    if (n_legal <= 0) {
        return first_legal_bit(legal_mask, 0, CB_NUM_CARDS - 1);
    }
    if (n_legal == 1) {
        return legal_cards[0];
    }

    float obs[CB_OBS_DIM];
    uint8_t mask[CB_ACTION_DIM];
    float prior_probs[CB_ACTION_DIM];
    float prior_val = 0.0f;
    cb_encode_obs(state, self_p, obs);
    cb_encode_legal_mask(state, mask);
    nn_net_infer(&ctx->net, obs, mask, prior_probs, &prior_val);

    if (ctx->num_determinizations <= 1) {
        int action = nn_masked_argmax(prior_probs, mask, CB_ACTION_DIM);
        int card = cb_action_to_card(action);
        if (card >= 0 && card < CB_NUM_CARDS && (legal_mask & cb_card_bit(card)) != 0) {
            return card;
        }
        return legal_cards[0];
    }

    double score_sum[CB_HAND_SIZE] = {0.0};
    for (int d = 0; d < ctx->num_determinizations; ++d) {
        uint64_t det_hands[CB_NUM_PLAYERS];
        sample_determinized_hands(state, self_p, &ctx->rng_state, det_hands);

        for (int k = 0; k < n_legal; ++k) {
            float v = evaluate_candidate_rollout(&ctx->net, state, det_hands, self_p, legal_cards[k]);
            score_sum[k] += (double)v;
        }
    }

    int best_k = 0;
    double best_score = score_sum[0] + 1e-4 * (double)prior_probs[8 + legal_cards[0]];
    for (int k = 1; k < n_legal; ++k) {
        double s = score_sum[k] + 1e-4 * (double)prior_probs[8 + legal_cards[k]];
        if (s > best_score) {
            best_score = s;
            best_k = k;
        }
    }
    return legal_cards[best_k];
}

bool cb_nn_bot_init(CallbreakAgent *agent, const char *name, const char *weights_path) {
    if (agent == NULL || weights_path == NULL) {
        return false;
    }

    NNBotCtx *ctx = (NNBotCtx *)calloc(1, sizeof(NNBotCtx));
    if (ctx == NULL) {
        return false;
    }

    bool loaded = nn_load(weights_path, &ctx->net);
    if (!loaded) {
        char alt_path[512];
        snprintf(alt_path, sizeof(alt_path), "../%s", weights_path);
        loaded = nn_load(alt_path, &ctx->net);
    }

    if (!loaded) {
        nn_net_free(&ctx->net);
        free(ctx);
        return false;
    }

    ctx->num_determinizations = DEFAULT_DETERMINIZATIONS;
    ctx->rng_state = UINT64_C(0xCAFEBABE12345678);

    agent->name = (name != NULL) ? name : "NNBot";
    agent->rng_state = UINT64_C(0xCAFEBABE12345678);
    agent->user_data = ctx;
    agent->choose_bid = nn_bot_choose_bid;
    agent->choose_card = nn_bot_choose_card;
    return true;
}

void cb_nn_bot_set_determinizations(CallbreakAgent *agent, int num_determinizations) {
    if (agent == NULL || agent->user_data == NULL || agent->choose_card != nn_bot_choose_card) {
        return;
    }
    NNBotCtx *ctx = (NNBotCtx *)agent->user_data;
    ctx->num_determinizations = (num_determinizations < 0) ? 0 : num_determinizations;
}

void cb_nn_bot_free(CallbreakAgent *agent) {
    if (agent == NULL || agent->user_data == NULL) {
        return;
    }
    NNBotCtx *ctx = (NNBotCtx *)agent->user_data;
    nn_net_free(&ctx->net);
    free(ctx);
    agent->user_data = NULL;
    agent->choose_bid = NULL;
    agent->choose_card = NULL;
}
