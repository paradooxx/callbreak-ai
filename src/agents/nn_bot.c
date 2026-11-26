#include "agent.h"
#include "../nn/nn.h"
#include "../train/encoder.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    PolicyValueNet net;
} NNBotCtx;

static int first_legal_bit(uint64_t mask, int min_bit, int max_bit) {
    for (int b = min_bit; b <= max_bit; ++b) {
        if ((mask & (UINT64_C(1) << b)) != 0) {
            return b;
        }
    }
    return min_bit;
}

static int nn_bot_choose_bid(CallbreakAgent *self, const CallbreakState *state, uint64_t legal_mask) {
    NNBotCtx *ctx = (NNBotCtx *)self->user_data;
    float obs[CB_OBS_DIM];
    uint8_t mask[CB_ACTION_DIM];
    float probs[CB_ACTION_DIM];
    float value = 0.0f;

    cb_encode_obs(state, state->current_player, obs);
    cb_encode_legal_mask(state, mask);
    nn_net_forward(&ctx->net, obs, mask, probs, &value);

    int action = nn_masked_argmax(probs, mask, CB_ACTION_DIM);
    int bid = cb_action_to_bid(action);
    if (bid < CB_MIN_BID || bid > CB_MAX_BID || (legal_mask & (UINT64_C(1) << bid)) == 0) {
        return first_legal_bit(legal_mask, CB_MIN_BID, CB_MAX_BID);
    }
    return bid;
}

static int nn_bot_choose_card(CallbreakAgent *self, const CallbreakState *state, uint64_t legal_mask) {
    NNBotCtx *ctx = (NNBotCtx *)self->user_data;
    float obs[CB_OBS_DIM];
    uint8_t mask[CB_ACTION_DIM];
    float probs[CB_ACTION_DIM];
    float value = 0.0f;

    cb_encode_obs(state, state->current_player, obs);
    cb_encode_legal_mask(state, mask);
    nn_net_forward(&ctx->net, obs, mask, probs, &value);

    int action = nn_masked_argmax(probs, mask, CB_ACTION_DIM);
    int card = cb_action_to_card(action);
    if (card < 0 || card >= CB_NUM_CARDS || (legal_mask & cb_card_bit(card)) == 0) {
        return first_legal_bit(legal_mask, 0, CB_NUM_CARDS - 1);
    }
    return card;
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

    agent->name = (name != NULL) ? name : "NNBot";
    agent->rng_state = UINT64_C(0xCAFEBABE12345678);
    agent->user_data = ctx;
    agent->choose_bid = nn_bot_choose_bid;
    agent->choose_card = nn_bot_choose_card;
    return true;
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
