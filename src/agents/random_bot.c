#include "agent.h"

#include <stddef.h>

static int pick_random_set_bit(uint64_t *rng_state, uint64_t mask) {
    int count = cb_popcount64(mask);
    if (count <= 0) {
        return -1;
    }

    int target = (int)cb_rng_range(rng_state, (uint32_t)count);
    int seen = 0;
    for (int bit = 0; bit < 64; ++bit) {
        if ((mask & (UINT64_C(1) << bit)) != 0) {
            if (seen == target) {
                return bit;
            }
            seen++;
        }
    }
    return -1;
}

static int random_bot_choose_bid(CallbreakAgent *self, const CallbreakState *state, uint64_t legal_mask) {
    (void)state;
    int bid = pick_random_set_bit(&self->rng_state, legal_mask);
    if (bid < CB_MIN_BID || bid > CB_MAX_BID) {
        return CB_MIN_BID;
    }
    return bid;
}

static int random_bot_choose_card(CallbreakAgent *self, const CallbreakState *state, uint64_t legal_mask) {
    (void)state;
    return pick_random_set_bit(&self->rng_state, legal_mask);
}

void cb_random_bot_init(CallbreakAgent *agent, const char *name, uint64_t seed) {
    if (agent == NULL) {
        return;
    }
    agent->name = (name != NULL) ? name : "RandomBot";
    agent->rng_state = (seed != 0) ? seed : UINT64_C(0x123456789ABCDEF1);
    agent->user_data = NULL;
    agent->choose_bid = random_bot_choose_bid;
    agent->choose_card = random_bot_choose_card;
}
