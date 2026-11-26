#ifndef CALLBREAK_ENCODER_H
#define CALLBREAK_ENCODER_H

#include "../core/callbreak.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CB_OBS_DIM    282
#define CB_ACTION_DIM 60

/* Encode state from the perspective of `player` (P0=player, P1=+1, P2=+2, P3=+3) into 282 floats. */
void cb_encode_obs(const CallbreakState *state, int player, float out_obs[CB_OBS_DIM]);

/* Encode legal actions for state->current_player into 60-byte binary mask (0..7 bids, 8..59 cards). */
void cb_encode_legal_mask(const CallbreakState *state, uint8_t out_mask[CB_ACTION_DIM]);

static inline int cb_action_to_bid(int action) {
    return action + CB_MIN_BID;
}

static inline int cb_action_to_card(int action) {
    return action - 8;
}

#ifdef __cplusplus
}
#endif

#endif /* CALLBREAK_ENCODER_H */
