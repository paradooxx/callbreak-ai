#ifndef CALLBREAK_ENCODER_H
#define CALLBREAK_ENCODER_H

#include "../core/callbreak.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 508-float observation breakdown:
   0..51   : My current hand (52 binary)
   52..103 : Globally played cards this round (52 binary)
   104..259: Cards played by P1, P2, P3 across this round (3 * 52 = 156 binary)
   260..415: Current trick cards played by P1, P2, P3 (3 * 52 = 156 binary)
   416..427: Revealed suit voids for P1, P2, P3 (3 * 4 = 12 binary)
   428..479: Boss-card flags for cards in my hand (52 binary: highest unseen in suit)
   480..483: Unseen card counts outside my hand per suit / 13.0f (4 floats)
   484..487: Bids placed by P0..P3 / 8.0f (4 floats)
   488..491: Tricks won by P0..P3 / 13.0f (4 floats)
   492..495: Tricks still needed to meet bid max(0, bid - won) / 8.0f (4 floats)
   496..499: Current trick lead suit one-hot (4 binary)
   500..501: Current trick winning card rank / 13.0f, and is-trump flag (2 floats)
   502     : Tricks remaining / 13.0f (1 float)
   503     : Phase flag (0 = bidding, 1 = playing) (1 binary)
   504..507: Round progress + relative cumulative match score diffs / 20.0f (4 floats) */
#define CB_OBS_DIM    508
#define CB_ACTION_DIM 60

/* Encode state from the perspective of `player` (P0=player, P1=+1, P2=+2, P3=+3) into 508 floats. */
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
