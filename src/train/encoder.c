#include "encoder.h"

#include <string.h>

void cb_encode_obs(const CallbreakState *state, int player, float out_obs[CB_OBS_DIM]) {
    memset(out_obs, 0, sizeof(float) * CB_OBS_DIM);

    /* 0..51: My hand (52 binary) */
    uint64_t my_hand = state->hands[player];
    for (int c = 0; c < CB_NUM_CARDS; ++c) {
        if ((my_hand & cb_card_bit(c)) != 0) {
            out_obs[c] = 1.0f;
        }
    }

    /* 52..103: Cards played globally (52 binary) */
    uint64_t played = state->played_mask;
    for (int c = 0; c < CB_NUM_CARDS; ++c) {
        if ((played & cb_card_bit(c)) != 0) {
            out_obs[52 + c] = 1.0f;
        }
    }

    /* 104..259: Current trick cards for P1, P2, P3 (relative to active player, 3 * 52 = 156 binary) */
    for (int k = 0; k < state->trick_count; ++k) {
        int tp = state->trick_players[k];
        int tc = state->trick_cards[k];
        if (tp >= 0 && tc >= 0 && tc < CB_NUM_CARDS) {
            int rel = (tp - player + CB_NUM_PLAYERS) % CB_NUM_PLAYERS;
            if (rel >= 1 && rel <= 3) {
                out_obs[104 + (rel - 1) * CB_NUM_CARDS + tc] = 1.0f;
            }
        }
    }

    /* 260..271: Opponent void flags for P1, P2, P3 (3 * 4 = 12 binary) */
    for (int rel = 1; rel <= 3; ++rel) {
        int opp = (player + rel) % CB_NUM_PLAYERS;
        uint8_t voids = state->void_suits[opp];
        for (int s = 0; s < CB_NUM_SUITS; ++s) {
            if ((voids & (1U << s)) != 0) {
                out_obs[260 + (rel - 1) * CB_NUM_SUITS + s] = 1.0f;
            }
        }
    }

    /* 272..275: Bids made (4 floats / 8.0) rotated to active player */
    for (int rel = 0; rel < CB_NUM_PLAYERS; ++rel) {
        int p = (player + rel) % CB_NUM_PLAYERS;
        out_obs[272 + rel] = (float)state->bids[p] / 8.0f;
    }

    /* 276..279: Tricks won (4 floats / 13.0) rotated to active player */
    for (int rel = 0; rel < CB_NUM_PLAYERS; ++rel) {
        int p = (player + rel) % CB_NUM_PLAYERS;
        out_obs[276 + rel] = (float)state->tricks_won[p] / 13.0f;
    }

    /* 280: Tricks remaining / 13.0 */
    out_obs[280] = (float)(CB_HAND_SIZE - state->tricks_played) / 13.0f;

    /* 281: Phase flag (0 = bidding, 1 = playing) */
    out_obs[281] = (state->phase == CB_PHASE_PLAYING) ? 1.0f : 0.0f;
}

void cb_encode_legal_mask(const CallbreakState *state, uint8_t out_mask[CB_ACTION_DIM]) {
    memset(out_mask, 0, sizeof(uint8_t) * CB_ACTION_DIM);

    if (state->phase == CB_PHASE_BIDDING) {
        uint64_t legal_bids = cb_get_legal_bids(state);
        for (int b = CB_MIN_BID; b <= CB_MAX_BID; ++b) {
            if ((legal_bids & (UINT64_C(1) << b)) != 0) {
                out_mask[b - CB_MIN_BID] = 1;
            }
        }
    } else if (state->phase == CB_PHASE_PLAYING) {
        uint64_t legal_cards = cb_get_legal_moves(state);
        for (int c = 0; c < CB_NUM_CARDS; ++c) {
            if ((legal_cards & cb_card_bit(c)) != 0) {
                out_mask[8 + c] = 1;
            }
        }
    }
}
