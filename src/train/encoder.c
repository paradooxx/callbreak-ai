#include "encoder.h"

#include <string.h>

static float clampf(float x, float lo, float hi) {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

void cb_encode_obs(const CallbreakState *state, int player, float out_obs[CB_OBS_DIM]) {
    memset(out_obs, 0, sizeof(float) * CB_OBS_DIM);

    uint64_t my_hand = state->hands[player];
    uint64_t played = state->played_mask;
    uint64_t unseen_opp = ~(played | my_hand);

    /* 0..51: My current hand (52 binary) */
    for (int c = 0; c < CB_NUM_CARDS; ++c) {
        if ((my_hand & cb_card_bit(c)) != 0) {
            out_obs[c] = 1.0f;

            /* 428..479: Boss-card flag (no unplayed card of same suit higher than c exists outside my hand) */
            int suit = cb_card_suit(c);
            int rank = cb_card_rank(c);
            if ((cb_higher_rank_mask(suit, rank) & unseen_opp) == 0) {
                out_obs[428 + c] = 1.0f;
            }
        }
    }

    /* 52..103: Cards played globally (52 binary) */
    for (int c = 0; c < CB_NUM_CARDS; ++c) {
        if ((played & cb_card_bit(c)) != 0) {
            out_obs[52 + c] = 1.0f;
        }
    }

    /* 104..259: Per-opponent played-card history across the round (P1, P2, P3 * 52 = 156 binary) */
    for (int rel = 1; rel <= 3; ++rel) {
        int opp = (player + rel) % CB_NUM_PLAYERS;
        uint64_t opp_played = state->player_played_mask[opp];
        int base = 104 + (rel - 1) * CB_NUM_CARDS;
        for (int c = 0; c < CB_NUM_CARDS; ++c) {
            if ((opp_played & cb_card_bit(c)) != 0) {
                out_obs[base + c] = 1.0f;
            }
        }
    }

    /* 260..415: Current trick cards for P1, P2, P3 (relative to active player, 3 * 52 = 156 binary) */
    for (int k = 0; k < state->trick_count; ++k) {
        int tp = state->trick_players[k];
        int tc = state->trick_cards[k];
        if (tp >= 0 && tc >= 0 && tc < CB_NUM_CARDS) {
            int rel = (tp - player + CB_NUM_PLAYERS) % CB_NUM_PLAYERS;
            if (rel >= 1 && rel <= 3) {
                out_obs[260 + (rel - 1) * CB_NUM_CARDS + tc] = 1.0f;
            }
        }
    }

    /* 416..427: Opponent void flags for P1, P2, P3 (3 * 4 = 12 binary) */
    for (int rel = 1; rel <= 3; ++rel) {
        int opp = (player + rel) % CB_NUM_PLAYERS;
        uint8_t voids = state->void_suits[opp];
        for (int s = 0; s < CB_NUM_SUITS; ++s) {
            if ((voids & (1U << s)) != 0) {
                out_obs[416 + (rel - 1) * CB_NUM_SUITS + s] = 1.0f;
            }
        }
    }

    /* 480..483: Unseen card counts outside my hand per suit / 13.0 */
    for (int s = 0; s < CB_NUM_SUITS; ++s) {
        int rem = cb_popcount64(cb_suit_mask(s) & unseen_opp);
        out_obs[480 + s] = (float)rem / 13.0f;
    }

    /* 484..495: Bids made (/8), tricks won (/13), and remaining tricks needed (/8) rotated P0..P3 */
    for (int rel = 0; rel < CB_NUM_PLAYERS; ++rel) {
        int p = (player + rel) % CB_NUM_PLAYERS;
        out_obs[484 + rel] = (float)state->bids[p] / 8.0f;
        out_obs[488 + rel] = (float)state->tricks_won[p] / 13.0f;
        int needed = (state->bids[p] > state->tricks_won[p]) ? (state->bids[p] - state->tricks_won[p]) : 0;
        out_obs[492 + rel] = (float)needed / 8.0f;
    }

    /* 496..501: Current trick lead suit one-hot + current winning card strength & trump flag */
    if (state->trick_count > 0) {
        int lead_suit = cb_card_suit(state->trick_cards[0]);
        out_obs[496 + lead_suit] = 1.0f;

        int win_idx = cb_get_trick_winner_idx(state->trick_cards, state->trick_count);
        int win_card = state->trick_cards[win_idx];
        out_obs[500] = (float)(cb_card_rank(win_card) + 1) / 13.0f;
        out_obs[501] = (cb_card_suit(win_card) == CB_SUIT_SPADES) ? 1.0f : 0.0f;
    }

    /* 502: Tricks remaining / 13.0 */
    out_obs[502] = (float)(CB_HAND_SIZE - state->tricks_played) / 13.0f;

    /* 503: Phase flag (0 = bidding, 1 = playing) */
    out_obs[503] = (state->phase == CB_PHASE_PLAYING) ? 1.0f : 0.0f;

    /* 504..507: Match progress and relative cumulative scores */
    out_obs[504] = (state->total_rounds > 0) ? ((float)state->current_round / (float)state->total_rounds) : 0.0f;
    for (int rel = 1; rel <= 3; ++rel) {
        int opp = (player + rel) % CB_NUM_PLAYERS;
        float diff = (state->total_scores[player] - state->total_scores[opp]) / 20.0f;
        out_obs[504 + rel] = clampf(diff, -1.0f, 1.0f);
    }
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
