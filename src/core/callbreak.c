#include "callbreak.h"

#include <stdio.h>
#include <string.h>

static uint64_t cb_higher_rank_mask(int suit, int rank) {
    if (rank >= CB_RANK_A) {
        return 0;
    }
    uint64_t suit_bits = cb_suit_mask(suit);
    uint64_t up_to_rank = ((UINT64_C(1) << (rank + 1)) - UINT64_C(1)) << (suit * CB_NUM_RANKS);
    return suit_bits & ~up_to_rank;
}

static bool cb_card_beats(int candidate, int current_best, int lead_suit) {
    int cand_suit = cb_card_suit(candidate);
    int best_suit = cb_card_suit(current_best);
    int cand_rank = cb_card_rank(candidate);
    int best_rank = cb_card_rank(current_best);

    if (cand_suit == CB_SUIT_SPADES) {
        if (best_suit != CB_SUIT_SPADES) {
            return true;
        }
        return cand_rank > best_rank;
    }

    if (best_suit == CB_SUIT_SPADES) {
        return false;
    }

    if (cand_suit == lead_suit && best_suit == lead_suit) {
        return cand_rank > best_rank;
    }

    return false;
}

int cb_get_trick_winner_idx(const int cards[], int count) {
    if (count <= 0) {
        return 0;
    }
    int lead_suit = cb_card_suit(cards[0]);
    int best_idx = 0;
    for (int i = 1; i < count; ++i) {
        if (cb_card_beats(cards[i], cards[best_idx], lead_suit)) {
            best_idx = i;
        }
    }
    return best_idx;
}

void cb_init_match(CallbreakState *state, int total_rounds, uint64_t seed) {
    memset(state, 0, sizeof(*state));
    state->rng_state = (seed != 0) ? seed : UINT64_C(0xCAFEBABEDEADBEEF);

    if (total_rounds <= 0) {
        total_rounds = CB_DEFAULT_ROUNDS;
    } else if (total_rounds > CB_MAX_ROUNDS) {
        total_rounds = CB_MAX_ROUNDS;
    }
    state->total_rounds = total_rounds;
    state->dealer = CB_NUM_PLAYERS - 1; /* Player 0 bids & leads first in round 0 */
    state->current_round = 0;

    cb_start_round(state);
}

void cb_start_round(CallbreakState *state) {
    for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
        state->hands[p] = 0;
        state->void_suits[p] = 0;
        state->bids[p] = 0;
        state->tricks_won[p] = 0;
        state->trick_cards[p] = -1;
        state->trick_players[p] = -1;
        state->last_trick_cards[p] = -1;
        state->last_trick_players[p] = -1;
    }

    state->played_mask = 0;
    state->bids_placed = 0;
    state->tricks_played = 0;
    state->trick_count = 0;
    state->last_trick_winner = -1;
    state->has_last_trick = false;

    int deck[CB_NUM_CARDS];
    for (int i = 0; i < CB_NUM_CARDS; ++i) {
        deck[i] = i;
    }

    /* Redeal if any player has zero Spades (standard Callbreak rule). */
    bool all_have_spades = false;
    while (!all_have_spades) {
        for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
            state->hands[p] = 0;
        }

        for (int i = CB_NUM_CARDS - 1; i > 0; --i) {
            uint32_t j = cb_rng_range(&state->rng_state, (uint32_t)(i + 1));
            int tmp = deck[i];
            deck[i] = deck[j];
            deck[j] = tmp;
        }

        for (int i = 0; i < CB_NUM_CARDS; ++i) {
            int player = i % CB_NUM_PLAYERS;
            state->hands[player] |= cb_card_bit(deck[i]);
        }

        all_have_spades = true;
        for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
            if ((state->hands[p] & cb_suit_mask(CB_SUIT_SPADES)) == 0) {
                all_have_spades = false;
                break;
            }
        }
    }

    state->current_player = (state->dealer + 1) % CB_NUM_PLAYERS;
    state->phase = CB_PHASE_BIDDING;
}

bool cb_next_round(CallbreakState *state) {
    if (state->phase != CB_PHASE_ROUND_OVER) {
        return false;
    }
    state->current_round++;
    state->dealer = (state->dealer + 1) % CB_NUM_PLAYERS;
    cb_start_round(state);
    return true;
}

uint64_t cb_get_legal_bids(const CallbreakState *state) {
    if (state->phase != CB_PHASE_BIDDING) {
        return 0;
    }
    uint64_t mask = 0;
    for (int b = CB_MIN_BID; b <= CB_MAX_BID; ++b) {
        mask |= UINT64_C(1) << b;
    }
    return mask;
}

bool cb_apply_bid(CallbreakState *state, int bid) {
    if (state->phase != CB_PHASE_BIDDING) {
        return false;
    }
    if (bid < CB_MIN_BID || bid > CB_MAX_BID) {
        return false;
    }

    state->bids[state->current_player] = bid;
    state->bids_placed++;

    if (state->bids_placed >= CB_NUM_PLAYERS) {
        state->phase = CB_PHASE_PLAYING;
        state->current_player = (state->dealer + 1) % CB_NUM_PLAYERS;
    } else {
        state->current_player = (state->current_player + 1) % CB_NUM_PLAYERS;
    }
    return true;
}

uint64_t cb_get_legal_moves(const CallbreakState *state) {
    if (state->phase != CB_PHASE_PLAYING) {
        return 0;
    }

    uint64_t hand = state->hands[state->current_player];
    if (hand == 0) {
        return 0;
    }

    /* 1. Leading: any card in hand is legal. */
    if (state->trick_count == 0) {
        return hand;
    }

    int lead_suit = cb_card_suit(state->trick_cards[0]);
    int win_idx = cb_get_trick_winner_idx(state->trick_cards, state->trick_count);
    int win_card = state->trick_cards[win_idx];
    int win_suit = cb_card_suit(win_card);
    int win_rank = cb_card_rank(win_card);
    bool trump_played = (win_suit == CB_SUIT_SPADES);

    uint64_t suit_cards = hand & cb_suit_mask(lead_suit);

    /* 2. Following Suit */
    if (suit_cards != 0) {
        if (lead_suit == CB_SUIT_SPADES || !trump_played) {
            uint64_t higher = suit_cards & cb_higher_rank_mask(lead_suit, win_rank);
            if (higher != 0) {
                return higher;
            }
        }
        return suit_cards;
    }

    /* 3. Trumping (Void in Lead Suit) */
    uint64_t spade_cards = hand & cb_suit_mask(CB_SUIT_SPADES);
    if (spade_cards != 0) {
        if (trump_played) {
            uint64_t higher_spades = spade_cards & cb_higher_rank_mask(CB_SUIT_SPADES, win_rank);
            if (higher_spades != 0) {
                return higher_spades;
            }
            /* Unable to beat current winning Spade -> fall through to Sloughing */
        } else {
            return spade_cards;
        }
    }

    /* 4. Sloughing: void in lead suit and no Spades or cannot beat winning Spade */
    return hand;
}

bool cb_apply_card(CallbreakState *state, int card) {
    if (state->phase != CB_PHASE_PLAYING) {
        return false;
    }
    if (card < 0 || card >= CB_NUM_CARDS) {
        return false;
    }

    uint64_t legal = cb_get_legal_moves(state);
    uint64_t bit = cb_card_bit(card);
    if ((legal & bit) == 0) {
        return false;
    }

    int p = state->current_player;
    if (state->trick_count > 0) {
        int lead_suit = cb_card_suit(state->trick_cards[0]);
        if (cb_card_suit(card) != lead_suit) {
            state->void_suits[p] |= (uint8_t)(1U << lead_suit);
        }
    }

    state->hands[p] &= ~bit;
    state->played_mask |= bit;

    state->trick_cards[state->trick_count] = card;
    state->trick_players[state->trick_count] = p;
    state->trick_count++;

    if (state->trick_count < CB_NUM_PLAYERS) {
        state->current_player = (p + 1) % CB_NUM_PLAYERS;
        return true;
    }

    /* Trick complete */
    int win_idx = cb_get_trick_winner_idx(state->trick_cards, CB_NUM_PLAYERS);
    int winner = state->trick_players[win_idx];

    for (int i = 0; i < CB_NUM_PLAYERS; ++i) {
        state->last_trick_cards[i] = state->trick_cards[i];
        state->last_trick_players[i] = state->trick_players[i];
        state->trick_cards[i] = -1;
        state->trick_players[i] = -1;
    }
    state->last_trick_winner = winner;
    state->has_last_trick = true;

    state->tricks_won[winner]++;
    state->tricks_played++;
    state->trick_count = 0;

    if (state->tricks_played >= CB_HAND_SIZE) {
        int r = state->current_round;
        for (int i = 0; i < CB_NUM_PLAYERS; ++i) {
            int bid = state->bids[i];
            int won = state->tricks_won[i];
            float score = (won >= bid)
                              ? ((float)bid + 0.1f * (float)(won - bid))
                              : (-(float)bid);
            state->round_scores[r][i] = score;
            state->total_scores[i] += score;
        }
        if (state->current_round + 1 >= state->total_rounds) {
            state->phase = CB_PHASE_MATCH_OVER;
        } else {
            state->phase = CB_PHASE_ROUND_OVER;
        }
    } else {
        state->current_player = winner;
    }

    return true;
}

int cb_get_match_winner(const CallbreakState *state) {
    int best_player = 0;
    float best_score = state->total_scores[0];
    for (int i = 1; i < CB_NUM_PLAYERS; ++i) {
        if (state->total_scores[i] > best_score) {
            best_score = state->total_scores[i];
            best_player = i;
        }
    }
    return best_player;
}

int cb_extract_hand_cards(uint64_t hand_mask, int out_cards[CB_HAND_SIZE]) {
    int count = 0;
    for (int c = 0; c < CB_NUM_CARDS && count < CB_HAND_SIZE; ++c) {
        if ((hand_mask & cb_card_bit(c)) != 0) {
            out_cards[count++] = c;
        }
    }
    return count;
}

void cb_card_to_string(int card, char *buf, size_t buf_size) {
    static const char suit_chars[CB_NUM_SUITS] = {'C', 'D', 'H', 'S'};
    static const char *rank_strs[CB_NUM_RANKS] = {
        "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"
    };
    if (card < 0 || card >= CB_NUM_CARDS || buf_size == 0) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return;
    }
    snprintf(buf, buf_size, "%c%s", suit_chars[cb_card_suit(card)], rank_strs[cb_card_rank(card)]);
}
