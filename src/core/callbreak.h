#ifndef CALLBREAK_H
#define CALLBREAK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CB_NUM_PLAYERS   4
#define CB_NUM_CARDS     52
#define CB_HAND_SIZE     13
#define CB_NUM_SUITS     4
#define CB_NUM_RANKS     13
#define CB_DEFAULT_ROUNDS 5
#define CB_MAX_ROUNDS    16
#define CB_MIN_BID       1
#define CB_MAX_BID       8

typedef enum {
    CB_SUIT_CLUBS = 0,
    CB_SUIT_DIAMONDS = 1,
    CB_SUIT_HEARTS = 2,
    CB_SUIT_SPADES = 3 /* Always trump */
} CallbreakSuit;

typedef enum {
    CB_RANK_2 = 0,
    CB_RANK_3 = 1,
    CB_RANK_4 = 2,
    CB_RANK_5 = 3,
    CB_RANK_6 = 4,
    CB_RANK_7 = 5,
    CB_RANK_8 = 6,
    CB_RANK_9 = 7,
    CB_RANK_10 = 8,
    CB_RANK_J = 9,
    CB_RANK_Q = 10,
    CB_RANK_K = 11,
    CB_RANK_A = 12
} CallbreakRank;

typedef enum {
    CB_PHASE_BIDDING = 0,
    CB_PHASE_PLAYING = 1,
    CB_PHASE_ROUND_OVER = 2,
    CB_PHASE_MATCH_OVER = 3
} CallbreakPhase;

typedef struct {
    uint64_t rng_state;

    uint64_t hands[CB_NUM_PLAYERS];
    uint64_t played_mask;
    uint64_t player_played_mask[CB_NUM_PLAYERS]; /* Cards played by each seat this round */
    uint8_t void_suits[CB_NUM_PLAYERS]; /* 4-bit suit mask of revealed voids per player */

    int bids[CB_NUM_PLAYERS];
    int bids_placed;

    int tricks_won[CB_NUM_PLAYERS];
    int tricks_played;

    int trick_cards[CB_NUM_PLAYERS];
    int trick_players[CB_NUM_PLAYERS];
    int trick_count;

    int last_trick_cards[CB_NUM_PLAYERS];
    int last_trick_players[CB_NUM_PLAYERS];
    int last_trick_winner;
    bool has_last_trick;

    int dealer;
    int current_player;
    int current_round; /* 0-indexed: 0 .. total_rounds - 1 */
    int total_rounds;
    CallbreakPhase phase;

    float round_scores[CB_MAX_ROUNDS][CB_NUM_PLAYERS];
    float total_scores[CB_NUM_PLAYERS];
} CallbreakState;

static inline int cb_card_suit(int card) {
    return card / CB_NUM_RANKS;
}

static inline int cb_card_rank(int card) {
    return card % CB_NUM_RANKS;
}

static inline int cb_make_card(CallbreakSuit suit, CallbreakRank rank) {
    return ((int)suit * CB_NUM_RANKS) + (int)rank;
}

static inline uint64_t cb_card_bit(int card) {
    return UINT64_C(1) << card;
}

static inline uint64_t cb_suit_mask(int suit) {
    return UINT64_C(0x1FFF) << (suit * CB_NUM_RANKS);
}

static inline uint64_t cb_higher_rank_mask(int suit, int rank) {
    if (rank >= CB_RANK_A) {
        return 0;
    }
    uint64_t suit_bits = cb_suit_mask(suit);
    uint64_t up_to_rank = ((UINT64_C(1) << (rank + 1)) - UINT64_C(1)) << (suit * CB_NUM_RANKS);
    return suit_bits & ~up_to_rank;
}

static inline int cb_popcount64(uint64_t x) {
    /* Portable SWAR popcount for strict C99 compatibility */
    x = x - ((x >> 1) & UINT64_C(0x5555555555555555));
    x = (x & UINT64_C(0x3333333333333333)) + ((x >> 2) & UINT64_C(0x3333333333333333));
    x = (x + (x >> 4)) & UINT64_C(0x0F0F0F0F0F0F0F0F);
    return (int)((x * UINT64_C(0x0101010101010101)) >> 56);
}

static inline uint64_t cb_rng_next(uint64_t *rng_state) {
    uint64_t x = *rng_state;
    if (x == 0) {
        x = UINT64_C(0x9E3779B97F4A7C15);
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    return x * UINT64_C(0x2545F4914F6CDD1D);
}

static inline uint32_t cb_rng_range(uint64_t *rng_state, uint32_t bound) {
    if (bound <= 1) {
        return 0;
    }
    return (uint32_t)(cb_rng_next(rng_state) % bound);
}

/* Initialize a new match (default 5 rounds if total_rounds <= 0) and deal round 0. */
void cb_init_match(CallbreakState *state, int total_rounds, uint64_t seed);

/* Deal cards and reset round-level state for state->current_round. */
void cb_start_round(CallbreakState *state);

/* Advance from CB_PHASE_ROUND_OVER to the next round and deal. Returns false if match is over. */
bool cb_next_round(CallbreakState *state);

/* Bitmask of legal bids: bit b (1ULL << b) is set for each valid bid b in [1..8]. */
uint64_t cb_get_legal_bids(const CallbreakState *state);

/* Apply a bid [1..8] for state->current_player. Returns false if illegal. */
bool cb_apply_bid(CallbreakState *state, int bid);

/* Bitmask of legal card indices [0..51] for state->current_player. */
uint64_t cb_get_legal_moves(const CallbreakState *state);

/* Apply a card play [0..51] for state->current_player. Returns false if illegal. */
bool cb_apply_card(CallbreakState *state, int card);

/* Return the winning player index from a trick of count cards (1..4). */
int cb_get_trick_winner_idx(const int cards[], int count);

/* Return the player with the highest cumulative score. */
int cb_get_match_winner(const CallbreakState *state);

/* Extract sorted card indices from a bitboard hand into out_cards. Returns card count. */
int cb_extract_hand_cards(uint64_t hand_mask, int out_cards[CB_HAND_SIZE]);

/* Format card as a short string like "SA", "H10", "C2". */
void cb_card_to_string(int card, char *buf, size_t buf_size);

#ifdef __cplusplus
}
#endif

#endif /* CALLBREAK_H */
