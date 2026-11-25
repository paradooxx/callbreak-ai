#include "../agents/agent.h"
#include "../core/callbreak.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static int parse_num_games(int argc, char **argv) {
    if (argc >= 2) {
        long val = strtol(argv[1], NULL, 10);
        if (val > 0 && val <= 10000000L) {
            return (int)val;
        }
    }
    return 100000;
}

int main(int argc, char **argv) {
    int num_games = parse_num_games(argc, argv);

    CallbreakAgent bots[CB_NUM_PLAYERS];
    cb_random_bot_init(&bots[0], "Bot-0", UINT64_C(0x1111111111111111));
    cb_random_bot_init(&bots[1], "Bot-1", UINT64_C(0x2222222222222222));
    cb_random_bot_init(&bots[2], "Bot-2", UINT64_C(0x3333333333333333));
    cb_random_bot_init(&bots[3], "Bot-3", UINT64_C(0x4444444444444444));

    int wins[CB_NUM_PLAYERS] = {0};
    double score_sums[CB_NUM_PLAYERS] = {0.0};
    long long total_rounds = 0;
    long long total_tricks = 0;
    long long illegal_moves = 0;
    long long invariant_errors = 0;

    clock_t start_t = clock();

    for (int g = 0; g < num_games; ++g) {
        CallbreakState state;
        uint64_t seed = UINT64_C(0x9E3779B97F4A7C15) * (uint64_t)(g + 1);
        cb_init_match(&state, CB_DEFAULT_ROUNDS, seed);

        while (state.phase != CB_PHASE_MATCH_OVER) {
            if (state.phase == CB_PHASE_BIDDING) {
                int p = state.current_player;
                uint64_t legal = cb_get_legal_bids(&state);
                int bid = bots[p].choose_bid(&bots[p], &state, legal);
                if (!cb_apply_bid(&state, bid)) {
                    illegal_moves++;
                    break;
                }
            } else if (state.phase == CB_PHASE_PLAYING) {
                int p = state.current_player;
                uint64_t legal = cb_get_legal_moves(&state);
                if (legal == 0 || (legal & ~state.hands[p]) != 0) {
                    invariant_errors++;
                    break;
                }
                int card = bots[p].choose_card(&bots[p], &state, legal);
                if (!cb_apply_card(&state, card)) {
                    illegal_moves++;
                    break;
                }
            } else if (state.phase == CB_PHASE_ROUND_OVER) {
                int trick_sum = 0;
                for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
                    trick_sum += state.tricks_won[p];
                    if (state.hands[p] != 0) {
                        invariant_errors++;
                    }
                }
                if (trick_sum != CB_HAND_SIZE) {
                    invariant_errors++;
                }
                total_rounds++;
                total_tricks += trick_sum;
                if (!cb_next_round(&state)) {
                    invariant_errors++;
                    break;
                }
            }
        }

        if (state.phase == CB_PHASE_MATCH_OVER) {
            int trick_sum = 0;
            for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
                trick_sum += state.tricks_won[p];
                if (state.hands[p] != 0) {
                    invariant_errors++;
                }
                score_sums[p] += (double)state.total_scores[p];
            }
            if (trick_sum != CB_HAND_SIZE) {
                invariant_errors++;
            }
            total_rounds++;
            total_tricks += trick_sum;

            int winner = cb_get_match_winner(&state);
            wins[winner]++;
        }
    }

    clock_t end_t = clock();
    double elapsed = (double)(end_t - start_t) / (double)CLOCKS_PER_SEC;
    if (elapsed < 1e-6) {
        elapsed = 1e-6;
    }

    printf("Callbreak Headless Verification\n");
    printf("===============================\n");
    printf("Games simulated  : %d (%d rounds/match)\n", num_games, CB_DEFAULT_ROUNDS);
    printf("Total rounds     : %lld\n", total_rounds);
    printf("Total tricks     : %lld\n", total_tricks);
    printf("Elapsed time     : %.3f s\n", elapsed);
    printf("Throughput       : %.1f games/sec (%.1f rounds/sec)\n",
           (double)num_games / elapsed, (double)total_rounds / elapsed);
    printf("Illegal moves    : %lld\n", illegal_moves);
    printf("Invariant errors : %lld\n", invariant_errors);
    printf("\nPer-bot stats:\n");
    for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
        printf("  %s: wins = %6d (%5.2f%%), avg score = %6.2f\n",
               bots[p].name,
               wins[p],
               100.0 * (double)wins[p] / (double)num_games,
               score_sums[p] / (double)num_games);
    }

    return (illegal_moves == 0 && invariant_errors == 0) ? 0 : 1;
}
