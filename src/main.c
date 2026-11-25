#include "agents/agent.h"
#include "core/callbreak.h"
#include "ui/renderer.h"
#include "raylib.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int run_headless_mode(int num_games) {
    CallbreakAgent bots[CB_NUM_PLAYERS];
    cb_random_bot_init(&bots[0], "Bot-0", UINT64_C(0x1111111111111111));
    cb_random_bot_init(&bots[1], "Bot-1", UINT64_C(0x2222222222222222));
    cb_random_bot_init(&bots[2], "Bot-2", UINT64_C(0x3333333333333333));
    cb_random_bot_init(&bots[3], "Bot-3", UINT64_C(0x4444444444444444));

    long long illegal_moves = 0;
    clock_t start_t = clock();

    for (int g = 0; g < num_games; ++g) {
        CallbreakState state;
        cb_init_match(&state, CB_DEFAULT_ROUNDS, UINT64_C(0x9E3779B97F4A7C15) * (uint64_t)(g + 1));

        while (state.phase != CB_PHASE_MATCH_OVER) {
            if (state.phase == CB_PHASE_BIDDING) {
                int p = state.current_player;
                int bid = bots[p].choose_bid(&bots[p], &state, cb_get_legal_bids(&state));
                if (!cb_apply_bid(&state, bid)) {
                    illegal_moves++;
                    break;
                }
            } else if (state.phase == CB_PHASE_PLAYING) {
                int p = state.current_player;
                int card = bots[p].choose_card(&bots[p], &state, cb_get_legal_moves(&state));
                if (!cb_apply_card(&state, card)) {
                    illegal_moves++;
                    break;
                }
            } else if (state.phase == CB_PHASE_ROUND_OVER) {
                cb_next_round(&state);
            }
        }
    }

    clock_t end_t = clock();
    double elapsed = (double)(end_t - start_t) / (double)CLOCKS_PER_SEC;
    if (elapsed < 1e-6) {
        elapsed = 1e-6;
    }

    printf("Headless mode (--headless): %d games in %.3f s (%.1f games/sec), illegal moves = %lld\n",
           num_games, elapsed, (double)num_games / elapsed, illegal_moves);
    return (illegal_moves == 0) ? 0 : 1;
}

int main(int argc, char **argv) {
    uint64_t seed = (uint64_t)time(NULL) ^ UINT64_C(0x517CC1B727220A95);

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--headless") == 0) {
            int num_games = 100000;
            if (i + 1 < argc) {
                long v = strtol(argv[i + 1], NULL, 10);
                if (v > 0 && v <= 10000000L) {
                    num_games = (int)v;
                }
            }
            return run_headless_mode(num_games);
        }
        if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        }
    }

    SetConfigFlags(FLAG_MSAA_4X_HINT);
    InitWindow(CB_WINDOW_WIDTH, CB_WINDOW_HEIGHT, "Callbreak - 4-Player Card Game");
    SetTargetFPS(60);

    CallbreakUI ui;
    cb_ui_init(&ui);

    CallbreakState state;
    cb_init_match(&state, CB_DEFAULT_ROUNDS, seed);

    CallbreakAgent bots[CB_NUM_PLAYERS];
    memset(bots, 0, sizeof(bots));
    cb_random_bot_init(&bots[1], "West Bot", seed ^ UINT64_C(0xA1B2C3D4E5F60718));
    cb_random_bot_init(&bots[2], "North Bot", seed ^ UINT64_C(0x2B3C4D5E6F708192));
    cb_random_bot_init(&bots[3], "East Bot", seed ^ UINT64_C(0xC3D4E5F60718293A));

    while (!WindowShouldClose()) {
        float dt = GetFrameTime();
        cb_ui_update(&ui, &state, bots, dt);

        BeginDrawing();
        cb_ui_draw(&ui, &state);
        EndDrawing();
    }

    cb_ui_shutdown(&ui);
    CloseWindow();
    return 0;
}
