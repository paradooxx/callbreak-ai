#include "renderer.h"

#include <stdio.h>
#include <string.h>

static const float BOT_ACTION_DELAY = 0.28f;
static const float TRICK_PAUSE_DURATION = 0.85f;

static const float HUMAN_CARD_W = 88.0f;
static const float HUMAN_CARD_H = 128.0f;
static const float HUMAN_CARD_STEP = 58.0f;
static const float HUMAN_BASE_Y = 558.0f;
static const float HUMAN_LEGAL_RAISE = 14.0f;
static const float HUMAN_HOVER_RAISE = 26.0f;

static const float TRICK_CARD_W = 86.0f;
static const float TRICK_CARD_H = 125.0f;

static const float MINI_BACK_W = 46.0f;
static const float MINI_BACK_H = 67.0f;

static const char *PLAYER_NAMES[CB_NUM_PLAYERS] = {
    "You",
    "West Bot",
    "North Bot",
    "East Bot"
};

static Rectangle get_human_card_rect(int idx, int count, bool is_legal, bool is_hovered, bool highlight_turn) {
    float total_w = (count > 0) ? ((float)(count - 1) * HUMAN_CARD_STEP + HUMAN_CARD_W) : HUMAN_CARD_W;
    float start_x = ((float)CB_WINDOW_WIDTH - total_w) * 0.5f;
    float x = start_x + (float)idx * HUMAN_CARD_STEP;
    float y = HUMAN_BASE_Y;
    if (highlight_turn && is_legal) {
        y -= is_hovered ? HUMAN_HOVER_RAISE : HUMAN_LEGAL_RAISE;
    }
    return (Rectangle){x, y, HUMAN_CARD_W, HUMAN_CARD_H};
}

static Rectangle get_bid_button_rect(int bid) {
    float btn_w = 56.0f;
    float btn_h = 48.0f;
    float gap = 10.0f;
    float total_w = 8.0f * btn_w + 7.0f * gap;
    float start_x = ((float)CB_WINDOW_WIDTH - total_w) * 0.5f;
    float x = start_x + (float)(bid - 1) * (btn_w + gap);
    float y = 434.0f;
    return (Rectangle){x, y, btn_w, btn_h};
}

static Rectangle get_modal_action_rect(const CallbreakState *state) {
    float modal_h = (state->phase == CB_PHASE_MATCH_OVER) ? 430.0f : 390.0f;
    float modal_y = ((float)CB_WINDOW_HEIGHT - modal_h) * 0.5f;
    float btn_w = 210.0f;
    float btn_h = 46.0f;
    float btn_x = ((float)CB_WINDOW_WIDTH - btn_w) * 0.5f;
    float btn_y = modal_y + modal_h - 68.0f;
    return (Rectangle){btn_x, btn_y, btn_w, btn_h};
}

static Rectangle get_trick_slot_rect(int player) {
    switch (player) {
        case 0: return (Rectangle){597.0f, 355.0f, TRICK_CARD_W, TRICK_CARD_H};
        case 1: return (Rectangle){475.0f, 275.0f, TRICK_CARD_W, TRICK_CARD_H};
        case 2: return (Rectangle){597.0f, 195.0f, TRICK_CARD_W, TRICK_CARD_H};
        case 3: return (Rectangle){719.0f, 275.0f, TRICK_CARD_W, TRICK_CARD_H};
        default: return (Rectangle){597.0f, 275.0f, TRICK_CARD_W, TRICK_CARD_H};
    }
}

static void draw_procedural_suit_pip(int suit, float cx, float cy, float scale, Color col) {
    if (suit == CB_SUIT_DIAMONDS) {
        Vector2 top = {cx, cy - 11.0f * scale};
        Vector2 right = {cx + 8.5f * scale, cy};
        Vector2 bottom = {cx, cy + 11.0f * scale};
        Vector2 left = {cx - 8.5f * scale, cy};
        DrawTriangle(top, left, right, col);
        DrawTriangle(bottom, right, left, col);
    } else if (suit == CB_SUIT_HEARTS) {
        DrawCircle((int)(cx - 4.2f * scale), (int)(cy - 3.0f * scale), 5.0f * scale, col);
        DrawCircle((int)(cx + 4.2f * scale), (int)(cy - 3.0f * scale), 5.0f * scale, col);
        Vector2 a = {cx - 9.0f * scale, cy - 1.5f * scale};
        Vector2 b = {cx, cy + 10.0f * scale};
        Vector2 c = {cx + 9.0f * scale, cy - 1.5f * scale};
        DrawTriangle(a, b, c, col);
    } else if (suit == CB_SUIT_SPADES) {
        Vector2 a = {cx, cy - 11.0f * scale};
        Vector2 b = {cx - 8.8f * scale, cy + 1.5f * scale};
        Vector2 c = {cx + 8.8f * scale, cy + 1.5f * scale};
        DrawTriangle(a, b, c, col);
        DrawCircle((int)(cx - 4.2f * scale), (int)(cy + 2.5f * scale), 4.8f * scale, col);
        DrawCircle((int)(cx + 4.2f * scale), (int)(cy + 2.5f * scale), 4.8f * scale, col);
        DrawRectangle((int)(cx - 2.0f * scale), (int)(cy + 3.0f * scale),
                      (int)(4.0f * scale), (int)(7.5f * scale), col);
    } else {
        DrawCircle((int)cx, (int)(cy - 4.8f * scale), 4.6f * scale, col);
        DrawCircle((int)(cx - 4.8f * scale), (int)(cy + 2.0f * scale), 4.6f * scale, col);
        DrawCircle((int)(cx + 4.8f * scale), (int)(cy + 2.0f * scale), 4.6f * scale, col);
        DrawRectangle((int)(cx - 2.0f * scale), (int)(cy + 3.0f * scale),
                      (int)(4.0f * scale), (int)(7.5f * scale), col);
    }
}

static void draw_card_face(const CallbreakAssets *assets, int card, Rectangle dst, bool dimmed, Color border_glow, bool draw_glow) {
    /* Soft drop shadow */
    Rectangle shadow = {dst.x + 3.0f, dst.y + 4.0f, dst.width, dst.height};
    DrawRectangleRounded(shadow, 0.08f, 8, (Color){0, 0, 0, 90});

    if (draw_glow) {
        Rectangle glow = {dst.x - 3.0f, dst.y - 3.0f, dst.width + 6.0f, dst.height + 6.0f};
        DrawRectangleRounded(glow, 0.10f, 8, border_glow);
    }

    Color tint = dimmed ? (Color){135, 135, 135, 255} : WHITE;

    if (card >= 0 && card < CB_NUM_CARDS && assets->has_card_texture[card]) {
        Texture2D tex = assets->card_textures[card];
        Rectangle src = {0.0f, 0.0f, (float)tex.width, (float)tex.height};
        DrawRectangleRounded(dst, 0.08f, 8, dimmed ? (Color){195, 195, 195, 255} : WHITE);
        DrawTexturePro(tex, src, dst, (Vector2){0.0f, 0.0f}, 0.0f, tint);
        DrawRectangleRoundedLinesEx(dst, 0.08f, 8, 1.5f, dimmed ? (Color){70, 70, 70, 220} : (Color){35, 35, 35, 180});
    } else {
        /* Procedural fallback card */
        static const char *rank_strs[CB_NUM_RANKS] = {
            "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"
        };
        int suit = cb_card_suit(card);
        int rank = cb_card_rank(card);
        bool is_red = (suit == CB_SUIT_DIAMONDS || suit == CB_SUIT_HEARTS);
        Color card_bg = dimmed ? (Color){165, 165, 165, 255} : (Color){248, 248, 245, 255};
        Color ink = is_red ? (dimmed ? (Color){140, 45, 45, 255} : (Color){195, 28, 36, 255})
                           : (dimmed ? (Color){45, 45, 45, 255} : (Color){24, 28, 34, 255});

        DrawRectangleRounded(dst, 0.08f, 8, card_bg);
        DrawRectangleRoundedLinesEx(dst, 0.08f, 8, 2.0f, (Color){50, 50, 50, 220});

        const char *rstr = (rank >= 0 && rank < CB_NUM_RANKS) ? rank_strs[rank] : "?";
        DrawText(rstr, (int)(dst.x + 8.0f), (int)(dst.y + 6.0f), 20, ink);
        draw_procedural_suit_pip(suit, dst.x + 15.0f, dst.y + 34.0f, 0.65f, ink);
        draw_procedural_suit_pip(suit, dst.x + dst.width * 0.5f, dst.y + dst.height * 0.54f, 1.55f, ink);
    }

    if (dimmed) {
        DrawRectangleRounded(dst, 0.08f, 8, (Color){0, 0, 0, 55});
    }
}

static void draw_card_back(const CallbreakAssets *assets, Rectangle dst) {
    Rectangle shadow = {dst.x + 2.0f, dst.y + 2.0f, dst.width, dst.height};
    DrawRectangleRounded(shadow, 0.10f, 6, (Color){0, 0, 0, 80});

    if (assets->has_back_texture) {
        Texture2D tex = assets->back_texture;
        Rectangle src = {0.0f, 0.0f, (float)tex.width, (float)tex.height};
        DrawTexturePro(tex, src, dst, (Vector2){0.0f, 0.0f}, 0.0f, WHITE);
        DrawRectangleRoundedLinesEx(dst, 0.10f, 6, 1.0f, (Color){240, 240, 240, 170});
    } else {
        DrawRectangleRounded(dst, 0.10f, 6, (Color){245, 245, 245, 255});
        Rectangle inner = {dst.x + 4.0f, dst.y + 4.0f, dst.width - 8.0f, dst.height - 8.0f};
        DrawRectangleRounded(inner, 0.08f, 6, (Color){26, 72, 145, 255});
        DrawRectangleRoundedLinesEx(inner, 0.08f, 6, 1.5f, (Color){210, 180, 95, 220});
    }
}

static void draw_player_badge(int player, float x, float y, float w, float h, const CallbreakState *state, bool is_active) {
    Rectangle box = {x, y, w, h};
    Color bg = is_active ? (Color){20, 56, 36, 235} : (Color){10, 32, 20, 210};
    Color border = is_active ? (Color){246, 204, 72, 255} : (Color){78, 130, 95, 190};

    DrawRectangleRounded(box, 0.22f, 8, bg);
    DrawRectangleRoundedLinesEx(box, 0.22f, 8, is_active ? 2.5f : 1.5f, border);

    char bid_buf[32];
    if (state->bids[player] > 0) {
        snprintf(bid_buf, sizeof(bid_buf), "Won %d / Bid %d", state->tricks_won[player], state->bids[player]);
    } else {
        snprintf(bid_buf, sizeof(bid_buf), "Won %d / Bid -", state->tricks_won[player]);
    }

    char name_buf[40];
    if (state->dealer == player) {
        snprintf(name_buf, sizeof(name_buf), "%s [D]", PLAYER_NAMES[player]);
    } else {
        snprintf(name_buf, sizeof(name_buf), "%s", PLAYER_NAMES[player]);
    }

    Color name_col = is_active ? (Color){255, 224, 110, 255} : (Color){236, 245, 238, 255};
    DrawText(name_buf, (int)(x + 12.0f), (int)(y + 6.0f), 17, name_col);
    DrawText(bid_buf, (int)(x + 12.0f), (int)(y + 27.0f), 15, (Color){185, 224, 195, 255});
}

void cb_ui_init(CallbreakUI *ui) {
    memset(ui, 0, sizeof(*ui));
    cb_assets_load(&ui->assets);
    ui->bot_action_timer = BOT_ACTION_DELAY;
    ui->trick_pause_timer = 0.0f;
    ui->last_seen_tricks_played = 0;
    ui->hovered_card_idx = -1;
    ui->hovered_bid = 0;
    ui->hover_action_btn = false;
}

void cb_ui_shutdown(CallbreakUI *ui) {
    cb_assets_unload(&ui->assets);
}

void cb_ui_update(CallbreakUI *ui, CallbreakState *state, CallbreakAgent bots[CB_NUM_PLAYERS], float dt) {
    Vector2 mouse = GetMousePosition();
    ui->hovered_card_idx = -1;
    ui->hovered_bid = 0;
    ui->hover_action_btn = false;

    /* Reset trick counter tracking if a fresh round started */
    if (state->tricks_played < ui->last_seen_tricks_played) {
        ui->last_seen_tricks_played = state->tricks_played;
    }

    /* Detect newly completed trick -> trigger 0.85s display pause */
    if (state->tricks_played > ui->last_seen_tricks_played) {
        ui->last_seen_tricks_played = state->tricks_played;
        ui->trick_pause_timer = TRICK_PAUSE_DURATION;
    }

    if (ui->trick_pause_timer > 0.0f) {
        ui->trick_pause_timer -= dt;
        if (ui->trick_pause_timer < 0.0f) {
            ui->trick_pause_timer = 0.0f;
        }
        return;
    }

    if (state->phase == CB_PHASE_ROUND_OVER || state->phase == CB_PHASE_MATCH_OVER) {
        Rectangle btn = get_modal_action_rect(state);
        ui->hover_action_btn = CheckCollisionPointRec(mouse, btn);
        bool clicked = ui->hover_action_btn && IsMouseButtonPressed(MOUSE_BUTTON_LEFT);
        bool key_confirm = IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_SPACE);
        if (clicked || key_confirm) {
            if (state->phase == CB_PHASE_ROUND_OVER) {
                cb_next_round(state);
                ui->last_seen_tricks_played = 0;
                ui->bot_action_timer = BOT_ACTION_DELAY;
            } else {
                uint64_t new_seed = state->rng_state ^ UINT64_C(0xA5A5A5A55A5A5A5A);
                cb_init_match(state, state->total_rounds, new_seed);
                ui->last_seen_tricks_played = 0;
                ui->bot_action_timer = BOT_ACTION_DELAY;
            }
        }
        return;
    }

    if (state->phase == CB_PHASE_BIDDING) {
        if (state->current_player == 0) {
            for (int b = CB_MIN_BID; b <= CB_MAX_BID; ++b) {
                Rectangle btn = get_bid_button_rect(b);
                if (CheckCollisionPointRec(mouse, btn)) {
                    ui->hovered_bid = b;
                    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
                        cb_apply_bid(state, b);
                        ui->bot_action_timer = BOT_ACTION_DELAY;
                        return;
                    }
                }
                if (IsKeyPressed(KEY_ONE + (b - 1)) || IsKeyPressed(KEY_KP_1 + (b - 1))) {
                    cb_apply_bid(state, b);
                    ui->bot_action_timer = BOT_ACTION_DELAY;
                    return;
                }
            }
        } else {
            ui->bot_action_timer -= dt;
            if (ui->bot_action_timer <= 0.0f) {
                int p = state->current_player;
                uint64_t legal = cb_get_legal_bids(state);
                int bid = bots[p].choose_bid(&bots[p], state, legal);
                cb_apply_bid(state, bid);
                ui->bot_action_timer = BOT_ACTION_DELAY;
            }
        }
        return;
    }

    if (state->phase == CB_PHASE_PLAYING) {
        if (state->current_player == 0) {
            int cards[CB_HAND_SIZE];
            int count = cb_extract_hand_cards(state->hands[0], cards);
            uint64_t legal_mask = cb_get_legal_moves(state);

            /* Hit-test from rightmost (topmost drawn) to leftmost card */
            for (int i = count - 1; i >= 0; --i) {
                bool is_legal = (legal_mask & cb_card_bit(cards[i])) != 0;
                Rectangle rect = get_human_card_rect(i, count, is_legal, false, true);
                /* Include raised hover margin in hit box for stable hovering */
                if (is_legal) {
                    rect.y -= (HUMAN_HOVER_RAISE - HUMAN_LEGAL_RAISE);
                    rect.height += (HUMAN_HOVER_RAISE - HUMAN_LEGAL_RAISE);
                }
                if (CheckCollisionPointRec(mouse, rect)) {
                    if (is_legal) {
                        ui->hovered_card_idx = i;
                        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
                            cb_apply_card(state, cards[i]);
                            ui->bot_action_timer = BOT_ACTION_DELAY;
                            if (state->tricks_played > ui->last_seen_tricks_played) {
                                ui->last_seen_tricks_played = state->tricks_played;
                                ui->trick_pause_timer = TRICK_PAUSE_DURATION;
                            }
                        }
                    }
                    break;
                }
            }
        } else {
            ui->bot_action_timer -= dt;
            if (ui->bot_action_timer <= 0.0f) {
                int p = state->current_player;
                uint64_t legal = cb_get_legal_moves(state);
                int card = bots[p].choose_card(&bots[p], state, legal);
                cb_apply_card(state, card);
                ui->bot_action_timer = BOT_ACTION_DELAY;
                if (state->tricks_played > ui->last_seen_tricks_played) {
                    ui->last_seen_tricks_played = state->tricks_played;
                    ui->trick_pause_timer = TRICK_PAUSE_DURATION;
                }
            }
        }
    }
}

static void draw_table_background(void) {
    ClearBackground((Color){10, 44, 24, 255});
    DrawRectangleGradientV(0, 0, CB_WINDOW_WIDTH, CB_WINDOW_HEIGHT,
                           (Color){17, 74, 41, 255}, (Color){11, 52, 29, 255});
    DrawEllipse(CB_WINDOW_WIDTH / 2, CB_WINDOW_HEIGHT / 2 - 15, 510.0f, 255.0f, (Color){22, 92, 51, 255});
    DrawEllipseLines(CB_WINDOW_WIDTH / 2, CB_WINDOW_HEIGHT / 2 - 15, 510.0f, 255.0f, (Color){185, 152, 74, 120});
    DrawEllipseLines(CB_WINDOW_WIDTH / 2, CB_WINDOW_HEIGHT / 2 - 15, 496.0f, 243.0f, (Color){255, 255, 255, 24});
}

static void draw_hud(const CallbreakState *state) {
    /* Top-left match status pill */
    Rectangle tl = {18.0f, 16.0f, 248.0f, 66.0f};
    DrawRectangleRounded(tl, 0.18f, 8, (Color){8, 26, 16, 215});
    DrawRectangleRoundedLinesEx(tl, 0.18f, 8, 1.5f, (Color){82, 136, 100, 190});

    char rbuf[48];
    int display_trick = state->tricks_played + ((state->phase == CB_PHASE_PLAYING && state->tricks_played < CB_HAND_SIZE) ? 1 : 0);
    if (state->phase == CB_PHASE_BIDDING) {
        display_trick = 0;
    }
    snprintf(rbuf, sizeof(rbuf), "Round %d / %d", state->current_round + 1, state->total_rounds);
    DrawText(rbuf, 32, 24, 20, (Color){250, 224, 130, 255});

    char tbuf[64];
    snprintf(tbuf, sizeof(tbuf), "Trick %d / 13  |  Trump: Spades", display_trick);
    DrawText(tbuf, 32, 50, 15, (Color){200, 232, 210, 255});

    /* Top-right cumulative scores pill */
    Rectangle tr = {CB_WINDOW_WIDTH - 284.0f, 16.0f, 266.0f, 66.0f};
    DrawRectangleRounded(tr, 0.18f, 8, (Color){8, 26, 16, 215});
    DrawRectangleRoundedLinesEx(tr, 0.18f, 8, 1.5f, (Color){82, 136, 100, 190});

    DrawText("Total Scores", (int)(tr.x + 14.0f), 22, 15, (Color){245, 215, 115, 255});
    char s1[64], s2[64];
    snprintf(s1, sizeof(s1), "You: %5.1f   North: %5.1f", state->total_scores[0], state->total_scores[2]);
    snprintf(s2, sizeof(s2), "West:%5.1f   East:  %5.1f", state->total_scores[1], state->total_scores[3]);
    DrawText(s1, (int)(tr.x + 14.0f), 41, 14, (Color){222, 240, 228, 255});
    DrawText(s2, (int)(tr.x + 14.0f), 58, 14, (Color){222, 240, 228, 255});
}

static void draw_bot_hands(const CallbreakUI *ui, const CallbreakState *state) {
    /* Player 2 (North) */
    bool active_n = (state->phase == CB_PHASE_BIDDING || state->phase == CB_PHASE_PLAYING) &&
                    state->current_player == 2 && ui->trick_pause_timer <= 0.0f;
    draw_player_badge(2, 535.0f, 14.0f, 210.0f, 48.0f, state, active_n);
    int count_n = cb_popcount64(state->hands[2]);
    if (count_n > 0) {
        float step = 22.0f;
        float total_w = (float)(count_n - 1) * step + MINI_BACK_W;
        float sx = ((float)CB_WINDOW_WIDTH - total_w) * 0.5f;
        for (int i = 0; i < count_n; ++i) {
            draw_card_back(&ui->assets, (Rectangle){sx + (float)i * step, 68.0f, MINI_BACK_W, MINI_BACK_H});
        }
    }

    /* Player 1 (West) */
    bool active_w = (state->phase == CB_PHASE_BIDDING || state->phase == CB_PHASE_PLAYING) &&
                    state->current_player == 1 && ui->trick_pause_timer <= 0.0f;
    draw_player_badge(1, 20.0f, 152.0f, 185.0f, 48.0f, state, active_w);
    int count_w = cb_popcount64(state->hands[1]);
    for (int i = 0; i < count_w; ++i) {
        draw_card_back(&ui->assets, (Rectangle){66.0f, 212.0f + (float)i * 18.0f, MINI_BACK_W, MINI_BACK_H});
    }

    /* Player 3 (East) */
    bool active_e = (state->phase == CB_PHASE_BIDDING || state->phase == CB_PHASE_PLAYING) &&
                    state->current_player == 3 && ui->trick_pause_timer <= 0.0f;
    draw_player_badge(3, CB_WINDOW_WIDTH - 205.0f, 152.0f, 185.0f, 48.0f, state, active_e);
    int count_e = cb_popcount64(state->hands[3]);
    for (int i = 0; i < count_e; ++i) {
        draw_card_back(&ui->assets, (Rectangle){CB_WINDOW_WIDTH - 112.0f, 212.0f + (float)i * 18.0f, MINI_BACK_W, MINI_BACK_H});
    }

    /* Player 0 (You) badge */
    bool active_you = (state->phase == CB_PHASE_BIDDING || state->phase == CB_PHASE_PLAYING) &&
                      state->current_player == 0 && ui->trick_pause_timer <= 0.0f;
    draw_player_badge(0, 20.0f, 646.0f, 200.0f, 50.0f, state, active_you);
}

static void draw_center_trick(const CallbreakUI *ui, const CallbreakState *state) {
    /* Subtle empty trick slot outlines */
    for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
        Rectangle slot = get_trick_slot_rect(p);
        DrawRectangleRoundedLinesEx(slot, 0.08f, 8, 1.0f, (Color){255, 255, 255, 25});
    }

    if (ui->trick_pause_timer > 0.0f && state->has_last_trick) {
        for (int i = 0; i < CB_NUM_PLAYERS; ++i) {
            int p = state->last_trick_players[i];
            int c = state->last_trick_cards[i];
            Rectangle dst = get_trick_slot_rect(p);
            bool is_win = (p == state->last_trick_winner);
            draw_card_face(&ui->assets, c, dst, false, (Color){255, 215, 64, 240}, is_win);
        }

        char msg[64];
        snprintf(msg, sizeof(msg), "%s won the trick!", PLAYER_NAMES[state->last_trick_winner]);
        int tw = MeasureText(msg, 20);
        Rectangle pill = {((float)CB_WINDOW_WIDTH - (float)tw - 36.0f) * 0.5f, 492.0f, (float)tw + 36.0f, 36.0f};
        DrawRectangleRounded(pill, 0.45f, 8, (Color){12, 30, 18, 235});
        DrawRectangleRoundedLinesEx(pill, 0.45f, 8, 2.0f, (Color){255, 215, 64, 255});
        DrawText(msg, (int)(pill.x + 18.0f), (int)(pill.y + 8.0f), 20, (Color){255, 228, 118, 255});
        return;
    }

    for (int i = 0; i < state->trick_count; ++i) {
        int p = state->trick_players[i];
        int c = state->trick_cards[i];
        Rectangle dst = get_trick_slot_rect(p);
        draw_card_face(&ui->assets, c, dst, false, WHITE, false);
    }
}

static void draw_human_hand(const CallbreakUI *ui, const CallbreakState *state) {
    int cards[CB_HAND_SIZE];
    int count = cb_extract_hand_cards(state->hands[0], cards);

    bool is_human_play_turn = (state->phase == CB_PHASE_PLAYING &&
                               state->current_player == 0 &&
                               ui->trick_pause_timer <= 0.0f);
    uint64_t legal_mask = is_human_play_turn ? cb_get_legal_moves(state) : 0;

    for (int i = 0; i < count; ++i) {
        bool is_legal = is_human_play_turn ? ((legal_mask & cb_card_bit(cards[i])) != 0) : true;
        bool is_hovered = (i == ui->hovered_card_idx);
        Rectangle dst = get_human_card_rect(i, count, is_legal, is_hovered, is_human_play_turn);

        bool dimmed = is_human_play_turn && !is_legal;
        bool draw_glow = is_human_play_turn && is_legal;
        Color glow = is_hovered ? (Color){255, 224, 80, 255} : (Color){120, 240, 165, 190};

        draw_card_face(&ui->assets, cards[i], dst, dimmed, glow, draw_glow);
    }

    if (is_human_play_turn) {
        const char *hint = "Your turn: click a highlighted card to play";
        int tw = MeasureText(hint, 17);
        DrawText(hint, (CB_WINDOW_WIDTH - tw) / 2, 694, 17, (Color){215, 242, 220, 230});
    }
}

static void draw_bidding_overlay(const CallbreakUI *ui, const CallbreakState *state) {
    if (state->phase != CB_PHASE_BIDDING) {
        return;
    }

    if (state->current_player != 0) {
        char msg[64];
        snprintf(msg, sizeof(msg), "%s is choosing a bid...", PLAYER_NAMES[state->current_player]);
        int tw = MeasureText(msg, 20);
        Rectangle pill = {((float)CB_WINDOW_WIDTH - (float)tw - 36.0f) * 0.5f, 338.0f, (float)tw + 36.0f, 38.0f};
        DrawRectangleRounded(pill, 0.35f, 8, (Color){10, 28, 18, 225});
        DrawRectangleRoundedLinesEx(pill, 0.35f, 8, 1.5f, (Color){120, 180, 135, 220});
        DrawText(msg, (int)(pill.x + 18.0f), (int)(pill.y + 9.0f), 20, (Color){230, 245, 235, 255});
        return;
    }

    Rectangle panel = {355.0f, 382.0f, 570.0f, 118.0f};
    DrawRectangleRounded(panel, 0.14f, 10, (Color){10, 28, 18, 240});
    DrawRectangleRoundedLinesEx(panel, 0.14f, 10, 2.0f, (Color){246, 204, 72, 245});

    const char *title = "Place Your Bid (1 - 8 Tricks)";
    int tw = MeasureText(title, 22);
    DrawText(title, (CB_WINDOW_WIDTH - tw) / 2, 396, 22, (Color){255, 226, 120, 255});

    for (int b = CB_MIN_BID; b <= CB_MAX_BID; ++b) {
        Rectangle btn = get_bid_button_rect(b);
        bool hov = (ui->hovered_bid == b);
        Color bg = hov ? (Color){44, 145, 82, 255} : (Color){24, 86, 50, 255};
        Color border = hov ? (Color){255, 226, 110, 255} : (Color){125, 195, 145, 220};

        DrawRectangleRounded(btn, 0.22f, 8, bg);
        DrawRectangleRoundedLinesEx(btn, 0.22f, 8, hov ? 2.5f : 1.5f, border);

        char num[4];
        snprintf(num, sizeof(num), "%d", b);
        int nw = MeasureText(num, 24);
        DrawText(num, (int)(btn.x + (btn.width - (float)nw) * 0.5f), (int)(btn.y + 12.0f), 24, WHITE);
    }
}

static void draw_scoreboard_modal(const CallbreakUI *ui, const CallbreakState *state) {
    if (ui->trick_pause_timer > 0.0f) {
        return;
    }
    if (state->phase != CB_PHASE_ROUND_OVER && state->phase != CB_PHASE_MATCH_OVER) {
        return;
    }

    DrawRectangle(0, 0, CB_WINDOW_WIDTH, CB_WINDOW_HEIGHT, (Color){0, 0, 0, 155});

    bool is_match_over = (state->phase == CB_PHASE_MATCH_OVER);
    float modal_w = 660.0f;
    float modal_h = is_match_over ? 430.0f : 390.0f;
    float mx = ((float)CB_WINDOW_WIDTH - modal_w) * 0.5f;
    float my = ((float)CB_WINDOW_HEIGHT - modal_h) * 0.5f;

    Rectangle modal = {mx, my, modal_w, modal_h};
    DrawRectangleRounded(modal, 0.06f, 12, (Color){13, 36, 22, 248});
    DrawRectangleRoundedLinesEx(modal, 0.06f, 12, 2.5f, (Color){246, 204, 72, 245});

    char heading[64];
    if (is_match_over) {
        int winner = cb_get_match_winner(state);
        snprintf(heading, sizeof(heading), "Match Complete - %s %s!",
                 PLAYER_NAMES[winner], (winner == 0) ? "Win" : "Wins");
    } else {
        snprintf(heading, sizeof(heading), "Round %d of %d Complete",
                 state->current_round + 1, state->total_rounds);
    }
    int hw = MeasureText(heading, 28);
    DrawText(heading, (CB_WINDOW_WIDTH - hw) / 2, (int)(my + 22.0f), 28, (Color){255, 226, 118, 255});

    /* Table headers */
    float col_x[5] = {mx + 34.0f, mx + 170.0f, mx + 295.0f, mx + 420.0f, mx + 545.0f};
    float y = my + 74.0f;
    DrawText("Round", (int)col_x[0], (int)y, 18, (Color){185, 220, 195, 255});
    for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
        DrawText(PLAYER_NAMES[p], (int)col_x[p + 1], (int)y, 18, (Color){240, 248, 242, 255});
    }
    y += 28.0f;
    DrawLine((int)(mx + 26.0f), (int)y, (int)(mx + modal_w - 26.0f), (int)y, (Color){90, 145, 108, 180});
    y += 10.0f;

    for (int r = 0; r <= state->current_round; ++r) {
        char rlabel[24];
        snprintf(rlabel, sizeof(rlabel), "Round %d", r + 1);
        DrawText(rlabel, (int)col_x[0], (int)y, 17, (Color){200, 228, 208, 255});

        for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
            float sc = state->round_scores[r][p];
            char sbuf[24];
            if (r == state->current_round) {
                snprintf(sbuf, sizeof(sbuf), "%+.1f (%d/%d)", sc, state->tricks_won[p], state->bids[p]);
            } else {
                snprintf(sbuf, sizeof(sbuf), "%+.1f", sc);
            }
            Color col = (sc >= 0.0f) ? (Color){145, 240, 170, 255} : (Color){245, 130, 130, 255};
            DrawText(sbuf, (int)col_x[p + 1], (int)y, 16, col);
        }
        y += 30.0f;
    }

    y = my + modal_h - 118.0f;
    DrawLine((int)(mx + 26.0f), (int)y, (int)(mx + modal_w - 26.0f), (int)y, (Color){246, 204, 72, 180});
    y += 12.0f;
    DrawText("Total", (int)col_x[0], (int)y, 20, (Color){255, 226, 118, 255});
    int best_p = cb_get_match_winner(state);
    for (int p = 0; p < CB_NUM_PLAYERS; ++p) {
        char tbuf[24];
        snprintf(tbuf, sizeof(tbuf), "%.1f", state->total_scores[p]);
        Color col = (is_match_over && p == best_p) ? (Color){255, 226, 118, 255} : WHITE;
        DrawText(tbuf, (int)col_x[p + 1], (int)y, 20, col);
    }

    Rectangle btn = get_modal_action_rect(state);
    Color btn_bg = ui->hover_action_btn ? (Color){46, 152, 86, 255} : (Color){28, 102, 58, 255};
    Color btn_border = ui->hover_action_btn ? (Color){255, 228, 120, 255} : (Color){140, 215, 165, 230};
    DrawRectangleRounded(btn, 0.25f, 8, btn_bg);
    DrawRectangleRoundedLinesEx(btn, 0.25f, 8, 2.0f, btn_border);

    const char *btn_label = is_match_over ? "Play Again" : "Next Round";
    int bw = MeasureText(btn_label, 22);
    DrawText(btn_label, (int)(btn.x + (btn.width - (float)bw) * 0.5f), (int)(btn.y + 12.0f), 22, WHITE);
}

void cb_ui_draw(const CallbreakUI *ui, const CallbreakState *state) {
    draw_table_background();
    draw_hud(state);
    draw_bot_hands(ui, state);
    draw_center_trick(ui, state);
    draw_human_hand(ui, state);
    draw_bidding_overlay(ui, state);
    draw_scoreboard_modal(ui, state);
}
