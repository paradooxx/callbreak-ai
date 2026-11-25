#ifndef CALLBREAK_RENDERER_H
#define CALLBREAK_RENDERER_H

#include "../agents/agent.h"
#include "../core/callbreak.h"
#include "assets.h"

#include <stdbool.h>

#define CB_WINDOW_WIDTH  1280
#define CB_WINDOW_HEIGHT 720

typedef struct {
    CallbreakAssets assets;
    float bot_action_timer;
    float trick_pause_timer;
    int last_seen_tricks_played;
    int hovered_card_idx;
    int hovered_bid;
    bool hover_action_btn;
} CallbreakUI;

/* Initialize UI resources and load card assets. */
void cb_ui_init(CallbreakUI *ui);

/* Unload UI resources. */
void cb_ui_shutdown(CallbreakUI *ui);

/* Update timers, human interactions, and AI bot turns. */
void cb_ui_update(CallbreakUI *ui, CallbreakState *state, CallbreakAgent bots[CB_NUM_PLAYERS], float dt);

/* Render the Callbreak table, cards, HUD, bidding bar, and scoreboards. */
void cb_ui_draw(const CallbreakUI *ui, const CallbreakState *state);

#endif /* CALLBREAK_RENDERER_H */
