#ifndef CALLBREAK_ASSETS_H
#define CALLBREAK_ASSETS_H

#include "../core/callbreak.h"
#include "raylib.h"

#include <stdbool.h>

typedef struct {
    Texture2D card_textures[CB_NUM_CARDS];
    bool has_card_texture[CB_NUM_CARDS];
    Texture2D back_texture;
    bool has_back_texture;
    int loaded_count;
} CallbreakAssets;

/* Load card textures from assets/cards/ (safe if files are missing; falls back to procedural rendering). */
void cb_assets_load(CallbreakAssets *assets);

/* Unload any loaded raylib textures. */
void cb_assets_unload(CallbreakAssets *assets);

#endif /* CALLBREAK_ASSETS_H */
