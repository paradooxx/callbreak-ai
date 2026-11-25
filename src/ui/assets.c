#include "assets.h"

#include <stdio.h>
#include <string.h>

static bool try_load_texture(const char *path, Texture2D *out_tex) {
    if (!FileExists(path)) {
        return false;
    }
    Texture2D tex = LoadTexture(path);
    if (tex.id == 0) {
        return false;
    }
    SetTextureFilter(tex, TEXTURE_FILTER_BILINEAR);
    *out_tex = tex;
    return true;
}

static void resolve_cards_dir(char *out_dir, size_t out_size) {
    const char *candidates[] = {
        "assets/cards",
        "../assets/cards",
        "../../assets/cards"
    };
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        char probe[512];
        snprintf(probe, sizeof(probe), "%s/spades_A.png", candidates[i]);
        if (FileExists(probe)) {
            snprintf(out_dir, out_size, "%s", candidates[i]);
            return;
        }
    }

    const char *app_dir = GetApplicationDirectory();
    if (app_dir != NULL) {
        const char *rel[] = {"assets/cards", "../assets/cards", "../../assets/cards"};
        for (size_t i = 0; i < sizeof(rel) / sizeof(rel[0]); ++i) {
            char probe[512];
            snprintf(probe, sizeof(probe), "%s%s/spades_A.png", app_dir, rel[i]);
            if (FileExists(probe)) {
                snprintf(out_dir, out_size, "%s%s", app_dir, rel[i]);
                return;
            }
        }
    }

    snprintf(out_dir, out_size, "assets/cards");
}

void cb_assets_load(CallbreakAssets *assets) {
    static const char *suit_names[CB_NUM_SUITS] = {"clubs", "diamonds", "hearts", "spades"};
    static const char *rank_names[CB_NUM_RANKS] = {
        "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"
    };

    memset(assets, 0, sizeof(*assets));

    char cards_dir[512];
    resolve_cards_dir(cards_dir, sizeof(cards_dir));

    char path[600];
    for (int s = 0; s < CB_NUM_SUITS; ++s) {
        for (int r = 0; r < CB_NUM_RANKS; ++r) {
            int card = cb_make_card((CallbreakSuit)s, (CallbreakRank)r);
            snprintf(path, sizeof(path), "%s/%s_%s.png", cards_dir, suit_names[s], rank_names[r]);
            if (try_load_texture(path, &assets->card_textures[card])) {
                assets->has_card_texture[card] = true;
                assets->loaded_count++;
            }
        }
    }

    snprintf(path, sizeof(path), "%s/card_back.png", cards_dir);
    if (try_load_texture(path, &assets->back_texture)) {
        assets->has_back_texture = true;
    }

    TraceLog(LOG_INFO, "CALLBREAK: Loaded %d/52 card textures (back=%s) from '%s'",
             assets->loaded_count, assets->has_back_texture ? "yes" : "fallback", cards_dir);
}

void cb_assets_unload(CallbreakAssets *assets) {
    for (int i = 0; i < CB_NUM_CARDS; ++i) {
        if (assets->has_card_texture[i]) {
            UnloadTexture(assets->card_textures[i]);
            assets->has_card_texture[i] = false;
        }
    }
    if (assets->has_back_texture) {
        UnloadTexture(assets->back_texture);
        assets->has_back_texture = false;
    }
    assets->loaded_count = 0;
}
