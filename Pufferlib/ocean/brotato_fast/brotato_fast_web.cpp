/* Brotato Fast — Retail-Graphics Interactive WebAssembly & Raylib Demo
 *
 * Runs the exact C/C++ brotato_fast simulation (Demon, Danger 5, Endless)
 * and the 612.5K-parameter D=32 Count-Aware DeepSets + L=2 MinGRU + Pointer
 * Decoder + Decoupled Critic policy at 60 FPS in the browser (Emscripten +
 * raylib 5.5) or natively on desktop.
 *
 * Designed for ilya.as/brotato & github.com/IlyaasK/brotato-rl:
 *   - Uses extracted retail sprites/tiles/font when staged in resources/brotato_web,
 *     and falls back cleanly to stylized vector shapes when game art is absent.
 *   - Smooth 60/120 Hz interpolated rendering over exact 30 Hz (K=2) RL steps.
 *   - Authentic 4-card tier-colored Shop / Level-Up / Crate UI with human-readable
 *     AI decision pacing (~0.48s highlight + live action toast feed).
 *   - Toggleable "AI Brain" overlay: 6-head action probabilities, Critic V(s),
 *     8x3 polar threat/loot radar, movement intent vector, and Demon economy HUD.
 *   - Instant Wave Scenario Jumps (W1 Fresh, W11 Elite, W20 Dual Bosses, W32 Endless)
 *     and seamless Mouse + WASD human takeover (with live AI Coach suggestions!).
 */

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "raylib.h"

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#endif

#include "brotato_fast_core.h"
#undef BTF_OBS_TAB_QUAL
#define BTF_OBS_TAB_QUAL static const
#include "brotato_fast_net_cpu.h"

static constexpr int WIN_W = 1280;
static constexpr int WIN_H = 720;
static constexpr int NET_H = 256;
static constexpr int NET_L = 2;

static constexpr const char* STAT_LABELS[BT_NSTATS] = {
    "Max HP",       "HP Regen",    "Armor",       "% Speed",     "% Dodge",
    "% Damage",     "Melee Dmg",   "Ranged Dmg",  "Elemental",   "% Crit",
    "Luck",         "Crit Dmg",    "Harvesting",  "Curse",       "Accuracy",
    "% Atk Speed",  "Engineering", "% Lifesteal", "Range"
};

static constexpr const char* VERB_LABELS[18] = {
    "Hold",         "Move N",      "Move NE",     "Move E",      "Move SE",
    "Move S",       "Move SW",     "Move W",      "Move NW",     "Buy Offer",
    "Lock Offer",   "Ban Offer",   "Combine/Rec", "Reroll",      "Start Wave",
    "Pick Upgrade", "Take Crate",  "Recycle Crate"
};

struct FloatText {
    float x, y;
    float vy;
    float age, life;
    Color col;
    char text[40];
    bool active;
};

struct ShockRing {
    float x, y;
    float max_r;
    float age, life;
    Color col;
    bool active;
};

struct FeedEntry {
    char text[72];
    Color col;
};

struct WebAssets {
    bool has_art = false;
    bool has_font = false;
    Font font = {0};

    Texture2D tiles = {0};
    Texture2D shop_bg = {0};
    Texture2D birth = {0};
    Texture2D tree = {0};
    Texture2D garden = {0};
    Texture2D mat = {0};
    Texture2D mat_ui = {0};
    Texture2D mat_bag = {0};
    Texture2D fruit = {0};
    Texture2D box = {0};
    Texture2D leg_box = {0};
    Texture2D lock_ic = {0};
    Texture2D curse_bdr = {0};
    Texture2D ban_ic = {0};
    Texture2D curse_ic = {0};
    Texture2D bul_player = {0};
    Texture2D bul_enemy = {0};
    Texture2D slash_warn = {0};
    Texture2D slash_hit = {0};
    Texture2D pillar_warn = {0};
    Texture2D pillar_hit = {0};

    Texture2D potato = {0};
    Texture2D legs = {0};
    Texture2D d_tail = {0};
    Texture2D d_back = {0};
    Texture2D d_front = {0};
    Texture2D d_eyes = {0};
    Texture2D d_mouth = {0};

    Texture2D enemies[BT_NKINDS] = {};
    Texture2D wpn_spr[BT_NWEAPONS] = {};
    Texture2D wpn_ico[BT_NWEAPONS] = {};
    Texture2D item_ico[BT_NITEMS] = {};
    signed char wpn_spr_st[BT_NWEAPONS] = {};
    signed char wpn_ico_st[BT_NWEAPONS] = {};
    signed char item_ico_st[BT_NITEMS] = {};
};

struct PolicyPred {
    float verb_probs[18] = {};
    float slot_probs[6] = {};
    int best_verb = 0;
    int best_slot = 0;
    int chosen_verb = 0;
    int chosen_slot = 0;
    int flat_action = 0;
    float chosen_conf = 1.0f;
    float value = 0.0f;
    int top_verbs[3] = {0, 1, 2};
};

struct PrevKinematics {
    int wave = -1;
    int phase = -1;
    float px = 0.0f, py = 0.0f;
    float ex[BTF_POOL_ENEMIES] = {};
    float ey[BTF_POOL_ENEMIES] = {};
    float ehp[BTF_POOL_ENEMIES] = {};
    unsigned char ealive[BTF_POOL_ENEMIES] = {};
    float wpx[BTF_POOL_WPROJ] = {};
    float wpy[BTF_POOL_WPROJ] = {};
    unsigned char wpalive[BTF_POOL_WPROJ] = {};
    float prx[BTF_POOL_PROJ] = {};
    float pry[BTF_POOL_PROJ] = {};
    unsigned char pralive[BTF_POOL_PROJ] = {};
    float wpn_cd[BT_SLOTS] = {};
};

struct WebApp {
    BtFastState s;
    PrevKinematics prev;
    WebAssets art;

    bool policy_loaded = false;
    std::vector<float> weight_buf;
    btf_v46::WeightsView weights;
    float rnn_state[NET_L * NET_H] = {};
    float rnn_scratch[4 * NET_H] = {};
    float last_obs[BT_OBS_SIZE] = {};
    unsigned char last_m40[BTF_ACT_TOTAL] = {};
    PolicyPred pred;
    bool pred_dirty = true;
    uint32_t sample_rng = 0x9E3779B9u;

    /* Interactive UX state */
    int speed_mode = 2;       /* 0=Pause, 1=0.5x, 2=1x, 3=2x, 4=4x (fast shop) */
    bool autopilot = true;    /* true=AI plays (WASD/click temporarily overrides), false=Manual */
    bool show_brain = true;   /* AI Brain panel + polar vision overlay */
    bool cam_follow = true;   /* true=Retail smooth follow cam, false=Full-arena view */
    bool argmax_mode = false; /* false=stochastic sample, true=greedy argmax */
    int current_scenario = 1; /* 1, 11, 20, 32 */

    float sim_accum = 0.0f;
    float shop_timer = 0.0f;
    float human_move_hold = 0.0f;
    int human_move_act = 0;
    int player_facing = 1;
    float anim_clock = 0.0f;
    float cam_x = BT_ARENA_W * 0.5f;
    float cam_y = BT_ARENA_H * 0.5f;
    float cam_zoom = 0.66f;

    float e_hit_flash[BTF_POOL_ENEMIES] = {};
    float wpn_recoil[BT_SLOTS] = {};
    float wpn_aim_ang[BT_SLOTS] = {};
    int scepter_hp_gained = 0;

    /* Death summary banner */
    float death_banner_t = 0.0f;
    int last_death_wave = 0;
    int last_death_kills = 0;
    float last_death_mhp = 0.0f;
    int last_death_lvl = 0;

    static constexpr int MAX_POPUPS = 64;
    static constexpr int MAX_RINGS = 24;
    FloatText popups[MAX_POPUPS] = {};
    ShockRing rings[MAX_RINGS] = {};
    int popup_cursor = 0;
    int ring_cursor = 0;

    std::vector<FeedEntry> feed;
    uint32_t episode_counter = 1;
};

static WebApp* g_app = nullptr;

/* ---------------------------------------------------------------------------
 * String & Formatting Helpers
 * ------------------------------------------------------------------------- */
static uint32_t xorshift32(uint32_t& st) {
    uint32_t x = st ? st : 0x6D2B79F5u;
    x ^= (x << 13);
    x ^= (x >> 17);
    x ^= (x << 5);
    st = x;
    return x;
}

static void prettify_token(const char* raw, char* out, size_t cap, int tier_add_roman = -1) {
    if (!raw || cap == 0) return;
    const char* p = raw;
    if (strncmp(p, "weapon_", 7) == 0) p += 7;
    else if (strncmp(p, "item_", 5) == 0) p += 5;
    else if (strncmp(p, "elite_", 6) == 0) p += 6;
    else if (strncmp(p, "boss_", 5) == 0) p += 5;

    size_t j = 0;
    bool cap_next = true;
    for (size_t i = 0; p[i] != '\0' && j + 1 < cap; i++) {
        char c = p[i];
        if (c == '_') {
            /* Strip trailing _1.._4 weapon tier suffix if we add Roman numerals */
            if (tier_add_roman >= 0 && p[i + 1] >= '1' && p[i + 1] <= '4' && p[i + 2] == '\0') break;
            out[j++] = ' ';
            cap_next = true;
        } else {
            if (cap_next && c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
            out[j++] = c;
            cap_next = false;
        }
    }
    out[j] = '\0';
    if (tier_add_roman >= 0 && tier_add_roman < 4) {
        static const char* const ROM[4] = {" I", " II", " III", " IV"};
        strncat(out, ROM[tier_add_roman], cap - strlen(out) - 1);
    }
}

static Color tier_bg_color(int tier, unsigned char alpha = 238) {
    switch (tier) {
    case 1:  return (Color){34, 58, 94, alpha};   /* Tier II: Brotato blue */
    case 2:  return (Color){68, 38, 96, alpha};   /* Tier III: Brotato purple */
    case 3:  return (Color){98, 30, 38, alpha};   /* Tier IV: Brotato legendary red */
    default: return (Color){40, 43, 50, alpha};   /* Tier I: charcoal slate */
    }
}

static Color tier_border_color(int tier) {
    switch (tier) {
    case 1:  return (Color){92, 162, 248, 255};
    case 2:  return (Color){186, 112, 250, 255};
    case 3:  return (Color){248, 92, 98, 255};
    default: return (Color){126, 134, 148, 255};
    }
}

static const char* item_passive_hint(unsigned short id) {
    switch (id) {
    case BT_ITEM_IDX_PADDING:           return "+1 Max HP per 80 Materials held";
    case BT_ITEM_IDX_TARDIGRADE:        return "Nullifies 1 hit taken every wave";
    case BT_ITEM_IDX_HUNTING_TROPHY:    return "33% chance for +1 Material on crit kill";
    case BT_ITEM_IDX_SPICY_SAUCE:       return "50% fruit pickup explodes for 100% Max HP";
    case BT_ITEM_IDX_GARDEN:            return "Spawns a Garden growing healing fruit every 15s";
    case BT_ITEM_IDX_IMPROVED_TOOLS:    return "Structures recharge faster with Attack Speed";
    case BT_ITEM_IDX_BAG:               return "+15 Materials whenever you pick up a crate";
    case BT_ITEM_IDX_CROWN:             return "+8% Harvesting growth at end of wave";
    case BT_ITEM_IDX_PIGGY_BANK:        return "+20% banked Materials at wave start (W1-20)";
    case BT_ITEM_IDX_DANGEROUS_BUNNY:   return "+1 Free Shop Reroll every wave";
    case BT_ITEM_IDX_RECYCLING_MACHINE: return "+35% Materials gained from recycling";
    case BT_ITEM_IDX_ANVIL:             return "Upgrades 1 random weapon tier each wave (+2 Armor if all T4)";
    case BT_ITEM_IDX_GIANT_BELT:        return "Crits deal +10% enemy current HP (+1% vs Bosses)";
    case BT_ITEM_IDX_BANDANA:           return "Projectiles pierce +1 additional target";
    case BT_ITEM_IDX_SHARP_BULLET:      return "Projectiles pierce +1 target (-20% pierce dmg)";
    case BT_ITEM_IDX_PUMPKIN:           return "Removes projectile pierce damage falloff";
    case BT_ITEM_IDX_RICOCHET:          return "Projectiles bounce +1 time to nearby enemies";
    case BT_ITEM_IDX_BABY_WITH_A_BEARD: return "Enemy deaths fire a ranged bolt at nearby foes";
    case BT_ITEM_IDX_FISH_HOOK:         return "20% chance locked shop offers become Cursed!";
    case BT_ITEM_IDX_MIRROR:            return "Duplicates the next shop item you purchase";
    case BT_ITEM_IDX_PEARL:             return "+1% Damage per permanent Luck (Endless scaler)";
    case BT_ITEM_IDX_STARFISH:          return "+20% Materials dropped by enemies";
    case BT_ITEM_IDX_BLACK_FLAG:        return "+10% Materials from enemies (+10% enemy speed)";
    case BT_ITEM_IDX_ALIEN_EYES:        return "Fires 6 Max-HP-scaled bolts around you every 3s";
    case BT_ITEM_IDX_SILVER_BULLET:     return "+25% damage dealt to Bosses and Elites";
    case BT_ITEM_IDX_VIGILANTE_RING:    return "+3% Damage at the end of every wave";
    case BT_ITEM_IDX_GRINDS_MAGICAL_LEAF: return "+1 Max HP, +1 Regen, +3 Harvesting every wave";
    case BT_ITEM_IDX_TORTURE:           return "Heals 5 HP/s fixed; blocks all other healing";
    case BT_ITEM_IDX_SAD_TOMATO:        return "+8 Regen, but start each wave at 50% HP";
    case BT_ITEM_IDX_LURE:              return "+2 Loot Aliens spawn next wave";
    case BT_ITEM_IDX_COMMUNITY_SUPPORT: return "+1% Attack Speed per living enemy";
    case BT_ITEM_IDX_RETROMATIONS_HOODIE: return "+2% Attack Speed per 1% Dodge";
    case BT_ITEM_IDX_ADRENALINE:        return "Dodging has 50% chance to heal 5 HP";
    case BT_ITEM_IDX_TENTACLE:          return "20% chance to heal 1 HP on crit kill";
    case BT_ITEM_IDX_CUTE_MONKEY:       return "8% chance to heal 1 HP on material pickup";
    case BT_ITEM_IDX_METAL_DETECTOR:    return "5% chance to double material value on pickup";
    case BT_ITEM_IDX_CYBERBALL:         return "25% on pickup to deal 25% Luck dmg to an enemy";
    case BT_ITEM_IDX_BABY_ELEPHANT:     return "25% on pickup to deal 25% Max HP dmg to an enemy";
    case BT_ITEM_IDX_WEIRD_GHOST:       return "TRAP: Start next wave at 1 HP!";
    case BT_ITEM_IDX_BLOODY_HAND:       return "Takes 1 lethal damage/sec; +2% Dmg per Lifesteal";
    case BT_ITEM_IDX_HANDCUFFS:         return "TRAP: Permanently caps your Max HP!";
    default: return nullptr;
    }
}

/* ---------------------------------------------------------------------------
 * Typography & Asset Loader
 * ------------------------------------------------------------------------- */
static Texture2D load_tex_opt(const char* rel) {
    static const char* const ROOTS[3] = {
        "resources/brotato_web",
        "build/brotato_web_assets",
        "Pufferlib/build/brotato_web_assets"
    };
    char path[512];
    for (const char* r : ROOTS) {
        snprintf(path, sizeof(path), "%s/%s", r, rel);
        if (FileExists(path)) {
            Texture2D t = LoadTexture(path);
            if (t.id > 0) {
                SetTextureFilter(t, TEXTURE_FILTER_BILINEAR);
                SetTextureWrap(t, TEXTURE_WRAP_CLAMP);
            }
            return t;
        }
    }
    return (Texture2D){0};
}

static void init_assets(WebAssets& a) {
    static const char* const FONT_PATHS[3] = {
        "resources/brotato_web/ui/Anybody-Medium.ttf",
        "build/brotato_web_assets/ui/Anybody-Medium.ttf",
        "Pufferlib/build/brotato_web_assets/ui/Anybody-Medium.ttf"
    };
    std::vector<int> cps;
    cps.reserve(220);
    for (int c = 32; c <= 126; c++) cps.push_back(c);
    for (int c = 160; c <= 255; c++) cps.push_back(c);
    cps.push_back(0x2013); /* – */
    cps.push_back(0x2014); /* — */
    cps.push_back(0x2022); /* • */

    for (const char* fp : FONT_PATHS) {
        if (FileExists(fp)) {
            a.font = LoadFontEx(fp, 48, cps.data(), (int)cps.size());
            if (a.font.texture.id > 0) {
                SetTextureFilter(a.font.texture, TEXTURE_FILTER_BILINEAR);
                a.has_font = true;
                break;
            }
        }
    }

    a.tiles       = load_tex_opt("ui/tiles_1.png");
    a.shop_bg     = load_tex_opt("ui/shop_background.png");
    a.birth       = load_tex_opt("ui/entity_birth.png");
    a.tree        = load_tex_opt("ui/tree.png");
    a.garden      = load_tex_opt("ui/garden.png");
    a.mat         = load_tex_opt("ui/material.png");
    a.mat_ui      = load_tex_opt("ui/material_ui.png");
    a.mat_bag     = load_tex_opt("ui/material_bag.png");
    a.fruit       = load_tex_opt("ui/fruit.png");
    a.box         = load_tex_opt("ui/item_box.png");
    a.leg_box     = load_tex_opt("ui/legendary_item_box.png");
    a.lock_ic     = load_tex_opt("ui/locked_icon.png");
    a.curse_bdr   = load_tex_opt("ui/curse_border.png");
    a.ban_ic      = load_tex_opt("ui/ban_icon.png");
    a.curse_ic    = load_tex_opt("ui/curse_icon.png");
    a.bul_player  = load_tex_opt("ui/bullet_scepter.png");
    a.bul_enemy   = load_tex_opt("ui/bullet_enemy.png");
    a.slash_warn  = load_tex_opt("ui/slash_warn.png");
    a.slash_hit   = load_tex_opt("ui/slash_hit.png");
    a.pillar_warn = load_tex_opt("ui/pillar_warn.png");
    a.pillar_hit  = load_tex_opt("ui/pillar_hit.png");

    a.potato  = load_tex_opt("player/potato.png");
    a.legs    = load_tex_opt("player/legs.png");
    a.d_tail  = load_tex_opt("player/demon_tail.png");
    a.d_back  = load_tex_opt("player/demon_ear_back.png");
    a.d_front = load_tex_opt("player/demon_ear_front.png");
    a.d_eyes  = load_tex_opt("player/demon_eyes.png");
    a.d_mouth = load_tex_opt("player/demon_mouth.png");

    for (int k = 0; k < BT_NKINDS; k++) {
        char rel[128];
        snprintf(rel, sizeof(rel), "enemies/%s.png", BT_KIND_NAME[k]);
        a.enemies[k] = load_tex_opt(rel);
    }
    a.has_art = (a.potato.id > 0);
}

static Texture2D* get_item_icon(WebAssets& a, unsigned short id) {
    if (id >= BT_NITEMS) return nullptr;
    if (a.item_ico_st[id] == 0) {
        char rel[160];
        snprintf(rel, sizeof(rel), "icons/%s_icon.png", BT_ITEMS[id].name);
        a.item_ico[id] = load_tex_opt(rel);
        a.item_ico_st[id] = a.item_ico[id].id > 0 ? 1 : -1;
    }
    return a.item_ico_st[id] == 1 ? &a.item_ico[id] : nullptr;
}

static Texture2D* get_wpn_icon(WebAssets& a, unsigned short id) {
    if (id >= BT_NWEAPONS) return nullptr;
    if (a.wpn_ico_st[id] == 0) {
        const char* ic = BT_WEAPONS[id].icon;
        const char* sl = strrchr(ic, '/');
        const char* base = sl ? sl + 1 : ic;
        char rel[160];
        snprintf(rel, sizeof(rel), "icons/%s", base);
        a.wpn_ico[id] = load_tex_opt(rel);
        a.wpn_ico_st[id] = a.wpn_ico[id].id > 0 ? 1 : -1;
    }
    return a.wpn_ico_st[id] == 1 ? &a.wpn_ico[id] : nullptr;
}

static Texture2D* get_wpn_sprite(WebAssets& a, unsigned short id) {
    if (id >= BT_NWEAPONS) return nullptr;
    if (a.wpn_spr_st[id] == 0) {
        char rel[160];
        snprintf(rel, sizeof(rel), "weapons/%s.png", BT_WEAPONS[id].id);
        a.wpn_spr[id] = load_tex_opt(rel);
        a.wpn_spr_st[id] = a.wpn_spr[id].id > 0 ? 1 : -1;
    }
    if (a.wpn_spr_st[id] == 1) return &a.wpn_spr[id];
    return get_wpn_icon(a, id);
}

static void draw_txt(const WebAssets& a, const char* txt, float x, float y, float sz, Color col, bool shadow = true) {
    if (!txt || !txt[0]) return;
    if (a.has_font) {
        if (shadow) {
            DrawTextEx(a.font, txt, (Vector2){x + 1.5f, y + 1.5f}, sz, 0.5f, (Color){0, 0, 0, (unsigned char)((int)col.a * 200 / 255)});
        }
        DrawTextEx(a.font, txt, (Vector2){x, y}, sz, 0.5f, col);
    } else {
        int isz = (int)sz;
        if (shadow) DrawText(txt, (int)x + 1, (int)y + 1, isz, BLACK);
        DrawText(txt, (int)x, (int)y, isz, col);
    }
}

static float measure_txt(const WebAssets& a, const char* txt, float sz) {
    if (!txt || !txt[0]) return 0.0f;
    if (a.has_font) return MeasureTextEx(a.font, txt, sz, 0.5f).x;
    return (float)MeasureText(txt, (int)sz);
}

static void draw_spr(Texture2D t, float x, float y, float scale, float deg, bool flip_x, Color tint) {
    if (t.id == 0) return;
    float w = (float)t.width, h = (float)t.height;
    Rectangle src = {0.0f, 0.0f, flip_x ? -w : w, h};
    Rectangle dst = {x, y, w * scale, h * scale};
    DrawTexturePro(t, src, dst, (Vector2){w * scale * 0.5f, h * scale * 0.5f}, deg, tint);
}

static void draw_icon_fit(Texture2D* t, Rectangle box, Color tint) {
    if (!t || t->id == 0) return;
    float tw = (float)t->width, th = (float)t->height;
    float sc = std::min(box.width / std::max(1.0f, tw), box.height / std::max(1.0f, th));
    float dw = tw * sc, dh = th * sc;
    Rectangle dst = {box.x + (box.width - dw) * 0.5f, box.y + (box.height - dh) * 0.5f, dw, dh};
    DrawTexturePro(*t, (Rectangle){0, 0, tw, th}, dst, (Vector2){0, 0}, 0.0f, tint);
}

/* ---------------------------------------------------------------------------
 * Popups, Rings & Decision Feed
 * ------------------------------------------------------------------------- */
static void push_popup(WebApp& app, float wx, float wy, const char* msg, Color col, float life = 0.85f) {
    FloatText& ft = app.popups[app.popup_cursor];
    app.popup_cursor = (app.popup_cursor + 1) % WebApp::MAX_POPUPS;
    ft.x = wx;
    ft.y = wy;
    ft.vy = -52.0f;
    ft.age = 0.0f;
    ft.life = life;
    ft.col = col;
    snprintf(ft.text, sizeof(ft.text), "%s", msg);
    ft.active = true;
}

static void push_ring(WebApp& app, float wx, float wy, float max_r, Color col, float life = 0.35f) {
    ShockRing& sr = app.rings[app.ring_cursor];
    app.ring_cursor = (app.ring_cursor + 1) % WebApp::MAX_RINGS;
    sr.x = wx;
    sr.y = wy;
    sr.max_r = max_r;
    sr.age = 0.0f;
    sr.life = life;
    sr.col = col;
    sr.active = true;
}

static void push_feed(WebApp& app, const char* msg, Color col) {
    FeedEntry fe;
    snprintf(fe.text, sizeof(fe.text), "%s", msg);
    fe.col = col;
    app.feed.insert(app.feed.begin(), fe);
    if (app.feed.size() > 6) app.feed.resize(6);
}

/* ---------------------------------------------------------------------------
 * Policy Loading & Inference (btf_v46 612,488-param checkpoint)
 * ------------------------------------------------------------------------- */
static void load_policy_weights(WebApp& app) {
    static const char* const PATHS[4] = {
        "resources/brotato_web/policy_v46.bin",
        "build/brotato_web_assets/policy_v46.bin",
        "Pufferlib/build/brotato_web_assets/policy_v46.bin",
        "checkpoints/brotato_fast/demon_endless_v46/0000099998498816.bin"
    };
    size_t n_floats = btf_v46::total_params(NET_H, NET_L);
    for (const char* p : PATHS) {
        FILE* f = fopen(p, "rb");
        if (!f) continue;
        app.weight_buf.resize(n_floats);
        size_t nr = fread(app.weight_buf.data(), sizeof(float), n_floats, f);
        fclose(f);
        if (nr == n_floats && btf_v46::bind_packed(app.weight_buf.data(), n_floats, NET_H, NET_L, app.weights)) {
            app.policy_loaded = true;
            return;
        }
    }
}

static int softmax_head(const float* logits, const unsigned char* mask, int sz,
                        float* probs_out, bool argmax, uint32_t& rng, int* out_best) {
    int best_i = 0, last_ok = -1;
    float best_v = -1e30f;
    for (int i = 0; i < sz; i++) {
        if (mask[i]) {
            last_ok = i;
            if (logits[i] > best_v) { best_v = logits[i]; best_i = i; }
        }
    }
    if (out_best) *out_best = best_i;
    double tot = 0.0;
    for (int i = 0; i < sz; i++) {
        float p = mask[i] ? (float)std::exp((double)logits[i] - (double)best_v) : 0.0f;
        probs_out[i] = p;
        tot += p;
    }
    if (tot > 0.0) {
        float inv = (float)(1.0 / tot);
        for (int i = 0; i < sz; i++) probs_out[i] *= inv;
    } else if (last_ok >= 0) {
        probs_out[last_ok] = 1.0f;
    }
    if (argmax || tot <= 0.0) return last_ok >= 0 ? best_i : 0;
    float u = (float)((double)xorshift32(rng) / 4294967296.0);
    float acc = 0.0f;
    for (int i = 0; i < sz; i++) {
        acc += probs_out[i];
        if (u < acc && mask[i]) return i;
    }
    return last_ok >= 0 ? last_ok : best_i;
}

static void evaluate_policy(WebApp& app) {
    bt_core_observe(&app.s, app.last_obs);
    bt_action_mask_factored(&app.s, app.last_m40);
    PolicyPred& pr = app.pred;
    std::memset(&pr, 0, sizeof(pr));

    if (!app.policy_loaded) {
        pr.flat_action = (app.s.phase == 0) ? 0 : BT_ACT_SKIP;
        app.pred_dirty = false;
        return;
    }

    float out41[41];
    btf_v46::forward_step(app.weights, app.last_obs, app.rnn_state, app.rnn_scratch, out41);
    pr.value = out41[40];

    pr.chosen_verb = softmax_head(out41, app.last_m40, 18, pr.verb_probs,
                                  app.argmax_mode, app.sample_rng, &pr.best_verb);
    /* Top-3 verbs for AI Brain display */
    int order[18];
    for (int i = 0; i < 18; i++) order[i] = i;
    std::sort(order, order + 18, [&](int a, int b) { return pr.verb_probs[a] > pr.verb_probs[b]; });
    pr.top_verbs[0] = order[0];
    pr.top_verbs[1] = order[1];
    pr.top_verbs[2] = order[2];

    int sub = -1;
    if (pr.chosen_verb == 9) sub = 1;
    else if (pr.chosen_verb == 10) sub = 2;
    else if (pr.chosen_verb == 11) sub = 3;
    else if (pr.chosen_verb == 15) sub = 4;
    else if (pr.chosen_verb == 12) sub = 5;

    pr.chosen_conf = pr.verb_probs[pr.chosen_verb];
    if (sub > 0) {
        int off = btf_v46::MASK_OFF[sub];
        int sz  = btf_v46::ACT_SIZES[sub];
        pr.chosen_slot = softmax_head(out41 + off, app.last_m40 + off, sz, pr.slot_probs,
                                      app.argmax_mode, app.sample_rng, &pr.best_slot);
        pr.chosen_conf *= pr.slot_probs[pr.chosen_slot];
    }
    pr.flat_action = btf_v44::verb_slot_to_flat35(pr.chosen_verb, pr.chosen_slot);
    app.pred_dirty = false;
}

/* ---------------------------------------------------------------------------
 * Scenario Reset & Step Snapshot / VFX Diffing
 * ------------------------------------------------------------------------- */
static void snapshot_kinematics(const BtFastState& s, PrevKinematics& pk) {
    pk.wave = s.wave;
    pk.phase = s.phase;
    pk.px = s.px;
    pk.py = s.py;
    for (int i = 0; i < (int)s.enemy_used && i < BTF_POOL_ENEMIES; i++) {
        pk.ex[i] = s.ex[i];
        pk.ey[i] = s.ey[i];
        pk.ehp[i] = s.ehp[i];
        pk.ealive[i] = (s.eflags[i] & BTF_EF_ALIVE) ? 1 : 0;
    }
    for (int i = (int)s.enemy_used; i < BTF_POOL_ENEMIES; i++) pk.ealive[i] = 0;
    for (int p = 0; p < (int)s.wproj_used && p < BTF_POOL_WPROJ; p++) {
        pk.wpx[p] = s.wpx[p];
        pk.wpy[p] = s.wpy[p];
        pk.wpalive[p] = (s.wp_flags[p] & BTF_WPF_ALIVE) ? 1 : 0;
    }
    for (int p = (int)s.wproj_used; p < BTF_POOL_WPROJ; p++) pk.wpalive[p] = 0;
    for (int p = 0; p < (int)s.proj_used && p < BTF_POOL_PROJ; p++) {
        pk.prx[p] = s.prx[p];
        pk.pry[p] = s.pry[p];
        pk.pralive[p] = s.pralive[p];
    }
    for (int p = (int)s.proj_used; p < BTF_POOL_PROJ; p++) pk.pralive[p] = 0;
    for (int w = 0; w < BT_SLOTS; w++) pk.wpn_cd[w] = s.wpn_cd[w];
}

static void start_scenario(WebApp& app, int target_wave) {
    app.current_scenario = target_wave < 1 ? 1 : target_wave;
    std::memset(&app.s, 0, sizeof(BtFastState));
    bt_core_init_defaults(&app.s);
    app.s.cfg_character = BT_CHARACTER_DEMON;
    app.s.cfg_start_weapon = BTF_WPN_GHOST_SCEPTER_1;
    app.s.cfg_zone = 0;
    app.s.cfg_endless = 1;
    app.s.cfg_ban_mode = 1;
    app.s.cfg_dr = 0;
    app.s.cfg_combat_skip = 2;
    app.s.cfg_curric_mix = 0;
    app.s.cfg_start_wave = (unsigned short)app.current_scenario;
    app.s.init_seed = 1337ULL + (uint64_t)app.episode_counter * 2654435761ULL;
    app.episode_counter++;
    app.s.rng_ready = 0;
    bt_core_reset(&app.s);

    std::memset(app.rnn_state, 0, sizeof(app.rnn_state));
    std::memset(app.e_hit_flash, 0, sizeof(app.e_hit_flash));
    std::memset(app.wpn_recoil, 0, sizeof(app.wpn_recoil));
    for (int i = 0; i < WebApp::MAX_POPUPS; i++) app.popups[i].active = false;
    for (int i = 0; i < WebApp::MAX_RINGS; i++) app.rings[i].active = false;
    app.scepter_hp_gained = 0;
    app.sim_accum = 0.0f;
    app.shop_timer = 0.0f;
    app.death_banner_t = 0.0f;
    app.cam_x = app.s.px;
    app.cam_y = app.s.py;
    app.cam_zoom = 0.66f;
    snapshot_kinematics(app.s, app.prev);
    app.feed.clear();

    char msg[72];
    if (app.current_scenario <= 1) {
        snprintf(msg, sizeof(msg), "Started Wave 1 Fresh Run (Demon · Danger 5)");
    } else {
        snprintf(msg, sizeof(msg), "Jumped to Pre-Wave %d Shop (Demon · Danger 5)", app.current_scenario);
    }
    push_feed(app, msg, (Color){140, 225, 255, 255});
    evaluate_policy(app);
}

static void describe_and_log_interwave_action(WebApp& app, int act, bool by_human) {
    BtFastState& s = app.s;
    const char* who = by_human ? "YOU: " : "AI: ";
    char buf[72] = {};
    Color col = (Color){230, 235, 245, 255};

    if (s.phase == 1) {
        if (act >= BT_ACT_BUY0 && act < BT_ACT_BUY0 + 4) {
            int sl = act - BT_ACT_BUY0;
            char nm[44] = "Offer";
            if (s.shop_kind[sl] == BT_SHOP_ITEM && s.shop_id[sl] < BT_NITEMS)
                prettify_token(BT_ITEMS[s.shop_id[sl]].name, nm, sizeof(nm));
            else if (s.shop_kind[sl] == BT_SHOP_WEAPON && s.shop_id[sl] < BT_NWEAPONS)
                prettify_token(BT_WEAPONS[s.shop_id[sl]].id, nm, sizeof(nm), BT_WEAPONS[s.shop_id[sl]].tier);
            snprintf(buf, sizeof(buf), "%sBought %s (-%.0f Max HP)%s", who, nm, s.shop_price[sl],
                     s.shop_cursed[sl] ? " [CURSED]" : "");
            col = s.shop_cursed[sl] ? (Color){208, 136, 255, 255} : (Color){125, 242, 156, 255};
        } else if (act >= BT_ACT_LOCK0 && act < BT_ACT_LOCK0 + 4) {
            int sl = act - BT_ACT_LOCK0;
            char nm[44] = "Offer";
            if (s.shop_kind[sl] == BT_SHOP_ITEM && s.shop_id[sl] < BT_NITEMS)
                prettify_token(BT_ITEMS[s.shop_id[sl]].name, nm, sizeof(nm));
            else if (s.shop_kind[sl] == BT_SHOP_WEAPON && s.shop_id[sl] < BT_NWEAPONS)
                prettify_token(BT_WEAPONS[s.shop_id[sl]].id, nm, sizeof(nm), BT_WEAPONS[s.shop_id[sl]].tier);
            snprintf(buf, sizeof(buf), "%sLocked %s%s", who, nm,
                     s.fish_hook_count > 0 ? " (Fish Hook curse!)" : "");
            col = (Color){255, 216, 102, 255};
        } else if (act >= BT_ACT_BAN0 && act < BT_ACT_BAN0 + 4) {
            int sl = act - BT_ACT_BAN0;
            char nm[44] = "Item";
            if (s.shop_kind[sl] == BT_SHOP_ITEM && s.shop_id[sl] < BT_NITEMS)
                prettify_token(BT_ITEMS[s.shop_id[sl]].name, nm, sizeof(nm));
            snprintf(buf, sizeof(buf), "%sBanned %s (pool thinning)", who, nm);
            col = (Color){255, 118, 118, 255};
        } else if (act >= BT_ACT_RECYCLE0 && act < BT_ACT_RECYCLE0 + 6) {
            int sl = act - BT_ACT_RECYCLE0;
            unsigned short wid = s.wpn_id[sl];
            char nm[44] = "Weapon";
            if (wid < BT_NWEAPONS) prettify_token(BT_WEAPONS[wid].id, nm, sizeof(nm), BT_WEAPONS[wid].tier);
            bool comb = btf_weapon_can_combine(&s, sl) != 0;
            snprintf(buf, sizeof(buf), "%s%s %s", who, comb ? "Combined" : "Recycled", nm);
            col = comb ? (Color){130, 210, 255, 255} : (Color){215, 185, 130, 255};
        } else if (act == BT_ACT_REROLL) {
            if (s.shop_free_rerolls_left > 0) snprintf(buf, sizeof(buf), "%sUsed Free Reroll", who);
            else {
                float rr = btf_ceilf((float)btf_reroll_cost(s.wave, s.paid_rerolls) *
                    btf_maxf(0.1f, 1.0f + s.eff_reroll_price_pct * 0.01f));
                snprintf(buf, sizeof(buf), "%sRerolled Shop (-%.0f Mat)", who, rr);
            }
            col = (Color){185, 205, 230, 255};
        } else if (act == BT_ACT_SKIP) {
            snprintf(buf, sizeof(buf), "%sEntered Wave %d!", who, s.wave + 1);
            col = (Color){130, 245, 190, 255};
        }
    } else if (s.phase == 2) {
        if (s.crate_kind != BT_SHOP_NONE && s.crate_id < BT_NITEMS) {
            char nm[44];
            prettify_token(BT_ITEMS[s.crate_id].name, nm, sizeof(nm));
            if (act == BT_ACT_CRATE_TAKE) {
                snprintf(buf, sizeof(buf), "%sTook Crate: %s", who, nm);
                col = (Color){130, 245, 165, 255};
            } else {
                snprintf(buf, sizeof(buf), "%sRecycled Crate: %s (+Mat)", who, nm);
                col = (Color){245, 210, 120, 255};
            }
        } else if (act == BT_ACT_REROLL) {
            snprintf(buf, sizeof(buf), "%sRerolled Level-Up (-%d Mat)", who, s.lvl_reroll_price);
            col = (Color){185, 205, 230, 255};
        } else if (act >= BT_ACT_LVL0 && act < BT_ACT_LVL0 + 4) {
            int sl = act - BT_ACT_LVL0;
            if (btf_lvl_offer_present(&s, sl)) {
                const BtUpgrade& up = BT_UPGRADES[s.lvl_offers[sl] - 1];
                const char* stn = up.stat < BT_NSTATS ? STAT_LABELS[up.stat] : "Stat";
                snprintf(buf, sizeof(buf), "%sLevel-Up: %+.0f %s (T%d)", who, up.value, stn, up.tier);
                col = tier_border_color((int)up.tier - 1);
            }
        }
    }
    if (buf[0]) push_feed(app, buf, col);
}

static void execute_sim_step(WebApp& app, int flat_act, bool by_human) {
    BtFastState& s = app.s;
    int pre_phase = s.phase;
    int pre_wave  = s.wave;
    int pre_kills = s.kills;
    int pre_tardi = s.tardigrade_charges;
    int pre_inv   = s.invuln_ticks;
    float pre_hp  = s.hp;
    float pre_mhp = s.max_hp;
    float pre_raw0 = s.stat_raw[0];
    int pre_lvl   = s.level;
    int pre_crates = s.pending_crates + s.pending_leg_crates;

    if (pre_phase != 0) {
        describe_and_log_interwave_action(app, flat_act, by_human);
    } else {
        snapshot_kinematics(s, app.prev);
        if (flat_act == 2 || flat_act == 3 || flat_act == 4) app.player_facing = 1;
        else if (flat_act == 6 || flat_act == 7 || flat_act == 8) app.player_facing = -1;
    }

    float rew = 0.0f, term = 0.0f;
    bt_core_step(&s, flat_act, &rew, &term);

    if (term > 0.5f) {
        app.last_death_wave = pre_wave;
        app.last_death_kills = pre_kills;
        app.last_death_mhp = pre_mhp;
        app.last_death_lvl = pre_lvl;
        app.death_banner_t = 2.2f;
        std::memset(app.rnn_state, 0, sizeof(app.rnn_state));
        app.scepter_hp_gained = 0;
        snapshot_kinematics(s, app.prev);
        char dmsg[72];
        snprintf(dmsg, sizeof(dmsg), "Run Ended on Wave %d (%d kills, %.0f Max HP) — New Run!",
                 pre_wave, pre_kills, pre_mhp);
        push_feed(app, dmsg, (Color){255, 110, 110, 255});
        evaluate_policy(app);
        return;
    }

    if (pre_phase == 0 && s.phase == 0 && s.wave == pre_wave) {
        /* Detect enemy hits & deaths for juicy combat feedback */
        for (int i = 0; i < BTF_POOL_ENEMIES; i++) {
            if (!app.prev.ealive[i]) continue;
            bool now_alive = (i < (int)s.enemy_used) && ((s.eflags[i] & BTF_EF_ALIVE) != 0);
            if (!now_alive) {
                push_ring(app, app.prev.ex[i], app.prev.ey[i], 28.0f, (Color){255, 220, 160, 175}, 0.20f);
            } else if (s.ehp[i] < app.prev.ehp[i] - 0.5f) {
                app.e_hit_flash[i] = 0.10f;
                float dmg = app.prev.ehp[i] - s.ehp[i];
                if (dmg >= 12.0f || (s.eflags[i] & (BTF_EF_BOSS | BTF_EF_ELITE))) {
                    char db[24];
                    snprintf(db, sizeof(db), "%.0f", dmg);
                    push_popup(app, s.ex[i], s.ey[i] - 18.0f, db, (Color){255, 240, 175, 245}, 0.50f);
                }
            }
        }
        /* Weapon fire recoil detection */
        for (int w = 0; w < (int)s.wpn_count && w < BT_SLOTS; w++) {
            if (s.wpn_cd[w] > app.prev.wpn_cd[w] + 2.0f) {
                app.wpn_recoil[w] = 1.0f;
            }
        }
        /* Ghost Scepter +1 Max HP proc & Level-Up */
        int raw_hp_gain = (int)std::round(s.stat_raw[0] - pre_raw0) - (s.level - pre_lvl);
        if (raw_hp_gain > 0) {
            app.scepter_hp_gained += raw_hp_gain;
            char hb[32];
            snprintf(hb, sizeof(hb), "+%d Max HP", raw_hp_gain);
            push_popup(app, s.px, s.py - 34.0f, hb, (Color){92, 248, 206, 255}, 0.95f);
        }
        if (s.level > pre_lvl) {
            push_popup(app, s.px, s.py - 50.0f, "LEVEL UP!", (Color){140, 255, 130, 255}, 1.05f);
        }
        /* Player damage / heal / Tardigrade / Dodge / Crate / Spicy Sauce */
        if (s.hp < pre_hp - 0.5f) {
            char hb[24];
            snprintf(hb, sizeof(hb), "-%.0f", pre_hp - s.hp);
            push_popup(app, s.px, s.py - 26.0f, hb, (Color){255, 82, 82, 255}, 0.90f);
            push_ring(app, s.px, s.py, 55.0f, (Color){255, 70, 70, 220}, 0.28f);
        } else if (s.tardigrade_charges < pre_tardi) {
            push_popup(app, s.px, s.py - 30.0f, "BLOCKED!", (Color){100, 230, 255, 255}, 0.95f);
            push_ring(app, s.px, s.py, 68.0f, (Color){100, 230, 255, 230}, 0.35f);
        } else if (pre_inv == 0 && s.invuln_ticks > 0 && s.hp >= pre_hp - 0.1f) {
            push_popup(app, s.px, s.py - 26.0f, "DODGE", (Color){210, 235, 255, 255}, 0.70f);
        } else if (s.hp > pre_hp + 2.2f) {
            char hb[24];
            snprintf(hb, sizeof(hb), "+%.0f", s.hp - pre_hp);
            push_popup(app, s.px, s.py - 24.0f, hb, (Color){110, 248, 135, 255}, 0.70f);
            if (s.spicy_sauce_count > 0) {
                float srad = 185.0f * btf_maxf(0.5f, 1.0f + s.eff_expl_size_pct * 0.01f);
                push_ring(app, s.px, s.py, srad, (Color){255, 145, 50, 235}, 0.36f);
            }
        }
        if (s.pending_crates + s.pending_leg_crates > pre_crates) {
            push_popup(app, s.px, s.py - 42.0f, "CRATE!", (Color){255, 215, 95, 255}, 0.95f);
        }
    } else if (s.phase == 0 && pre_phase != 0) {
        snapshot_kinematics(s, app.prev);
        app.cam_x = s.px;
        app.cam_y = s.py;
    }

    evaluate_policy(app);
}

/* ---------------------------------------------------------------------------
 * Retail Item Stat Preview Helper (exact BtFastState delta!)
 * ------------------------------------------------------------------------- */
static int format_item_stat_lines(const BtFastState& base, unsigned short item_id,
                                  char lines[5][56], Color cols[5]) {
    if (item_id >= BT_NITEMS) return 0;
    int n = 0;
    const char* hint = item_passive_hint(item_id);
    if (hint && n < 5) {
        snprintf(lines[n], 56, "%s", hint);
        bool trap = strncmp(hint, "TRAP", 4) == 0;
        cols[n] = trap ? (Color){255, 105, 105, 255} : (Color){248, 218, 130, 255};
        n++;
    }
    static BtFastState tmp;
    tmp = base;
    btf_grant_item_raw(&tmp, item_id, 1);
    for (int st = 0; st < BT_NSTATS && n < 5; st++) {
        float d = tmp.stat_raw[st] - base.stat_raw[st];
        if (std::fabs(d) >= 0.4f) {
            snprintf(lines[n], 56, "%+.0f %s", d, STAT_LABELS[st]);
            cols[n] = (d > 0.0f) ? (Color){125, 240, 150, 255} : (Color){255, 115, 115, 255};
            n++;
        }
    }
    if (n < 5 && tmp.eff_pierce != base.eff_pierce) {
        int d = (int)tmp.eff_pierce - (int)base.eff_pierce;
        snprintf(lines[n], 56, "%+d Piercing", d);
        cols[n] = (Color){125, 240, 150, 255};
        n++;
    }
    if (n < 5 && tmp.eff_bounce != base.eff_bounce) {
        int d = (int)tmp.eff_bounce - (int)base.eff_bounce;
        snprintf(lines[n], 56, "%+d Projectile Bounce", d);
        cols[n] = (Color){125, 240, 150, 255};
        n++;
    }
    if (n < 5 && std::fabs(tmp.eff_pickup_range_pct - base.eff_pickup_range_pct) >= 1.0f) {
        float d = tmp.eff_pickup_range_pct - base.eff_pickup_range_pct;
        snprintf(lines[n], 56, "%+.0f%% Pickup Range", d);
        cols[n] = d > 0 ? (Color){125, 240, 150, 255} : (Color){255, 115, 115, 255};
        n++;
    }
    if (n < 5 && std::fabs(tmp.eff_expl_dmg_pct - base.eff_expl_dmg_pct) >= 1.0f) {
        float d = tmp.eff_expl_dmg_pct - base.eff_expl_dmg_pct;
        snprintf(lines[n], 56, "%+.0f%% Explosion Dmg", d);
        cols[n] = d > 0 ? (Color){125, 240, 150, 255} : (Color){255, 115, 115, 255};
        n++;
    }
    if (n < 5 && std::fabs(tmp.eff_items_price_pct - base.eff_items_price_pct) >= 1.0f) {
        float d = tmp.eff_items_price_pct - base.eff_items_price_pct;
        snprintf(lines[n], 56, "%+.0f%% Item Price", d);
        cols[n] = d < 0 ? (Color){125, 240, 150, 255} : (Color){255, 115, 115, 255};
        n++;
    }
    return n;
}

static int format_weapon_stat_lines(const BtFastState& s, unsigned short wid,
                                    char lines[5][56], Color cols[5]) {
    if (wid >= BT_NWEAPONS) return 0;
    const BtWeaponDef& wd = BT_WEAPONS[wid];
    const BtItemWeaponStats& ws = BT_WEAPON_STATS[wd.stats];
    int n = 0;

    if (wd.family == BTF_WPN_GHOST_SCEPTER_1) {
        int th = wd.tier == 0 ? 20 : (wd.tier == 1 ? 18 : (wd.tier == 2 ? 16 : 12));
        snprintf(lines[n], 56, "+1 Max HP every %d kills this wave", th);
        cols[n] = (Color){100, 248, 210, 255};
        n++;
    } else if (wd.family == BTF_WPN_PRUNER_1) {
        snprintf(lines[n], 56, "Spawns a healing fruit Garden");
        cols[n] = (Color){130, 245, 155, 255};
        n++;
    }

    float base_dmg = (float)ws.damage;
    for (int sc = 0; sc < (int)ws.scaling_count; sc++) {
        const BtItemScaling& sr = BT_WEAPON_SCALING[ws.scaling_first + sc];
        int cs = btf_istr_to_core_stat(sr.stat);
        if (cs == 0) base_dmg += s.max_hp * sr.ratio;
        else if (cs > 0 && cs < BT_NSTATS) base_dmg += s.stat_eff[cs] * sr.ratio;
    }
    float eff_dmg = btf_maxf(1.0f, base_dmg * btf_maxf(0.20f, 1.0f + s.stat_eff[5] * 0.01f));
    float cd_sec  = btf_wpn_cd_max(&s, wid) / 60.0f;

    snprintf(lines[n], 56, "Damage: %.0f%s   Cooldown: %.2fs",
             eff_dmg, ws.nb_projectiles > 1 ? TextFormat(" x%d", ws.nb_projectiles) : "", cd_sec);
    cols[n] = (Color){230, 236, 245, 255};
    n++;

    int crit_pct = (int)std::round(btf_clampf(ws.crit_chance + s.stat_eff[9] * 0.01f, 0.0f, 1.0f) * 100.0f);
    snprintf(lines[n], 56, "Crit: %d%% (x%.1f)   Range: %.0f",
             crit_pct, ws.crit_damage > 1.0f ? ws.crit_damage : 1.5f,
             (float)ws.max_range + (wd.kind == BT_WEAPON_KIND_MELEE ? s.stat_eff[18] * 0.5f : s.stat_eff[18]));
    cols[n] = (Color){190, 205, 225, 255};
    n++;

    /* Weapon set tags */
    char set_buf[56] = "Set: ";
    for (int k = 0; k < (int)wd.set_count; k++) {
        int sid = (int)BT_WEAPON_SET_IDS[wd.set_first + k];
        const char* sn = (sid == 11) ? "Ethereal" : (sid == 3) ? "Support" : (sid == 6) ? "Heavy"
                       : (sid == 9) ? "Gun" : (sid == 7) ? "Precise" : (sid == 2) ? "Blade"
                       : (sid == 4) ? "Blunt" : (sid == 8) ? "Primitive" : "Legendary";
        if (k > 0) strncat(set_buf, ", ", sizeof(set_buf) - strlen(set_buf) - 1);
        strncat(set_buf, sn, sizeof(set_buf) - strlen(set_buf) - 1);
    }
    if (wd.set_count > 0 && n < 5) {
        snprintf(lines[n], 56, "%s", set_buf);
        cols[n] = (Color){165, 215, 255, 255};
        n++;
    }
    return n;
}

/* ---------------------------------------------------------------------------
 * Rendering: AI Brain & Decision Dock
 * ------------------------------------------------------------------------- */
static void draw_ai_brain_panel(const WebApp& app, float x, float y, float w, float h) {
    const BtFastState& s = app.s;
    const PolicyPred& pr = app.pred;
    const WebAssets& a = app.art;

    DrawRectangleRounded((Rectangle){x, y, w, h}, 0.05f, 8, (Color){14, 18, 26, 224});
    DrawRectangleRoundedLinesEx((Rectangle){x, y, w, h}, 0.05f, 8, 1.5f, (Color){78, 165, 235, 190});

    draw_txt(a, app.autopilot ? "AI BRAIN (v46 · 100B)" : "AI COACH (MANUAL MODE)",
             x + 12, y + 8, 16, (Color){115, 215, 255, 255});
    char vtxt[32];
    snprintf(vtxt, sizeof(vtxt), "V(s) %+.2f", pr.value);
    Color vcol = pr.value >= 0.0f ? (Color){125, 240, 165, 255} : (Color){255, 130, 120, 255};
    draw_txt(a, vtxt, x + w - measure_txt(a, vtxt, 15) - 12, y + 9, 15, vcol);

    /* Top-3 action probability bars */
    float by = y + 32;
    for (int r = 0; r < 3; r++) {
        int vb = pr.top_verbs[r];
        float p = pr.verb_probs[vb];
        char lbl[44];
        if (r == 0 && (vb == 9 || vb == 10 || vb == 11 || vb == 15 || vb == 12)) {
            snprintf(lbl, sizeof(lbl), "%s #%d", VERB_LABELS[vb], pr.chosen_slot + 1);
        } else {
            snprintf(lbl, sizeof(lbl), "%s", VERB_LABELS[vb]);
        }
        float bar_w = w - 24;
        DrawRectangle((int)(x + 12), (int)by, (int)bar_w, 16, (Color){30, 36, 48, 220});
        Color bc = (r == 0) ? (Color){72, 196, 255, 210} : (Color){76, 102, 138, 180};
        DrawRectangle((int)(x + 12), (int)by, (int)(bar_w * btf_clampf(p, 0.0f, 1.0f)), 16, bc);
        draw_txt(a, lbl, x + 16, by + 1, 13, RAYWHITE);
        char pct[16];
        snprintf(pct, sizeof(pct), "%.0f%%", p * 100.0f);
        draw_txt(a, pct, x + w - measure_txt(a, pct, 13) - 16, by + 1, 13, RAYWHITE);
        by += 20;
    }

    /* Durandian Demon Strategy & Economy readout */
    float proj_hp = btf_floorf((s.materials * 0.5f) / 13.0f);
    float pad_hp  = s.padding_count > 0 ? btf_floorf(btf_maxf(0.0f, s.materials) / 80.0f) * s.padding_count : 0.0f;
    const char* strat = (s.wave < 20) ? "Plan: Farm Ghost Scepter HP + Harvest"
                      : (s.wave < 30) ? "Plan: Stack Padding + Tardigrades"
                                      : "Plan: Endless Scaling + Tardigrade Kite";
    draw_txt(a, strat, x + 12, by + 3, 13, (Color){245, 212, 120, 255});
    by += 21;
    char eco[64];
    snprintf(eco, sizeof(eco), "Wave-End: +%.0f HP  |  Pad: +%.0f HP  |  Scep: +%d",
             proj_hp, pad_hp, app.scepter_hp_gained);
    draw_txt(a, eco, x + 12, by, 12.5f, (Color){175, 225, 195, 255});
    by += 18;

    /* Combat mini polar radar OR Recent Shop/Level-Up Feed */
    if (s.phase == 0 && h >= 195.0f) {
        float cx = x + 52.0f, cy = by + 40.0f;
        for (int b = 1; b <= 3; b++)
            DrawCircleLines((int)cx, (int)cy, b * 11.5f, (Color){70, 90, 115, 140});
        static const float ANG[8] = {-1.5708f, -0.7854f, 0.0f, 0.7854f, 1.5708f, 2.3562f, 3.1416f, -2.3562f};
        for (int bd = 0; bd < 3; bd++) {
            float r_mid = (bd + 0.65f) * 11.5f;
            for (int oc = 0; oc < 8; oc++) {
                float en_v = app.last_obs[96 + bd * 8 + oc];
                float pr_v = app.last_obs[96 + 24 + bd * 8 + oc];
                float pk_v = app.last_obs[96 + 48 + bd * 8 + oc] + app.last_obs[96 + 72 + bd * 8 + oc];
                float px = cx + std::cos(ANG[oc]) * r_mid;
                float py = cy + std::sin(ANG[oc]) * r_mid;
                float thr = std::max(en_v, pr_v);
                if (thr > 0.05f) {
                    unsigned char al = (unsigned char)btf_clampf(70.0f + thr * 150.0f, 70.0f, 235.0f);
                    DrawCircle((int)px, (int)py, 3.2f, (Color){255, 85, 95, al});
                } else if (pk_v > 0.05f) {
                    DrawCircle((int)px, (int)py, 2.6f, (Color){110, 240, 145, 185});
                }
            }
        }
        if (pr.chosen_verb >= 1 && pr.chosen_verb <= 8) {
            float a0 = ANG[pr.chosen_verb - 1];
            DrawLineEx((Vector2){cx, cy}, (Vector2){cx + std::cos(a0) * 34.0f, cy + std::sin(a0) * 34.0f},
                       2.5f, (Color){100, 245, 255, 255});
        }
        draw_txt(a, "8x3 Polar Radar", x + 100, by + 6, 13, (Color){155, 195, 230, 255});
        draw_txt(a, "Red: Threats/Telegraphs", x + 100, by + 23, 12, (Color){245, 130, 135, 255});
        draw_txt(a, "Green: Fruit/Crates/Gold", x + 100, by + 39, 12, (Color){130, 235, 155, 255});
        draw_txt(a, "Cyan: AI Move Vector", x + 100, by + 55, 12, (Color){115, 235, 255, 255});
    } else if (!app.feed.empty()) {
        draw_txt(a, "Recent Decisions:", x + 12, by + 2, 12.5f, (Color){155, 175, 200, 255});
        by += 17;
        for (size_t fi = 0; fi < app.feed.size() && by + 14 < y + h; fi++) {
            char clipped[72];
            snprintf(clipped, sizeof(clipped), "%s", app.feed[fi].text);
            while (strlen(clipped) > 8 && measure_txt(a, clipped, 12.0f) > w - 24.0f) {
                size_t L = strlen(clipped);
                clipped[L - 2] = '.';
                clipped[L - 1] = '\0';
            }
            draw_txt(a, clipped, x + 12, by, 12.0f, app.feed[fi].col);
            by += 15;
        }
    }
}

/* ---------------------------------------------------------------------------
 * Rendering: Phase 0 — Retail Combat Arena & HUD
 * ------------------------------------------------------------------------- */
static void render_combat_arena(WebApp& app, float alpha) {
    const BtFastState& s = app.s;
    const PrevKinematics& pk = app.prev;
    WebAssets& a = app.art;
    bool same_wave = (pk.phase == 0 && pk.wave == s.wave);

    float ipx = same_wave ? (pk.px + (s.px - pk.px) * alpha) : s.px;
    float ipy = same_wave ? (pk.py + (s.py - pk.py) * alpha) : s.py;

    /* Gather live & spawning Bosses / Elites for camera framing + retail top Boss HP bar */
    struct BossEntry {
        int slot;
        unsigned short kind;
        bool is_boss;
        float wx, wy;
        float hp, max_hp;
    };
    BossEntry bosses[8];
    int n_bosses = 0;
    float boss_cx = 0.0f, boss_cy = 0.0f;
    for (int i = 0; i < (int)s.enemy_used; i++) {
        unsigned char fl = s.eflags[i];
        if ((fl & BTF_EF_ALIVE) == 0 || (fl & (BTF_EF_BOSS | BTF_EF_ELITE)) == 0) continue;
        float wx = (same_wave && pk.ealive[i]) ? (pk.ex[i] + (s.ex[i] - pk.ex[i]) * alpha) : s.ex[i];
        float wy = (same_wave && pk.ealive[i]) ? (pk.ey[i] + (s.ey[i] - pk.ey[i]) * alpha) : s.ey[i];
        boss_cx += wx;
        boss_cy += wy;
        if (n_bosses < 8) {
            bosses[n_bosses++] = {
                i,
                (unsigned short)(s.ekind[i] < BT_NKINDS ? s.ekind[i] : 24),
                (fl & BTF_EF_BOSS) != 0,
                wx, wy,
                s.ehp[i], s.emax_hp[i]
            };
        }
    }
    int n_boss_births = 0;
    float min_boss_birth_t = 999.0f;
    for (int i = 0; i < (int)s.birth_used; i++) {
        if (s.btimer[i] > 0.0f && (s.bflags[i] & (BTF_EF_BOSS | BTF_EF_ELITE))) {
            n_boss_births++;
            if (s.btimer[i] < min_boss_birth_t) min_boss_birth_t = s.btimer[i];
        }
    }

    /* Retail 1080p-equivalent follow camera (widens to 0.60x & biases toward Boss/Elite!) */
    float target_zoom = app.cam_follow
        ? ((n_bosses > 0 || n_boss_births > 0 || s.wave_has_boss || s.wave_has_elite) ? 0.60f : 0.66f)
        : 0.415f;
    app.cam_zoom += (target_zoom - app.cam_zoom) * 0.14f;
    float zoom = app.cam_zoom;

    if (app.cam_follow) {
        float tx = ipx, ty = ipy;
        if (n_bosses > 0) {
            float bx = boss_cx / (float)n_bosses;
            float by = boss_cy / (float)n_bosses;
            tx += btf_clampf((bx - ipx) * 0.28f, -280.0f, 280.0f);
            ty += btf_clampf((by - ipy) * 0.28f, -240.0f, 240.0f);
        }
        app.cam_x += (tx - app.cam_x) * 0.14f;
        app.cam_y += (ty - app.cam_y) * 0.14f;
        float half_vw = (WIN_W * 0.5f) / zoom;
        float half_vh = (WIN_H * 0.5f) / zoom;
        float pad_x = 90.0f;
        float pad_top = 240.0f; /* keeps top arena wall below top-left Vitals & top-right AI Brain HUD! */
        float pad_bot = 120.0f;
        if (BT_ARENA_W + 2.0f * pad_x > 2.0f * half_vw)
            app.cam_x = btf_clampf(app.cam_x, half_vw - pad_x, BT_ARENA_W + pad_x - half_vw);
        else
            app.cam_x = BT_ARENA_W * 0.5f;
        if (BT_ARENA_H + pad_top + pad_bot > 2.0f * half_vh)
            app.cam_y = btf_clampf(app.cam_y, half_vh - pad_top, BT_ARENA_H + pad_bot - half_vh);
        else
            app.cam_y = (BT_ARENA_H + pad_bot - pad_top) * 0.5f;
    } else {
        app.cam_x = BT_ARENA_W * 0.5f + 36.0f;
        app.cam_y = BT_ARENA_H * 0.5f - 52.0f;
    }

    auto to_sx = [&](float wx) { return WIN_W * 0.5f + (wx - app.cam_x) * zoom; };
    auto to_sy = [&](float wy) { return WIN_H * 0.5f + (wy - app.cam_y) * zoom; };

    ClearBackground((Color){34, 28, 24, 255});

    /* 1. Retail 64x64 Crash-Zone Dirt Tileset + Arena Wall Frame */
    float ax0 = to_sx(0.0f), ay0 = to_sy(0.0f);
    float aw  = BT_ARENA_W * zoom, ah = BT_ARENA_H * zoom;
    DrawRectangle((int)(ax0 - 14 * zoom), (int)(ay0 - 14 * zoom),
                  (int)(aw + 28 * zoom), (int)(ah + 28 * zoom), (Color){84, 70, 58, 255});
    if (a.tiles.id > 0) {
        const int nx = (int)(BT_ARENA_W / 64.0f);
        const int ny = (int)(BT_ARENA_H / 64.0f);
        float tw = 64.0f * zoom + 0.6f;
        for (int ty = 0; ty < ny; ty++) {
            float sy = to_sy(ty * 64.0f);
            if (sy + tw < -8 || sy > WIN_H + 8) continue;
            for (int tx = 0; tx < nx; tx++) {
                float sx = to_sx(tx * 64.0f);
                if (sx + tw < -8 || sx > WIN_W + 8) continue;
                uint32_t h = (uint32_t)(tx * 73856093u ^ ty * 19349663u ^ (uint32_t)s.wave * 83492791u);
                int cx_t = 2, cy_t = 3; /* ground_tiles.tres priority 50 base dirt tile */
                if ((h % 62u) < 11u) {
                    int v = (int)(h % 11u);
                    cx_t = v % 3;
                    cy_t = v / 3;
                }
                Rectangle src = {(float)(cx_t * 64), (float)(cy_t * 64), 64.0f, 64.0f};
                Rectangle dst = {sx, sy, tw, tw};
                DrawTexturePro(a.tiles, src, dst, (Vector2){0, 0}, 0.0f, (Color){236, 228, 220, 255});
            }
        }
    } else {
        DrawRectangle((int)ax0, (int)ay0, (int)aw, (int)ah, (Color){68, 58, 49, 255});
    }
    DrawRectangleLinesEx((Rectangle){ax0 - 4, ay0 - 4, aw + 8, ah + 8}, 6.0f, (Color){120, 103, 88, 255});
    DrawRectangleLinesEx((Rectangle){ax0 - 10, ay0 - 10, aw + 20, ah + 20}, 4.0f, (Color){44, 36, 30, 255});

    /* 2. Gardens & Red-X Pending Births */
    for (int i = 0; i < (int)s.struct_count; i++) {
        if (s.skind[i] != BTF_STRUCT_GARDEN) continue;
        float gx = to_sx(s.sx[i]), gy = to_sy(s.sy[i]);
        DrawEllipse((int)gx, (int)(gy + 26 * zoom), 34 * zoom, 13 * zoom, (Color){0, 0, 0, 75});
        if (a.garden.id > 0) draw_spr(a.garden, gx, gy, zoom * 0.95f, 0.0f, false, WHITE);
        else DrawCircle((int)gx, (int)gy, 26 * zoom, (Color){65, 165, 85, 255});
        float prog = btf_clampf(1.0f - s.scd[i] / 900.0f, 0.0f, 1.0f);
        DrawRing((Vector2){gx, gy - 36 * zoom}, 7 * zoom, 10 * zoom, -90, -90 + 360 * prog, 18, (Color){125, 248, 140, 220});
    }
    for (int i = 0; i < (int)s.birth_used; i++) {
        if (s.btimer[i] <= 0.0f) continue;
        float bx = to_sx(s.bx[i]), by = to_sy(s.by[i]);
        bool eb_birth = (s.bflags[i] & (BTF_EF_BOSS | BTF_EF_ELITE)) != 0;
        float urg = btf_clampf(1.0f - s.btimer[i] / BT_BIRTH_FRAMES, 0.1f, 1.0f);
        float base_p = eb_birth ? 0.48f : 0.22f;
        float pulse = base_p + (eb_birth ? 0.12f : 0.07f) * std::sin(app.anim_clock * 18.0f + i);
        unsigned char al = (unsigned char)(eb_birth ? (185 + 70 * urg) : (115 + 135 * urg));
        if (eb_birth) {
            DrawRing((Vector2){bx, by}, 34.0f * zoom, 42.0f * zoom, 0, 360, 28,
                     (s.bflags[i] & BTF_EF_BOSS) ? (Color){255, 70, 85, 210} : (Color){255, 165, 55, 210});
        }
        if (a.birth.id > 0) {
            Color bc = eb_birth ? (Color){255, 210, 90, al} : (Color){255, 95, 95, al};
            draw_spr(a.birth, bx, by, zoom * pulse, 0.0f, false, bc);
        } else {
            float r = (eb_birth ? 28.0f : 14.0f) * zoom;
            DrawLineEx((Vector2){bx - r, by - r}, (Vector2){bx + r, by + r}, eb_birth ? 5.0f : 3.5f, (Color){255, 75, 75, al});
            DrawLineEx((Vector2){bx - r, by + r}, (Vector2){bx + r, by - r}, eb_birth ? 5.0f : 3.5f, (Color){255, 75, 75, al});
        }
        if (eb_birth) {
            const char* blbl = (s.bflags[i] & BTF_EF_BOSS) ? "BOSS SPAWNING!" : "ELITE SPAWNING!";
            draw_txt(a, blbl, bx - measure_txt(a, blbl, 14) * 0.5f, by - 46.0f * zoom, 14, (Color){255, 225, 110, 255});
        }
    }

    /* 3. Floor Materials & Consumables (Fruits / Item Boxes / Red Legendary Crates) */
    for (int i = 0; i < (int)s.mat_used; i++) {
        if (s.mattr[i] == 0) continue;
        float mx = to_sx(s.mx[i]), my = to_sy(s.my[i]);
        float bob = std::sin(app.anim_clock * 5.0f + i) * 2.0f * zoom;
        if (a.mat.id > 0) draw_spr(a.mat, mx, my + bob, zoom * 0.44f, 0.0f, false, WHITE);
        else DrawCircle((int)mx, (int)(my + bob), 6 * zoom, (Color){115, 240, 140, 255});
    }
    for (int i = 0; i < (int)s.cons_used; i++) {
        unsigned char ct = s.ctype[i];
        if (ct == BTF_CONS_NONE) continue;
        float cx = to_sx(s.cx[i]), cy = to_sy(s.cy[i]);
        DrawEllipse((int)cx, (int)(cy + 14 * zoom), 16 * zoom, 6 * zoom, (Color){0, 0, 0, 80});
        if (ct == BTF_CONS_LEG) {
            DrawCircleGradient((int)cx, (int)cy, 28 * zoom, (Color){255, 80, 90, 105}, (Color){255, 80, 90, 0});
            if (a.leg_box.id > 0) draw_spr(a.leg_box, cx, cy, zoom * 0.58f, 0.0f, false, WHITE);
            else DrawRectangle((int)(cx - 14 * zoom), (int)(cy - 14 * zoom), (int)(28 * zoom), (int)(28 * zoom), RED);
        } else if (ct == BTF_CONS_CRATE) {
            DrawCircleGradient((int)cx, (int)cy, 24 * zoom, (Color){255, 215, 95, 85}, (Color){255, 215, 95, 0});
            if (a.box.id > 0) draw_spr(a.box, cx, cy, zoom * 0.58f, 0.0f, false, WHITE);
            else DrawRectangle((int)(cx - 12 * zoom), (int)(cy - 12 * zoom), (int)(24 * zoom), (int)(24 * zoom), GOLD);
        } else {
            if (a.fruit.id > 0) draw_spr(a.fruit, cx, cy, zoom * 0.52f, 0.0f, false, WHITE);
            else DrawCircle((int)cx, (int)cy, 9 * zoom, (Color){255, 115, 135, 255});
        }
    }

    /* 4. Optional AI Vision Overlay on Arena Floor (subtle polar ring + move vector) */
    float psx = to_sx(ipx), psy = to_sy(ipy);
    if (app.show_brain) {
        DrawCircleLines((int)psx, (int)psy, 160.0f * zoom, (Color){95, 195, 255, 45});
        DrawCircleLines((int)psx, (int)psy, 380.0f * zoom, (Color){95, 195, 255, 30});
        if (app.pred.chosen_verb >= 1 && app.pred.chosen_verb <= 8) {
            static const float DX[9] = {0, 0, 0.707f, 1, 0.707f, 0, -0.707f, -1, -0.707f};
            static const float DY[9] = {0, -1, -0.707f, 0, 0.707f, 1, 0.707f, 0, -0.707f};
            int mv = app.pred.chosen_verb;
            Vector2 p0 = {psx, psy};
            Vector2 p1 = {psx + DX[mv] * 78.0f * zoom, psy + DY[mv] * 78.0f * zoom};
            DrawLineEx(p0, p1, 3.0f, (Color){90, 240, 255, 185});
            DrawCircleV(p1, 4.5f, (Color){90, 240, 255, 220});
        }
    }

    /* 5. Neutral Trees & Enemies (Pass 0 = Trees & Regular Swarm, Pass 1 = Towering Elites & Bosses on top!) */
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < (int)s.enemy_used; i++) {
            unsigned char fl = s.eflags[i];
            if ((fl & BTF_EF_ALIVE) == 0) continue;
            bool is_boss  = (fl & BTF_EF_BOSS) != 0;
            bool is_elite = (fl & BTF_EF_ELITE) != 0;
            bool is_eb    = is_boss || is_elite;
            if ((pass == 0 && is_eb) || (pass == 1 && !is_eb)) continue;

            float wx = (same_wave && pk.ealive[i]) ? (pk.ex[i] + (s.ex[i] - pk.ex[i]) * alpha) : s.ex[i];
            float wy = (same_wave && pk.ealive[i]) ? (pk.ey[i] + (s.ey[i] - pk.ey[i]) * alpha) : s.ey[i];
            float sx = to_sx(wx), sy = to_sy(wy);
            if (sx < -220 || sx > WIN_W + 220 || sy < -220 || sy > WIN_H + 220) continue;

            float rad = (float)s.eradius[i];
            if (is_eb) {
                /* Retail Boss / Elite crimson-amber ground presence ring & shadow */
                float rr = (is_boss ? 68.0f : 58.0f) * zoom;
                Color rc = is_boss ? (Color){255, 65, 82, 185} : (Color){255, 162, 54, 185};
                DrawEllipse((int)sx, (int)(sy + 26.0f * zoom), rr * 1.05f, rr * 0.44f, (Color){0, 0, 0, 130});
                DrawCircleGradient((int)sx, (int)(sy + 8.0f * zoom), rr * 1.35f,
                                   is_boss ? (Color){255, 55, 75, 68} : (Color){255, 155, 45, 62},
                                   (Color){0, 0, 0, 0});
                DrawRing((Vector2){sx, sy + 10.0f * zoom}, std::max(1.0f, rr - 3.0f), rr, 0, 360, 32, rc);
            } else {
                DrawEllipse((int)sx, (int)(sy + rad * 0.72f * zoom), rad * 0.95f * zoom, rad * 0.38f * zoom, (Color){0, 0, 0, 95});
            }

            if (fl & BTF_EF_NEUTRAL) {
                Color tint = app.e_hit_flash[i] > 0.0f ? (Color){255, 190, 190, 255} : WHITE;
                if (a.tree.id > 0) draw_spr(a.tree, sx, sy - 10 * zoom, zoom * 0.88f, 0.0f, false, tint);
                else DrawCircle((int)sx, (int)sy, rad * zoom, (Color){70, 145, 75, 255});
                continue;
            }

            unsigned short kind = s.ekind[i] < BT_NKINDS ? s.ekind[i] : 24;
            bool cursed = (s.e_armor[i] & BTF_ARM_CURSED) != 0;

            if (cursed) {
                DrawCircleGradient((int)sx, (int)sy, (rad + 18.0f) * zoom, (Color){168, 72, 255, 135}, (Color){70, 220, 210, 0});
            }
            if (fl & BTF_EF_CHARGING) {
                DrawRing((Vector2){sx, sy}, (rad + 10.0f) * zoom, (rad + 14.0f) * zoom, 0, 360, 24, (Color){255, 205, 70, 235});
            }

            float wob = std::sin(app.anim_clock * (is_eb ? 6.5f : 9.0f) + i * 1.7f) * (is_eb ? 2.5f : 3.5f);
            Color tint = app.e_hit_flash[i] > 0.0f ? (Color){255, 155, 155, 255}
                       : (cursed ? (Color){225, 195, 255, 255} : WHITE);
            Texture2D espr = a.enemies[kind];
            float overhead_y = sy - (rad + 26.0f) * zoom;
            if (espr.id > 0) {
                float esc;
                float draw_y;
                if (is_boss) {
                    /* Retail 250x260 Boss PNGs have ~35% top headroom -> native ~0.98x world scale! */
                    esc = zoom * 0.98f;
                    draw_y = sy - espr.height * esc * 0.22f;
                    overhead_y = draw_y - espr.height * esc * 0.38f;
                } else if (is_elite) {
                    esc = zoom * 0.90f;
                    draw_y = sy - espr.height * esc * 0.22f;
                    overhead_y = draw_y - espr.height * esc * 0.38f;
                } else {
                    float max_dim = (float)std::max(espr.width, espr.height);
                    float target_px = std::max(58.0f, rad * 2.75f);
                    esc = zoom * std::min(0.82f, target_px / std::max(1.0f, max_dim));
                    draw_y = sy - rad * 0.15f * zoom;
                }
                draw_spr(espr, sx, draw_y, esc, wob, ipx < wx, tint);
            } else {
                Color fc = is_boss ? (Color){225, 65, 80, 255} : (is_elite ? (Color){245, 135, 60, 255} : (Color){185, 95, 115, 255});
                DrawCircle((int)sx, (int)sy, (is_eb ? 56.0f : rad) * zoom, fc);
                if (is_eb) overhead_y = sy - 68.0f * zoom;
            }

            if (is_eb) {
                float bw = std::max(74.0f, (is_boss ? 128.0f : 112.0f) * zoom);
                float by = overhead_y;
                float frac = s.emax_hp[i] > 0.0f ? btf_clampf(s.ehp[i] / s.emax_hp[i], 0.0f, 1.0f) : 0.0f;
                DrawRectangle((int)(sx - bw * 0.5f - 2), (int)by - 2, (int)bw + 4, 11, (Color){12, 12, 18, 240});
                DrawRectangle((int)(sx - bw * 0.5f), (int)by, (int)(bw * frac), 7,
                              is_boss ? (Color){248, 62, 78, 255} : (Color){255, 158, 54, 255});
                char enm[44];
                prettify_token(BT_KIND_NAME[kind], enm, sizeof(enm));
                draw_txt(a, enm, sx - measure_txt(a, enm, 14) * 0.5f, by - 17, 14,
                         is_boss ? (Color){255, 195, 200, 255} : (Color){255, 228, 165, 255});
            }
        }
    }

    /* 6. Enemy Telegraphs (Slashes & Pillars) & Flying Projectiles */
    for (int p = 0; p < (int)s.proj_used; p++) {
        if (!s.pralive[p]) continue;
        unsigned char sh_raw = s.prshape[p];
        unsigned char sh = sh_raw & 0x7Fu;
        bool is_slash  = (sh == BT_SHAPE_SLASH || sh == BT_SHAPE_SLASH2);
        bool is_pillar = (sh == BT_SHAPE_PILLAR);
        float wx = (same_wave && pk.pralive[p]) ? (pk.prx[p] + (s.prx[p] - pk.prx[p]) * alpha) : s.prx[p];
        float wy = (same_wave && pk.pralive[p]) ? (pk.pry[p] + (s.pry[p] - pk.pry[p]) * alpha) : s.pry[p];
        float sx = to_sx(wx), sy = to_sy(wy);

        if (is_slash) {
            bool active = (s.prage[p] >= 0.48f && s.prage[p] < 0.60f);
            float prog  = btf_clampf(s.prage[p] / 0.48f, 0.0f, 1.0f);
            float deg   = std::atan2(s.prvy[p], s.prvx[p]) * 57.2957795f;
            Texture2D stx = active ? a.slash_hit : a.slash_warn;
            if (stx.id > 0) {
                Color tc = active ? WHITE : (Color){255, 90, 95, (unsigned char)(110 + 135 * prog)};
                draw_spr(stx, sx, sy, zoom * (active ? 0.92f : 0.85f), deg, false, tc);
            } else {
                DrawRectanglePro((Rectangle){sx, sy, 210 * zoom, 28 * zoom}, (Vector2){105 * zoom, 14 * zoom},
                                 deg, active ? (Color){255, 235, 235, 245} : (Color){255, 75, 85, 150});
            }
        } else if (is_pillar) {
            bool active = (s.prage[p] >= 0.54f && s.prage[p] <= 0.68f);
            float prog  = btf_clampf(s.prage[p] / 0.54f, 0.0f, 1.0f);
            float rad   = (float)s.prrad[p] * zoom;
            DrawCircle((int)sx, (int)sy, rad, active ? (Color){255, 75, 85, 215} : (Color){255, 70, 80, (unsigned char)(55 + 95 * prog)});
            DrawCircleLines((int)sx, (int)sy, rad, (Color){255, 120, 125, 235});
            Texture2D ptx = active ? a.pillar_hit : a.pillar_warn;
            if (ptx.id > 0) {
                draw_spr(ptx, sx, sy - 14 * zoom, zoom * 0.72f, 0.0f, false,
                         active ? WHITE : (Color){255, 120, 120, (unsigned char)(130 + 115 * prog)});
            }
        } else {
            float deg = std::atan2(s.prvy[p], s.prvx[p]) * 57.2957795f;
            float bsc = btf_clampf((float)s.prrad[p] * 2.5f / 80.0f, 0.30f, 0.56f);
            if (a.bul_enemy.id > 0) draw_spr(a.bul_enemy, sx, sy, zoom * bsc, deg, false, WHITE);
            else DrawCircle((int)sx, (int)sy, std::max(5.0f, s.prrad[p] * zoom * 0.6f), (Color){255, 85, 95, 255});
        }
    }

    /* 7. Player Projectiles (Ghost Scepter spectral bolts, Potato Thrower, Alien Eyes) */
    for (int p = 0; p < (int)s.wproj_used; p++) {
        if ((s.wp_flags[p] & BTF_WPF_ALIVE) == 0) continue;
        float wx = (same_wave && pk.wpalive[p]) ? (pk.wpx[p] + (s.wpx[p] - pk.wpx[p]) * alpha) : s.wpx[p];
        float wy = (same_wave && pk.wpalive[p]) ? (pk.wpy[p] + (s.wpy[p] - pk.wpy[p]) * alpha) : s.wpy[p];
        float sx = to_sx(wx), sy = to_sy(wy);
        float deg = std::atan2(s.wpvy[p], s.wpvx[p]) * 57.2957795f;
        bool is_scep = (s.wp_flags[p] & BTF_WPF_SCEPTER) != 0;
        bool is_crit = (s.wp_flags[p] & BTF_WPF_CRIT) != 0;
        Color tint = is_crit ? (Color){255, 245, 155, 255}
                   : (is_scep ? (Color){165, 255, 228, 255} : (Color){245, 220, 175, 255});
        if (a.bul_player.id > 0) {
            draw_spr(a.bul_player, sx, sy, zoom * (is_crit ? 0.34f : 0.27f), deg, false, tint);
        } else {
            DrawCircle((int)sx, (int)sy, 6.0f * zoom, tint);
        }
    }

    /* 8. Layered Demon Potato Rig + 6 Orbiting & Aiming Retail Weapons! */
    {
        DrawEllipse((int)psx, (int)(psy + 22 * zoom), 24 * zoom, 10 * zoom, (Color){0, 0, 0, 115});
        if (s.tardigrade_charges > 0) {
            float spulse = 38.0f + 2.5f * std::sin(app.anim_clock * 6.0f);
            DrawCircle((int)psx, (int)psy, spulse * zoom, (Color){95, 225, 255, 38});
            DrawCircleLines((int)psx, (int)psy, spulse * zoom, (Color){115, 235, 255, 190});
        }
        bool blink = (s.invuln_ticks > 0) && (((int)(app.anim_clock * 24.0f) & 1) == 0);
        Color ptint = blink ? (Color){255, 255, 255, 145} : WHITE;
        bool moving = (std::fabs(s.pvx) + std::fabs(s.pvy)) > 5.0f;
        float bob = moving ? std::sin(app.anim_clock * 18.0f) * 3.0f * zoom : 0.0f;
        bool flip = app.player_facing < 0;

        if (a.has_art) {
            float psc = zoom * 0.82f;
            draw_spr(a.d_tail,  psx, psy + bob, psc, 0.0f, flip, ptint);
            draw_spr(a.d_back,  psx, psy + bob, psc, 0.0f, flip, ptint);
            draw_spr(a.legs,    psx, psy + 18.0f * zoom - bob * 0.6f, psc, 0.0f, flip, ptint);
            draw_spr(a.potato,  psx, psy + bob, psc, 0.0f, flip, ptint);
            draw_spr(a.d_mouth, psx, psy + bob, psc, 0.0f, flip, ptint);
            draw_spr(a.d_eyes,  psx, psy + bob, psc, 0.0f, flip, ptint);
            draw_spr(a.d_front, psx, psy + bob, psc, 0.0f, flip, ptint);
        } else {
            DrawCircle((int)psx, (int)psy, 22 * zoom, (Color){195, 65, 90, 255});
        }

        /* Exact retail 6-weapon attach ring around Demon (brotato_weapon_ranged.h:166-172) */
        static const float RING[7][6][2] = {
            {{0,0},{0,0},{0,0},{0,0},{0,0},{0,0}},
            {{45,0},{0,0},{0,0},{0,0},{0,0},{0,0}},
            {{45,0},{-45,0},{0,0},{0,0},{0,0},{0,0}},
            {{45,15},{-45,15},{0,-48},{0,0},{0,0},{0,0}},
            {{45,28},{-45,28},{-45,-28},{45,-28},{0,0},{0,0}},
            {{38,35},{-38,35},{-56,-18},{56,-18},{0,-54},{0,0}},
            {{38,44},{-38,44},{-62,0},{62,0},{-38,-44},{38,-44}}
        };
        int nw = std::min((int)s.wpn_count, BT_SLOTS);
        for (int w = 0; w < nw; w++) {
            unsigned short wid = s.wpn_id[w];
            if (wid >= BT_NWEAPONS) continue;
            float ox = ipx + RING[nw][w][0];
            float oy = ipy - 12.0f + RING[nw][w][1];

            /* Aim toward nearest live enemy within weapon range */
            float best_d2 = 950.0f * 950.0f;
            int tgt = -1;
            for (int e = 0; e < (int)s.enemy_used; e++) {
                if ((s.eflags[e] & BTF_EF_ALIVE) == 0) continue;
                float dx = s.ex[e] - ox, dy = s.ey[e] - oy;
                float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) { best_d2 = d2; tgt = e; }
            }
            if (tgt >= 0) {
                app.wpn_aim_ang[w] = std::atan2(s.ey[tgt] - oy, s.ex[tgt] - ox);
            }
            float ang = app.wpn_aim_ang[w];
            float kick = app.wpn_recoil[w] * 11.0f;
            float wx = to_sx(ox - std::cos(ang) * kick);
            float wy = to_sy(oy - std::sin(ang) * kick);
            float deg = ang * 57.2957795f;
            bool wflip = (std::cos(ang) < 0.0f);
            if (wflip) deg += 180.0f;

            /* Subtle tier aura under T3/T4 weapons */
            int tier = BT_WEAPONS[wid].tier;
            if (tier >= 2) {
                Color tc = tier_border_color(tier);
                tc.a = 55;
                DrawCircle((int)wx, (int)wy, 20 * zoom, tc);
            }
            Texture2D* ws = get_wpn_sprite(a, wid);
            if (ws && ws->id > 0) {
                float max_d = (float)std::max(ws->width, ws->height);
                float wsc = zoom * std::min(0.75f, 54.0f / std::max(1.0f, max_d));
                draw_spr(*ws, wx, wy, wsc, deg, wflip, WHITE);
            } else {
                DrawCircle((int)wx, (int)wy, 9 * zoom, tier_border_color(tier));
            }
        }
    }

    /* 9. Shockwave Rings & Floating Combat Text */
    for (const ShockRing& sr : app.rings) {
        if (!sr.active) continue;
        float t = btf_clampf(sr.age / sr.life, 0.0f, 1.0f);
        float r = sr.max_r * (0.25f + 0.75f * t) * zoom;
        Color c = sr.col;
        c.a = (unsigned char)((float)sr.col.a * (1.0f - t));
        DrawRing((Vector2){to_sx(sr.x), to_sy(sr.y)}, std::max(1.0f, r - 4.0f), r, 0, 360, 32, c);
    }
    for (const FloatText& ft : app.popups) {
        if (!ft.active) continue;
        float t = btf_clampf(ft.age / ft.life, 0.0f, 1.0f);
        Color c = ft.col;
        c.a = (unsigned char)((float)ft.col.a * (1.0f - t * t));
        draw_txt(a, ft.text, to_sx(ft.x) - measure_txt(a, ft.text, 17) * 0.5f, to_sy(ft.y), 17, c);
    }

    /* 10. Retail Brotato Top-Left Vitals HUD (HP Bar, XP Bar, Materials, Demon Passive) */
    DrawRectangleRounded((Rectangle){14, 12, 290, 126}, 0.08f, 8, (Color){14, 16, 22, 210});
    /* Red HP Bar */
    float hp_frac = s.max_hp > 0.0f ? btf_clampf(s.hp / s.max_hp, 0.0f, 1.0f) : 0.0f;
    DrawRectangleRounded((Rectangle){24, 22, 270, 26}, 0.25f, 6, (Color){48, 22, 26, 240});
    DrawRectangleRounded((Rectangle){24, 22, std::max(6.0f, 270.0f * hp_frac), 26}, 0.25f, 6,
                         hp_frac < 0.30f ? (Color){245, 52, 62, 255} : (Color){215, 48, 60, 255});
    DrawRectangleRoundedLinesEx((Rectangle){24, 22, 270, 26}, 0.25f, 6, 1.5f, (Color){255, 160, 165, 140});
    char hptxt[40];
    snprintf(hptxt, sizeof(hptxt), "%.0f / %.0f", std::ceil(s.hp), std::floor(s.max_hp));
    draw_txt(a, hptxt, 24 + (270 - measure_txt(a, hptxt, 18)) * 0.5f, 25, 18, RAYWHITE);

    /* Green XP Bar */
    float xp_need = (float)btf_xp_needed(s.level);
    float xp_frac = xp_need > 0.0f ? btf_clampf(s.xp / xp_need, 0.0f, 1.0f) : 0.0f;
    DrawRectangleRounded((Rectangle){24, 54, 270, 20}, 0.25f, 6, (Color){22, 42, 28, 240});
    DrawRectangleRounded((Rectangle){24, 54, std::max(4.0f, 270.0f * xp_frac), 20}, 0.25f, 6, (Color){72, 198, 98, 255});
    char lvtxt[32];
    snprintf(lvtxt, sizeof(lvtxt), "LV. %d", s.level);
    draw_txt(a, lvtxt, 32, 55, 15, RAYWHITE);
    if (s.pending_levelups > 0) {
        char plv[24];
        snprintf(plv, sizeof(plv), "+%d UP", s.pending_levelups);
        draw_txt(a, plv, 242, 55, 14, (Color){165, 255, 140, 255});
    }

    /* Materials + Bag Bonus + Demon Wave-End Conversion */
    if (a.mat_ui.id > 0) draw_icon_fit(&a.mat_ui, (Rectangle){24, 82, 26, 26}, WHITE);
    char mtxt[64];
    if (s.bag_bonus_gold >= 1.0f)
        snprintf(mtxt, sizeof(mtxt), "%.0f  (+%.0f bag)", std::floor(s.materials), std::floor(s.bag_bonus_gold));
    else
        snprintf(mtxt, sizeof(mtxt), "%.0f", std::floor(s.materials));
    draw_txt(a, mtxt, 54, 85, 20, (Color){125, 245, 145, 255});

    float proj_hp = btf_floorf((s.materials * 0.5f) / 13.0f);
    char dpas[64];
    snprintf(dpas, sizeof(dpas), "Demon 50%% Gold -> +%.0f Max HP  |  Kills: %d", proj_hp, s.kills);
    draw_txt(a, dpas, 26, 114, 13, (Color){215, 185, 225, 240});

    /* Tardigrade & Crate Badges below vitals */
    float bx_badge = 16;
    if (s.tardigrade_count > 0) {
        DrawRectangleRounded((Rectangle){bx_badge, 144, 128, 26}, 0.3f, 6, (Color){20, 48, 64, 220});
        char tb[32];
        snprintf(tb, sizeof(tb), "Shields: %d/%d", s.tardigrade_charges, (int)s.tardigrade_count);
        draw_txt(a, tb, bx_badge + 10, 149, 14, (Color){115, 235, 255, 255});
        bx_badge += 134;
    }
    if (s.pending_crates + s.pending_leg_crates > 0) {
        DrawRectangleRounded((Rectangle){bx_badge, 144, 116, 26}, 0.3f, 6, (Color){58, 44, 18, 220});
        char cb[32];
        snprintf(cb, sizeof(cb), "Crates: +%d", s.pending_crates + s.pending_leg_crates);
        draw_txt(a, cb, bx_badge + 10, 149, 14, (Color){255, 215, 95, 255});
    }

    /* 11. Top-Center Retail Wave, Countdown Clock, & Retail Boss / Elite Health Bar(s) */
    float rem_s = std::max(0.0f, (float)(s.wave_dur_ticks - s.tick) * BT_DT);
    char wtitle[48];
    if (s.cfg_endless && s.wave > 20) snprintf(wtitle, sizeof(wtitle), "WAVE %d  ·  ENDLESS", s.wave);
    else snprintf(wtitle, sizeof(wtitle), "WAVE %d", s.wave);
    draw_txt(a, wtitle, (WIN_W - measure_txt(a, wtitle, 25)) * 0.5f, 10, 25, RAYWHITE);

    bool boss_slain = (s.wave_has_boss || s.wave_has_elite) && s.endless_boss_spawned && n_bosses == 0 && n_boss_births == 0;
    bool boss_incoming = (s.wave_has_boss || s.wave_has_elite) && !s.endless_boss_spawned && n_bosses == 0;
    const char* wsub = "";
    Color scol = (Color){255, 175, 75, 255};
    if (boss_slain) {
        wsub = s.wave_has_boss ? "BOSSES SLAIN!" : "ELITE SLAIN!";
        scol = (Color){115, 248, 155, 255};
    } else if (boss_incoming || n_boss_births > 0) {
        wsub = s.wave_has_boss ? "BOSSES INCOMING..." : "ELITE INCOMING...";
        scol = (Color){255, 215, 95, 255};
    } else if (s.wave_has_boss) {
        wsub = "BOSS WAVE";
        scol = (Color){255, 85, 95, 255};
    } else if (s.wave_has_elite) {
        wsub = "ELITE WAVE";
        scol = (Color){255, 175, 75, 255};
    } else if (s.wave_has_horde) {
        wsub = "HORDE WAVE";
        scol = (Color){255, 145, 95, 255};
    }
    if (wsub[0]) {
        draw_txt(a, wsub, (WIN_W - measure_txt(a, wsub, 13.5f)) * 0.5f, 37, 13.5f, scol);
    }
    char ttxt[16];
    snprintf(ttxt, sizeof(ttxt), "%d", (int)std::ceil(rem_s));
    draw_txt(a, ttxt, (WIN_W - measure_txt(a, ttxt, 36)) * 0.5f, wsub[0] ? 51 : 39, 36,
             rem_s <= 5.0f ? (Color){255, 215, 95, 255} : RAYWHITE);

    /* Retail Brotato Top-Center Boss / Elite Red Health Bars + Off-Screen Edge Pointers */
    if (n_bosses > 0) {
        int show_nb = std::min(n_bosses, 3);
        float bar_w = (show_nb == 1) ? 356.0f : 254.0f;
        float gap = 12.0f;
        float tot_w = show_nb * bar_w + (show_nb - 1) * gap;
        float bx0 = (WIN_W - tot_w) * 0.5f;
        float by0 = 90.0f;
        for (int b = 0; b < show_nb; b++) {
            const BossEntry& be = bosses[b];
            float rx = bx0 + b * (bar_w + gap);
            float frac = be.max_hp > 0.0f ? btf_clampf(be.hp / be.max_hp, 0.0f, 1.0f) : 0.0f;
            DrawRectangleRounded((Rectangle){rx - 2, by0 - 2, bar_w + 4, 24}, 0.25f, 6, (Color){14, 12, 18, 228});
            DrawRectangleRounded((Rectangle){rx, by0, std::max(4.0f, bar_w * frac), 20}, 0.25f, 6,
                                 be.is_boss ? (Color){218, 44, 62, 245} : (Color){224, 118, 36, 245});
            DrawRectangleRoundedLinesEx((Rectangle){rx - 1, by0 - 1, bar_w + 2, 22}, 0.25f, 6, 1.4f,
                                        be.is_boss ? (Color){255, 130, 140, 215} : (Color){255, 195, 115, 215});
            char enm[32], bline[64];
            prettify_token(BT_KIND_NAME[be.kind], enm, sizeof(enm));
            snprintf(bline, sizeof(bline), "%s   %.0f / %.0f", enm, std::ceil(be.hp), std::ceil(be.max_hp));
            draw_txt(a, bline, rx + (bar_w - measure_txt(a, bline, 13.0f)) * 0.5f, by0 + 3, 13.0f, RAYWHITE);
        }
        for (int b = 0; b < n_bosses; b++) {
            const BossEntry& be = bosses[b];
            float bsx = to_sx(be.wx), bsy = to_sy(be.wy);
            bool under_hud = (bsx < 312.0f && bsy < 150.0f)
                          || (app.show_brain && bsx > WIN_W - 330.0f && bsy < 224.0f)
                          || (bsx < 360.0f && bsy > WIN_H - 80.0f);
            if (under_hud || bsx < 36.0f || bsx > WIN_W - 36.0f || bsy < 36.0f || bsy > WIN_H - 48.0f) {
                float px_e = btf_clampf(bsx, 68.0f, WIN_W - 68.0f);
                float py_e = btf_clampf(bsy, 126.0f, WIN_H - 86.0f);
                char enm[32], tag[44];
                prettify_token(BT_KIND_NAME[be.kind], enm, sizeof(enm));
                snprintf(tag, sizeof(tag), ">> %s <<", enm);
                float tw_e = measure_txt(a, tag, 13.0f) + 18.0f;
                Rectangle pill = {px_e - tw_e * 0.5f, py_e - 12.0f, tw_e, 24.0f};
                DrawRectangleRounded(pill, 0.4f, 6, (Color){28, 16, 22, 235});
                DrawRectangleRoundedLinesEx(pill, 0.4f, 6, 1.8f,
                                            be.is_boss ? (Color){255, 82, 96, 255} : (Color){255, 172, 66, 255});
                draw_txt(a, tag, pill.x + 9.0f, pill.y + 5.0f, 13.0f, (Color){255, 225, 155, 255});
            }
        }
    }

    /* 12. Bottom-Left 6 Equipped Weapon Cards + Scepter Kill Counters */
    for (int w = 0; w < BT_SLOTS; w++) {
        float sx = 16.0f + w * 56.0f, sy = WIN_H - 68.0f;
        Rectangle r = {sx, sy, 50.0f, 50.0f};
        if (w < (int)s.wpn_count && s.wpn_id[w] < BT_NWEAPONS) {
            unsigned short wid = s.wpn_id[w];
            int tier = BT_WEAPONS[wid].tier;
            DrawRectangleRounded(r, 0.18f, 6, tier_bg_color(tier, 230));
            draw_icon_fit(get_wpn_icon(a, wid), (Rectangle){sx + 5, sy + 4, 40, 36}, WHITE);
            DrawRectangleRoundedLinesEx(r, 0.18f, 6, 2.0f, tier_border_color(tier));
            if (BT_WEAPONS[wid].family == BTF_WPN_GHOST_SCEPTER_1) {
                int th = tier == 0 ? 20 : (tier == 1 ? 18 : (tier == 2 ? 16 : 12));
                float kf = btf_clampf((float)s.wpn_kills[w] / (float)th, 0.0f, 1.0f);
                DrawRectangle((int)sx + 3, (int)sy + 43, 44, 4, (Color){18, 22, 28, 220});
                DrawRectangle((int)sx + 3, (int)sy + 43, (int)(44 * kf), 4, (Color){95, 248, 208, 255});
            }
        } else {
            DrawRectangleRounded(r, 0.18f, 6, (Color){24, 26, 32, 160});
            DrawRectangleRoundedLinesEx(r, 0.18f, 6, 1.0f, (Color){70, 75, 88, 140});
        }
    }

    /* Human control / speed status pill bottom-center */
    const char* ctrl_msg = (!app.autopilot) ? "MANUAL PLAY — WASD / Arrows to Move"
                         : (app.human_move_hold > 0.0f) ? "HUMAN OVERRIDE (release keys to return to AI)"
                         : "AI AUTOPILOT — Press WASD / Arrows anytime to take over";
    Color ctrl_col = (!app.autopilot || app.human_move_hold > 0.0f) ? (Color){255, 218, 105, 245} : (Color){190, 205, 225, 205};
    draw_txt(a, ctrl_msg, (WIN_W - measure_txt(a, ctrl_msg, 14)) * 0.5f, WIN_H - 26, 14, ctrl_col);

    /* 13. Top-Right AI Brain Dock */
    if (app.show_brain) {
        draw_ai_brain_panel(app, WIN_W - 322, 12, 308, 206);
    }

    /* Run-end summary banner */
    if (app.death_banner_t > 0.0f) {
        Rectangle br = {WIN_W * 0.5f - 230, 118, 460, 74};
        DrawRectangleRounded(br, 0.16f, 8, (Color){22, 14, 20, 235});
        DrawRectangleRoundedLinesEx(br, 0.16f, 8, 2.0f, (Color){245, 95, 105, 240});
        char l1[64], l2[72];
        snprintf(l1, sizeof(l1), "PREVIOUS RUN REACHED WAVE %d", app.last_death_wave);
        snprintf(l2, sizeof(l2), "%d Kills  ·  %.0f Peak Max HP  ·  Level %d",
                 app.last_death_kills, app.last_death_mhp, app.last_death_lvl);
        draw_txt(a, l1, WIN_W * 0.5f - measure_txt(a, l1, 20) * 0.5f, 128, 20, (Color){255, 130, 135, 255});
        draw_txt(a, l2, WIN_W * 0.5f - measure_txt(a, l2, 15) * 0.5f, 156, 15, RAYWHITE);
    }
}

/* ---------------------------------------------------------------------------
 * Rendering & Mouse Hit-Testing: Phases 1 & 2 (Retail Shop / Level-Up / Crate)
 * ------------------------------------------------------------------------- */
static bool draw_ui_btn(const WebAssets& a, Rectangle r, const char* label,
                        Color bg, Color bdr, bool enabled, bool ai_hi, bool* out_clicked) {
    Vector2 mp = GetMousePosition();
    bool hov = enabled && CheckCollisionPointRec(mp, r);
    if (out_clicked) *out_clicked = hov && IsMouseButtonPressed(MOUSE_LEFT_BUTTON);
    Color fill = !enabled ? (Color){36, 38, 44, 180}
               : (hov ? (Color){(unsigned char)std::min(255, bg.r + 28), (unsigned char)std::min(255, bg.g + 28), (unsigned char)std::min(255, bg.b + 28), 255} : bg);
    DrawRectangleRounded(r, 0.22f, 6, fill);
    DrawRectangleRoundedLinesEx(r, 0.22f, 6, ai_hi ? 3.0f : 1.5f,
                                ai_hi ? (Color){255, 224, 92, 255} : (enabled ? bdr : (Color){75, 80, 90, 150}));
    Color tc = enabled ? RAYWHITE : (Color){115, 120, 130, 200};
    draw_txt(a, label, r.x + (r.width - measure_txt(a, label, 15)) * 0.5f, r.y + (r.height - 15) * 0.5f, 15, tc);
    return hov;
}

static int render_interwave_ui(WebApp& app) {
    BtFastState& s = app.s;
    WebAssets& a = app.art;
    const PolicyPred& pr = app.pred;
    int clicked_action = -1;
    int ai_act = pr.flat_action;

    if (a.shop_bg.id > 0) {
        DrawTexturePro(a.shop_bg, (Rectangle){0, 0, (float)a.shop_bg.width, (float)a.shop_bg.height},
                       (Rectangle){0, 0, (float)WIN_W, (float)WIN_H}, (Vector2){0, 0}, 0.0f, (Color){190, 190, 205, 255});
        DrawRectangle(0, 0, WIN_W, WIN_H, (Color){12, 14, 20, 115});
    } else {
        ClearBackground((Color){20, 22, 30, 255});
    }

    /* Top Header Bar */
    DrawRectangle(0, 0, WIN_W, 66, (Color){12, 14, 20, 225});
    DrawLine(0, 66, WIN_W, 66, (Color){80, 92, 115, 180});

    int next_w = s.wave + (s.phase == 1 ? 1 : 0);
    int thr = btf_peek_wave_threat(&s, next_w);
    const char* ttag = (thr == 3) ? " (BOSS WAVE!)" : (thr == 2 ? " (ELITE WAVE!)" : (thr == 1 ? " (HORDE WAVE)" : ""));
    char htitle[80];
    if (s.phase == 1) snprintf(htitle, sizeof(htitle), "SHOP  ·  WAVE %d COMPLETE  ->  NEXT: WAVE %d%s", s.wave, next_w, ttag);
    else if (s.crate_kind != BT_SHOP_NONE)
        snprintf(htitle, sizeof(htitle), s.crate_is_leg ? "LEGENDARY RED ITEM BOX!" : "LOOTED ITEM BOX");
    else snprintf(htitle, sizeof(htitle), "LEVEL UP!  (LEVEL %d)", s.level);
    draw_txt(a, htitle, 22, 12, 23, RAYWHITE);

    float cur_hp = btf_character_currency(&s);
    char cur_line[96];
    snprintf(cur_line, sizeof(cur_line), "Demon Currency: %.0f Spendable Max HP (%.0f Total Max HP)   |   Materials: %.0f",
             cur_hp, std::floor(s.max_hp), std::floor(s.materials));
    draw_txt(a, cur_line, 22, 41, 14.5f, (Color){255, 165, 175, 255});

    /* Top-right Shop Reroll + Go Wave buttons */
    if (s.phase == 1) {
        bool rr_ok = bt_action_legal(&s, BT_ACT_REROLL) != 0;
        char rrl[40];
        if (s.shop_free_rerolls_left > 0) snprintf(rrl, sizeof(rrl), "Reroll (FREE x%d)", s.shop_free_rerolls_left);
        else {
            float rr = btf_ceilf((float)btf_reroll_cost(s.wave, s.paid_rerolls) *
                btf_maxf(0.1f, 1.0f + s.eff_reroll_price_pct * 0.01f));
            snprintf(rrl, sizeof(rrl), "Reroll (-%.0f Mat)", rr);
        }
        bool c_rr = false, c_go = false;
        draw_ui_btn(a, (Rectangle){704, 13, 176, 40}, rrl, (Color){44, 64, 96, 245},
                    (Color){110, 165, 235, 255}, rr_ok, ai_act == BT_ACT_REROLL, &c_rr);
        char gol[36];
        snprintf(gol, sizeof(gol), "GO  ·  WAVE %d  >>", s.wave + 1);
        draw_ui_btn(a, (Rectangle){892, 13, 190, 40}, gol, (Color){38, 124, 68, 245},
                    (Color){115, 242, 150, 255}, true, ai_act == BT_ACT_SKIP, &c_go);
        if (c_rr) clicked_action = BT_ACT_REROLL;
        if (c_go) clicked_action = BT_ACT_SKIP;
    } else if (s.phase == 2 && s.crate_kind == BT_SHOP_NONE) {
        bool rr_ok = bt_action_legal(&s, BT_ACT_REROLL) != 0;
        char rrl[40];
        snprintf(rrl, sizeof(rrl), "Reroll (-%d Mat)", s.lvl_reroll_price);
        bool c_rr = false;
        draw_ui_btn(a, (Rectangle){740, 13, 180, 40}, rrl, (Color){44, 64, 96, 245},
                    (Color){110, 165, 235, 255}, rr_ok, ai_act == BT_ACT_REROLL, &c_rr);
        if (c_rr) clicked_action = BT_ACT_REROLL;
    }

    /* Phase 1: 4 Retail Tier-Colored Shop Offer Cards */
    if (s.phase == 1) {
        for (int i = 0; i < 4; i++) {
            float cx = 20.0f + i * 224.0f, cy = 80.0f, cw = 212.0f, ch = 356.0f;
            Rectangle card = {cx, cy, cw, ch};
            bool live = ((s.shop_available & (1u << i)) != 0) && (s.shop_kind[i] != BT_SHOP_NONE);
            if (!live) {
                DrawRectangleRounded(card, 0.05f, 8, (Color){20, 22, 28, 150});
                DrawRectangleRoundedLinesEx(card, 0.05f, 8, 1.0f, (Color){65, 70, 82, 110});
                draw_txt(a, "SOLD", cx + (cw - measure_txt(a, "SOLD", 18)) * 0.5f, cy + ch * 0.46f, 18, (Color){110, 115, 130, 160});
                continue;
            }

            bool is_wpn = (s.shop_kind[i] == BT_SHOP_WEAPON && s.shop_id[i] < BT_NWEAPONS);
            unsigned short oid = s.shop_id[i];
            int tier = is_wpn ? BT_WEAPONS[oid].tier : BT_ITEMS[oid].tier;
            bool cursed = s.shop_cursed[i] != 0;
            bool locked = s.shop_locked[i] != 0;
            bool ai_card = (ai_act == BT_ACT_BUY0 + i || ai_act == BT_ACT_LOCK0 + i || ai_act == BT_ACT_BAN0 + i);

            DrawRectangleRounded(card, 0.05f, 8, tier_bg_color(tier, 238));
            Color bdr = ai_card ? (Color){255, 224, 92, 255}
                      : (cursed ? (Color){188, 96, 255, 255} : tier_border_color(tier));
            DrawRectangleRoundedLinesEx(card, 0.05f, 8, ai_card ? 3.2f : 2.0f, bdr);

            /* Icon box + Title + Tier subtitle */
            Rectangle ibox = {cx + 12, cy + 12, 62, 62};
            DrawRectangleRounded(ibox, 0.15f, 6, (Color){16, 18, 24, 190});
            Texture2D* ic = is_wpn ? get_wpn_icon(a, oid) : get_item_icon(a, oid);
            draw_icon_fit(ic, (Rectangle){ibox.x + 5, ibox.y + 5, 52, 52}, WHITE);
            if (cursed && a.curse_bdr.id > 0) draw_icon_fit(&a.curse_bdr, ibox, (Color){220, 160, 255, 220});

            char title[44];
            if (is_wpn) prettify_token(BT_WEAPONS[oid].id, title, sizeof(title), tier);
            else prettify_token(BT_ITEMS[oid].name, title, sizeof(title));
            draw_txt(a, title, cx + 82, cy + 15, 15.5f, RAYWHITE);

            static const char* const TNAMES[4] = {"Tier I", "Tier II", "Tier III", "Tier IV"};
            char sub[48];
            snprintf(sub, sizeof(sub), "%s · %s", TNAMES[tier < 4 ? tier : 3], is_wpn ? "Weapon" : "Item");
            draw_txt(a, sub, cx + 82, cy + 37, 12.5f, tier_border_color(tier));

            if (locked) {
                draw_txt(a, "LOCKED", cx + 82, cy + 55, 12.5f, (Color){255, 218, 98, 255});
            } else if (cursed) {
                draw_txt(a, "CURSED", cx + 82, cy + 55, 12.5f, (Color){210, 140, 255, 255});
            } else if (!is_wpn && s.item_owned[oid] > 0) {
                char ow[24];
                snprintf(ow, sizeof(ow), "Owned: x%d", (int)s.item_owned[oid]);
                draw_txt(a, ow, cx + 82, cy + 55, 12.5f, (Color){165, 215, 185, 255});
            }

            /* Stat lines */
            char lines[5][56];
            Color lcols[5];
            int nl = is_wpn ? format_weapon_stat_lines(s, oid, lines, lcols)
                            : format_item_stat_lines(s, oid, lines, lcols);
            float ly = cy + 86.0f;
            for (int l = 0; l < nl; l++) {
                /* Simple word-wrap at ~28 chars if needed */
                if (measure_txt(a, lines[l], 13.0f) > cw - 22.0f && strlen(lines[l]) > 24) {
                    char p1[40] = {}, p2[40] = {};
                    const char* sp = strrchr(lines[l], ' ');
                    if (sp && (sp - lines[l]) > 12) {
                        size_t k = (size_t)(sp - lines[l]);
                        strncpy(p1, lines[l], std::min(k, sizeof(p1) - 1));
                        snprintf(p2, sizeof(p2), "%s", sp + 1);
                        draw_txt(a, p1, cx + 12, ly, 13.0f, lcols[l]); ly += 15.5f;
                        draw_txt(a, p2, cx + 12, ly, 13.0f, lcols[l]); ly += 17.5f;
                        continue;
                    }
                }
                draw_txt(a, lines[l], cx + 12, ly, 13.0f, lcols[l]);
                ly += 18.5f;
            }

            /* Action buttons at bottom of card: BUY + LOCK + BAN */
            bool buy_ok  = bt_action_legal(&s, BT_ACT_BUY0 + i) != 0;
            bool lock_ok = bt_action_legal(&s, BT_ACT_LOCK0 + i) != 0;
            bool ban_ok  = bt_action_legal(&s, BT_ACT_BAN0 + i) != 0;
            char buyl[36];
            snprintf(buyl, sizeof(buyl), "BUY  ·  %.0f Max HP", s.shop_price[i]);
            bool c_buy = false, c_lock = false, c_ban = false;
            draw_ui_btn(a, (Rectangle){cx + 12, cy + ch - 78, cw - 24, 34}, buyl,
                        (Color){156, 38, 52, 245}, (Color){255, 130, 140, 255},
                        buy_ok, ai_act == BT_ACT_BUY0 + i, &c_buy);
            draw_ui_btn(a, (Rectangle){cx + 12, cy + ch - 38, (cw - 30) * 0.5f, 28},
                        locked ? "Locked" : "Lock", (Color){52, 56, 68, 240}, (Color){225, 195, 95, 220},
                        lock_ok, ai_act == BT_ACT_LOCK0 + i, &c_lock);
            char banl[24];
            snprintf(banl, sizeof(banl), "Ban (%d)", (int)s.ban_tokens);
            draw_ui_btn(a, (Rectangle){cx + 18 + (cw - 30) * 0.5f, cy + ch - 38, (cw - 30) * 0.5f, 28},
                        banl, (Color){62, 36, 44, 240}, (Color){235, 110, 120, 220},
                        ban_ok, ai_act == BT_ACT_BAN0 + i, &c_ban);
            if (c_buy)  clicked_action = BT_ACT_BUY0 + i;
            if (c_lock) clicked_action = BT_ACT_LOCK0 + i;
            if (c_ban)  clicked_action = BT_ACT_BAN0 + i;
        }
    } else if (s.phase == 2 && s.crate_kind != BT_SHOP_NONE && s.crate_id < BT_NITEMS) {
        /* Centered Crate Modal */
        unsigned short cid = s.crate_id;
        int tier = BT_ITEMS[cid].tier;
        Rectangle card = {190, 96, 520, 324};
        DrawRectangleRounded(card, 0.05f, 8, tier_bg_color(tier, 244));
        DrawRectangleRoundedLinesEx(card, 0.05f, 8, 2.5f, s.crate_is_leg ? (Color){255, 95, 105, 255} : tier_border_color(tier));

        Texture2D* box_t = s.crate_is_leg ? &a.leg_box : &a.box;
        draw_icon_fit(box_t, (Rectangle){card.x + 22, card.y + 20, 68, 68}, WHITE);
        draw_icon_fit(get_item_icon(a, cid), (Rectangle){card.x + 102, card.y + 20, 68, 68}, WHITE);

        char nm[48];
        prettify_token(BT_ITEMS[cid].name, nm, sizeof(nm));
        draw_txt(a, nm, card.x + 184, card.y + 24, 23, RAYWHITE);
        draw_txt(a, s.crate_is_leg ? "Tier IV · Legendary Boss Drop" : "Looted Item Box",
                 card.x + 184, card.y + 54, 15, tier_border_color(tier));

        char lines[5][56];
        Color lcols[5];
        int nl = format_item_stat_lines(s, cid, lines, lcols);
        for (int l = 0; l < nl; l++) {
            draw_txt(a, lines[l], card.x + 28, card.y + 106 + l * 24, 16, lcols[l]);
        }

        float gold = btf_item_gold_price(&s, s.wave, cid);
        float rec = btf_maxf(1.0f, btf_floorf(gold * (0.25f + s.eff_recycling_pct * 0.01f)));
        char recl[40];
        snprintf(recl, sizeof(recl), "RECYCLE (+%.0f Mat)", rec);
        bool c_tk = false, c_rc = false;
        draw_ui_btn(a, (Rectangle){card.x + 26, card.y + card.height - 58, 224, 42}, "TAKE ITEM",
                    (Color){38, 124, 68, 245}, (Color){115, 242, 150, 255}, true, ai_act == BT_ACT_CRATE_TAKE, &c_tk);
        draw_ui_btn(a, (Rectangle){card.x + 270, card.y + card.height - 58, 224, 42}, recl,
                    (Color){98, 74, 32, 245}, (Color){245, 205, 105, 255}, true, ai_act == BT_ACT_CRATE_RECYCLE, &c_rc);
        if (c_tk) clicked_action = BT_ACT_CRATE_TAKE;
        if (c_rc) clicked_action = BT_ACT_CRATE_RECYCLE;
    } else if (s.phase == 2) {
        /* 4 Tier-Colored Level-Up Stat Upgrade Cards */
        for (int i = 0; i < 4; i++) {
            float cx = 20.0f + i * 224.0f, cy = 92.0f, cw = 212.0f, ch = 310.0f;
            Rectangle card = {cx, cy, cw, ch};
            if (!btf_lvl_offer_present(&s, i)) continue;
            const BtUpgrade& up = BT_UPGRADES[s.lvl_offers[i] - 1];
            int tier = (int)up.tier - 1;
            bool ai_pick = (ai_act == BT_ACT_LVL0 + i);
            DrawRectangleRounded(card, 0.06f, 8, tier_bg_color(tier, 240));
            DrawRectangleRoundedLinesEx(card, 0.06f, 8, ai_pick ? 3.2f : 2.0f,
                                        ai_pick ? (Color){255, 224, 92, 255} : tier_border_color(tier));

            const char* stn = up.stat < BT_NSTATS ? STAT_LABELS[up.stat] : "Upgrade";
            draw_txt(a, stn, cx + 16, cy + 22, 20, RAYWHITE);
            char trl[24];
            snprintf(trl, sizeof(trl), "Tier %d Upgrade", (int)up.tier);
            draw_txt(a, trl, cx + 16, cy + 48, 13.5f, tier_border_color(tier));

            char valb[40];
            snprintf(valb, sizeof(valb), "%+.0f  %s", up.value, stn);
            draw_txt(a, valb, cx + 16, cy + 104, 22, (Color){125, 245, 150, 255});

            if (up.stat < BT_NSTATS) {
                float cur = (up.stat == 0) ? s.max_hp : s.stat_eff[up.stat];
                char prv[48];
                snprintf(prv, sizeof(prv), "Current: %.0f  ->  %.0f", cur, cur + up.value);
                draw_txt(a, prv, cx + 16, cy + 144, 14, (Color){195, 210, 230, 255});
            }

            bool c_lv = false;
            draw_ui_btn(a, (Rectangle){cx + 14, cy + ch - 52, cw - 28, 38}, "SELECT UPGRADE",
                        (Color){42, 112, 76, 245}, (Color){125, 240, 165, 255}, true, ai_pick, &c_lv);
            if (c_lv) clicked_action = BT_ACT_LVL0 + i;
        }
    }

    /* Bottom-Left: Equipped Weapons (clickable Combine/Recycle in Shop) + Owned Items Grid */
    DrawRectangleRounded((Rectangle){20, 448, 884, 256}, 0.04f, 8, (Color){14, 16, 22, 222});
    DrawRectangleRoundedLinesEx((Rectangle){20, 448, 884, 256}, 0.04f, 8, 1.5f, (Color){72, 82, 102, 180});

    char whdr[64];
    snprintf(whdr, sizeof(whdr), "WEAPONS (%d/6) - click in shop to Combine/Recycle", (int)s.wpn_count);
    draw_txt(a, whdr, 34, 456, 15, (Color){220, 228, 242, 255});

    for (int w = 0; w < BT_SLOTS; w++) {
        Rectangle wr = {34.0f + w * 74.0f, 482.0f, 66.0f, 66.0f};
        if (w < (int)s.wpn_count && s.wpn_id[w] < BT_NWEAPONS) {
            unsigned short wid = s.wpn_id[w];
            int tier = BT_WEAPONS[wid].tier;
            bool can_act = (s.phase == 1) && (bt_action_legal(&s, BT_ACT_RECYCLE0 + w) != 0);
            bool can_cmb = btf_weapon_can_combine(&s, w) != 0;
            bool ai_wpn  = (ai_act == BT_ACT_RECYCLE0 + w);
            Vector2 mp = GetMousePosition();
            bool hov = can_act && CheckCollisionPointRec(mp, wr);
            if (hov && IsMouseButtonPressed(MOUSE_LEFT_BUTTON)) clicked_action = BT_ACT_RECYCLE0 + w;

            DrawRectangleRounded(wr, 0.16f, 6, tier_bg_color(tier, 240));
            draw_icon_fit(get_wpn_icon(a, wid), (Rectangle){wr.x + 7, wr.y + 5, 52, 46}, WHITE);
            DrawRectangleRoundedLinesEx(wr, 0.16f, 6, ai_wpn ? 3.2f : 2.0f,
                                        ai_wpn ? (Color){255, 224, 92, 255} : tier_border_color(tier));
            if (can_cmb && can_act) {
                draw_txt(a, "COMB", wr.x + 12, wr.y + 49, 12, (Color){115, 240, 255, 255});
            }
        } else {
            DrawRectangleRounded(wr, 0.16f, 6, (Color){26, 28, 36, 180});
            DrawRectangleRoundedLinesEx(wr, 0.16f, 6, 1.0f, (Color){65, 70, 85, 140});
        }
    }

    /* Owned Items Grid */
    char ihdr[48];
    snprintf(ihdr, sizeof(ihdr), "OWNED ITEMS (%d total)", (int)s.total_items);
    draw_txt(a, ihdr, 34, 560, 15, (Color){220, 228, 242, 255});
    int drawn_it = 0;
    for (int id = 0; id < BT_NITEMS && drawn_it < 32; id++) {
        if (s.item_owned[id] == 0) continue;
        int col = drawn_it % 16;
        int row = drawn_it / 16;
        Rectangle ir = {34.0f + col * 52.5f, 584.0f + row * 54.0f, 46.0f, 46.0f};
        int tier = BT_ITEMS[id].tier;
        DrawRectangleRounded(ir, 0.16f, 6, tier_bg_color(tier, 225));
        draw_icon_fit(get_item_icon(a, (unsigned short)id), (Rectangle){ir.x + 4, ir.y + 4, 38, 38}, WHITE);
        DrawRectangleRoundedLinesEx(ir, 0.16f, 6, 1.4f, tier_border_color(tier));
        if (s.item_owned[id] > 1) {
            char cnt[12];
            snprintf(cnt, sizeof(cnt), "x%d", (int)s.item_owned[id]);
            draw_txt(a, cnt, ir.x + ir.width - measure_txt(a, cnt, 12) - 3, ir.y + 31, 12, (Color){255, 232, 125, 255});
        }
        drawn_it++;
    }

    /* Right Column: AI Brain / Decision Feed + Retail Brotato Character Stats Panel */
    if (app.show_brain) {
        draw_ai_brain_panel(app, 918, 80, 344, 248);
    }

    float sy0 = app.show_brain ? 338.0f : 80.0f;
    float sh0 = WIN_H - sy0 - 16.0f;
    DrawRectangleRounded((Rectangle){918, sy0, 344, sh0}, 0.04f, 8, (Color){14, 16, 22, 228});
    DrawRectangleRoundedLinesEx((Rectangle){918, sy0, 344, sh0}, 0.04f, 8, 1.5f, (Color){78, 88, 110, 185});
    draw_txt(a, "CHARACTER STATS (DEMON)", 932, sy0 + 10, 15.5f, (Color){245, 215, 130, 255});

    static const int SHOW_ST[16] = {0, 1, 17, 2, 4, 3, 5, 7, 15, 9, 18, 10, 12, 16, 6, 13};
    for (int idx = 0; idx < 16; idx++) {
        int st = SHOW_ST[idx];
        float v = (st == 0) ? s.max_hp : s.stat_eff[st];
        int c = idx % 2;
        int r = idx / 2;
        float lx = 932.0f + c * 168.0f;
        float ly = sy0 + 38.0f + r * 26.0f;
        if (ly + 20 > sy0 + sh0) break;
        draw_txt(a, STAT_LABELS[st], lx, ly, 13.5f, (Color){185, 196, 214, 255});
        char vb[20];
        snprintf(vb, sizeof(vb), "%.0f", v);
        Color vc = (v > 0.4f) ? (Color){125, 242, 152, 255}
                 : (v < -0.4f ? (Color){255, 112, 112, 255} : RAYWHITE);
        draw_txt(a, vb, lx + 150.0f - measure_txt(a, vb, 14.5f), ly, 14.5f, vc);
    }

    /* Piercing / Bounce / Gardens footer inside stats box */
    if (sy0 + sh0 >= 700) {
        char ext[64];
        snprintf(ext, sizeof(ext), "Pierce: %d   Bounce: %d   Gardens: %d   Tardigrades: %d",
                 (int)s.eff_pierce, (int)s.eff_bounce, btf_total_gardens(&s), (int)s.tardigrade_count);
        draw_txt(a, ext, 932, sy0 + sh0 - 26, 12.5f, (Color){155, 215, 245, 255});
    }

    return clicked_action;
}

/* ---------------------------------------------------------------------------
 * Frame Loop & Input Handling
 * ------------------------------------------------------------------------- */
static int read_human_move_keys() {
    int dir = 0;
    if (IsKeyDown(KEY_W) || IsKeyDown(KEY_UP))    dir |= 1;
    if (IsKeyDown(KEY_S) || IsKeyDown(KEY_DOWN))  dir |= 2;
    if (IsKeyDown(KEY_A) || IsKeyDown(KEY_LEFT))  dir |= 4;
    if (IsKeyDown(KEY_D) || IsKeyDown(KEY_RIGHT)) dir |= 8;
    switch (dir) {
    case 1:  return 1; /* N */
    case 9:  return 2; /* NE */
    case 8:  return 3; /* E */
    case 10: return 4; /* SE */
    case 2:  return 5; /* S */
    case 6:  return 6; /* SW */
    case 4:  return 7; /* W */
    case 5:  return 8; /* NW */
    default: return -1;
    }
}

static void web_frame() {
    WebApp& app = *g_app;
    float dt = std::min(GetFrameTime(), 0.08f);
    app.anim_clock += dt;

    /* Hotkeys */
    if (IsKeyPressed(KEY_B)) app.show_brain = !app.show_brain;
    if (IsKeyPressed(KEY_C)) app.cam_follow = !app.cam_follow;
    if (IsKeyPressed(KEY_M)) app.autopilot = !app.autopilot;
    if (IsKeyPressed(KEY_SPACE)) app.speed_mode = (app.speed_mode == 0) ? 2 : 0;
    if (IsKeyPressed(KEY_ONE))   start_scenario(app, 1);
    if (IsKeyPressed(KEY_TWO))   start_scenario(app, 11);
    if (IsKeyPressed(KEY_THREE)) start_scenario(app, 20);
    if (IsKeyPressed(KEY_FOUR))  start_scenario(app, 32);
    if (IsKeyPressed(KEY_R) && IsKeyDown(KEY_LEFT_SHIFT)) start_scenario(app, app.current_scenario);

    /* Decay visual timers */
    if (app.death_banner_t > 0.0f) app.death_banner_t = std::max(0.0f, app.death_banner_t - dt);
    for (int i = 0; i < BTF_POOL_ENEMIES; i++)
        if (app.e_hit_flash[i] > 0.0f) app.e_hit_flash[i] = std::max(0.0f, app.e_hit_flash[i] - dt);
    for (int w = 0; w < BT_SLOTS; w++)
        if (app.wpn_recoil[w] > 0.0f) app.wpn_recoil[w] = std::max(0.0f, app.wpn_recoil[w] - dt * 8.5f);
    for (FloatText& ft : app.popups) {
        if (!ft.active) continue;
        ft.age += dt;
        ft.y += ft.vy * dt;
        if (ft.age >= ft.life) ft.active = false;
    }
    for (ShockRing& sr : app.rings) {
        if (!sr.active) continue;
        sr.age += dt;
        if (sr.age >= sr.life) sr.active = false;
    }

    int h_mv = read_human_move_keys();
    if (h_mv >= 1) {
        app.human_move_act = h_mv;
        app.human_move_hold = 0.22f;
    } else if (app.human_move_hold > 0.0f) {
        app.human_move_hold = std::max(0.0f, app.human_move_hold - dt);
        if (app.human_move_hold == 0.0f) app.human_move_act = 0;
    }

    /* Speed multiplier (30 Hz = 1/30s per K=2 combat RL step) */
    static const float SPD_MULT[5]  = {0.0f, 0.5f, 1.0f, 2.0f, 4.0f};
    static const float SHOP_WAIT[5] = {999.0f, 0.85f, 0.46f, 0.22f, 0.05f};
    int sm = app.speed_mode < 0 ? 0 : (app.speed_mode > 4 ? 4 : app.speed_mode);
    float mult = SPD_MULT[sm];

    int clicked_interwave = -1;
    BeginDrawing();
    if (app.s.phase == 0) {
        const float step_dt = 2.0f * BT_DT; /* 30 Hz = 2 physics ticks */
        if (mult > 0.0f) {
            app.sim_accum += dt * mult;
            int guard = 0;
            while (app.sim_accum >= step_dt && app.s.phase == 0 && guard < 8) {
                app.sim_accum -= step_dt;
                guard++;
                bool human_now = (!app.autopilot) || (app.human_move_hold > 0.0f);
                int act = human_now ? (h_mv >= 1 ? h_mv : app.human_move_act) : app.pred.flat_action;
                execute_sim_step(app, act, human_now);
            }
            if (app.s.phase != 0) {
                app.sim_accum = 0.0f;
                app.shop_timer = 0.0f;
            }
        }
        float alpha = (mult > 0.0f) ? btf_clampf(app.sim_accum / (2.0f * BT_DT), 0.0f, 1.0f) : 1.0f;
        if (app.s.phase == 0) render_combat_arena(app, alpha);
        else clicked_interwave = render_interwave_ui(app);
    } else {
        clicked_interwave = render_interwave_ui(app);
        if (clicked_interwave >= 0) {
            app.shop_timer = 0.0f;
            execute_sim_step(app, clicked_interwave, true);
        } else if (app.autopilot && mult > 0.0f) {
            app.shop_timer += dt;
            if (app.shop_timer >= SHOP_WAIT[app.speed_mode]) {
                app.shop_timer = 0.0f;
                execute_sim_step(app, app.pred.flat_action, false);
            }
        }
    }
    EndDrawing();
}

/* ---------------------------------------------------------------------------
 * Exported JS <-> WebAssembly Bridge Controls
 * ------------------------------------------------------------------------- */
extern "C" {
#ifdef __EMSCRIPTEN__
#define WEB_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define WEB_EXPORT
#endif

WEB_EXPORT void btf_web_set_speed(int mode) {
    if (g_app && mode >= 0 && mode <= 4) g_app->speed_mode = mode;
}
WEB_EXPORT void btf_web_jump_wave(int wave) {
    if (g_app) start_scenario(*g_app, wave);
}
WEB_EXPORT void btf_web_set_autopilot(int enabled) {
    if (g_app) g_app->autopilot = (enabled != 0);
}
WEB_EXPORT void btf_web_set_brain(int enabled) {
    if (g_app) g_app->show_brain = (enabled != 0);
}
WEB_EXPORT void btf_web_set_camera(int follow) {
    if (g_app) g_app->cam_follow = (follow != 0);
}
WEB_EXPORT void btf_web_set_argmax(int argmax) {
    if (g_app) {
        g_app->argmax_mode = (argmax != 0);
        evaluate_policy(*g_app);
    }
}
WEB_EXPORT void btf_web_set_mouse_xform(float ox, float oy, float sx, float sy) {
    SetMouseOffset((int)std::round(ox), (int)std::round(oy));
    SetMouseScale(sx, sy);
}
WEB_EXPORT int btf_web_get_status() {
    if (!g_app) return 0;
    return (g_app->speed_mode & 7)
         | ((g_app->autopilot ? 1 : 0) << 3)
         | ((g_app->show_brain ? 1 : 0) << 4)
         | ((g_app->cam_follow ? 1 : 0) << 5)
         | ((g_app->argmax_mode ? 1 : 0) << 6)
         | ((g_app->s.phase & 3) << 7)
         | ((g_app->s.wave & 0xFFFF) << 9);
}
} // extern "C"

int main() {
    SetConfigFlags(FLAG_MSAA_4X_HINT);
    InitWindow(WIN_W, WIN_H, "Brotato RL — Demon Danger-5 Endless (PufferLib 5)");
    SetTargetFPS(60);

    g_app = new WebApp();
    init_assets(g_app->art);
    load_policy_weights(*g_app);
    start_scenario(*g_app, 1);

#ifdef __EMSCRIPTEN__
    emscripten_set_main_loop(web_frame, 0, 1);
#else
    while (!WindowShouldClose()) {
        web_frame();
    }
    CloseWindow();
    delete g_app;
    g_app = nullptr;
#endif
    return 0;
}
