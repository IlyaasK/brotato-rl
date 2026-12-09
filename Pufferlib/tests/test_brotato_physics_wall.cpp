/* Regression for contact-pair A/B roles and the wall body decomposition.
 *
 * BodyPair2DSW::setup (servers/physics_2d/body_pair_2d_sw.cpp:221-265) forms
 * the contact frame in A's local space: `offset_B = B.origin - A.origin`,
 * `ga = local_A`, `gb = local_B + offset_B`.  Roles are fixed when the
 * broadphase creates the pair, so they are contact state, not an implementation
 * detail -- and they are not symmetric in floating point.
 *
 * The expected positions below were measured on the pinned engine (3.7-dev
 * built from tools/godot-src), not copied from this core: a CHARACTER circle
 * (r=22, shape offset (0,-3)) at (2027.7562255859375, 1079.1182861328125)
 * pressed into the right arena wall for three frames and then released.  The
 * engine reports A=STATIC rectangle / B=CHARACTER circle for that pair
 * (instrumented BodyPair2DSW::setup), and reaches x=2023.14880371 at the third
 * frame; the reversed roles reach 2023.14892578, one float ULP later.
 *
 * Build & run (standalone, no raylib):
 *   g++ -std=c++17 -O2 -Wno-narrowing -ffp-contract=off -I. -Iocean/brotato \
 *       tests/test_brotato_physics_wall.cpp -o /tmp/test_brotato_physics_wall \
 *       -lm && /tmp/test_brotato_physics_wall
 */

#include <cstdio>
#include <cstdlib>

#include "../ocean/brotato/brotato_core.h"

static int g_checks = 0;
static int g_failures = 0;

static void check_impl(int ok, const char* expr, int line) {
    g_checks++;
    if (!ok) {
        g_failures++;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr) ? 1 : 0, #expr, __LINE__)

/* Engine-measured, bit-exact: the whole point of the case is the last bits. */
static const float k_engine_x[3] = {2027.319335938f, 2027.013549805f, 2023.148803711f};
static const float k_engine_y[3] = {1079.118286133f, 1079.118286133f, 1078.336791992f};

static BtState g_state;

int main() {
    setbuf(stdout, NULL);
    bt_phys_world_init(&g_state.phys, BT_DT, 8);
    bt_phys_walls(&g_state);

    /* Retail decomposition: the body keeps its origin and the shape centre
     * lives in the child's offset, as MyTileMapLimits does. */
    for (int i = BT_MAX; i < BT_MAX + 4; ++i) {
        CHECK(g_state.phys.bodies[i].mode == BT_PHYS_MODE_STATIC);
        CHECK(g_state.phys.bodies[i].pos.x == 0.0f && g_state.phys.bodies[i].pos.y == 0.0f);
    }
    CHECK(g_state.phys.bodies[BT_MAX + 1].offset.x == BT_ARENA_W + 2.0f * BT_TILE);
    CHECK(g_state.phys.bodies[BT_MAX + 1].offset.y == BT_ARENA_H * 0.5f);

    g_state.phys.bodies[3] = bt_phys_body_circle(bt_v2(2027.7562255859375f, 1079.1182861328125f),
                                                 bt_v2(0.0f, -3.0f), 22.0f, 1.0f,
                                                 BT_LAYER_PLAYER, BT_MASK_PLAYER,
                                                 BT_PHYS_MODE_CHARACTER);

    for (int frame = 0; frame < 3; ++frame) {
        BtPhysicsBody* b = &g_state.phys.bodies[3];
        bt_phys_step(&g_state.phys);
        CHECK(b->pos.x == k_engine_x[frame]);
        CHECK(b->pos.y == k_engine_y[frame]);
        b->vel = frame < 1 ? bt_v2zero() : bt_v2(-219.037018f, -46.8912544f);
    }

    /* The roles themselves: a wall pair must solve with the static body as A. */
    int saw_wall_pair = 0;
    for (int k = 0; k < g_state.phys.active_pair_count; ++k) {
        BtPhysPair* p = &g_state.phys.pairs[g_state.phys.active_pairs[k]];
        if (!p->collided) continue;
        BtPhysicsBody* a;
        BtPhysicsBody* b;
        bt_phys_pair_roles(&g_state.phys, p, &a, &b);
        if (a->mode == BT_PHYS_MODE_STATIC || b->mode == BT_PHYS_MODE_STATIC) {
            CHECK(a->mode == BT_PHYS_MODE_STATIC);
            CHECK(b->mode != BT_PHYS_MODE_STATIC);
            saw_wall_pair = 1;
        }
    }
    CHECK(saw_wall_pair);

    if (g_failures) {
        std::fprintf(stderr, "%d of %d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("%d checks passed\n", g_checks);
    return 0;
}
