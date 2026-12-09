/* tests/test_brotato_birth_step.cpp
 *
 * Regression for the birth -> first-physics-step ordering of a newborn enemy.
 *
 * Source behaviour that is pinned here:
 *   global/entity_spawner.gd:319-331  on_entity_birth_timeout -> spawn_entity:
 *                                     the enemy node is added from the DEFERRED
 *                                     `call_deferred("birth")` boundary
 *                                     (entities/birth/entity_birth.gd:76), i.e.
 *                                     BETWEEN two Physics2DServer steps, so the
 *                                     newborn is integrated by the very next
 *                                     step -- with a zero commanded velocity,
 *                                     because Godot runs body integration
 *                                     before (and does not visit a just-added
 *                                     node in) that frame's _physics_process.
 *   entities/units/unit/unit.gd:164-212
 *                                     _integrate_forces assigns
 *                                     state.linear_velocity from the velocity
 *                                     cached by the previous _physics_process,
 *                                     so the first live snapshot shows the body
 *                                     after ONE step (wall overlap already
 *                                     solved) and the following snapshot still
 *                                     shows the birth position.
 *   entities/units/unit/unit.gd:149-155 + global/entity_spawner.gd:346-420
 *                                     _integrate_forces_velocity is a NODE
 *                                     member, so a POOLED reuse
 *                                     (entity.respawn()) carries the previous
 *                                     life's last value across the pool: the
 *                                     appearance snapshot still shows the birth
 *                                     position (the body is rebuilt at zero),
 *                                     but the snapshot after it moves by that
 *                                     frozen leftover, not by zero.
 *
 * The reuse case is pinned against the seed-3 capture: a pooled baby_alien
 * appears at (98.639, 789.461) and on the next row is at (98.671, 789.492),
 * i.e. it moves 0.0449 px = 2.696 px/s * 1/60 along its previous life's death
 * drift (0.81x that life's last observed drift step, because the 60-frame
 * window decays the knockback twice more after the row that produced it); a
 * fresh node instead reports its birth position twice and only then chases.
 *
 * Engine numbers measured on the pinned engine (3.7.dev1, 0a9011743) with a
 * SceneTree probe equivalent to tests/brotato_physics_fixture.gd: a
 * MODE_CHARACTER RigidBody2D (CircleShape2D r=22, layer 4 / mask 132, friction
 * 0, custom_integrator, zero gravity/damp) added from a deferred call at the
 * arena's right wall position below, commanded velocity zero, reports
 *   first step  x = 2040.882324   second step x = 2036.507568
 * and the recorded Bull wave-1 trace shows 2040.8832 / 2036.5066 on the matching
 * ticks of its fourth enemy (trace obs are float32: 2040.8823 encodes the same
 * value at the bridge's 6-decimal precision).
 *
 * Build and run:
 *     c++ -O2 -o build/test_brotato_birth_step tests/test_brotato_birth_step.cpp -lm
 *     ./build/test_brotato_birth_step
 *
 * Exit code 0 = all checks passed.
 */

#include "../ocean/brotato/brotato_core.h"

#include <math.h>
#include <stdio.h>

static int g_failures = 0;
static int g_checks = 0;

static void check(int cond, const char* msg) {
    g_checks++;
    if (!cond) { g_failures++; printf("  FAIL: %s\n", msg); }
}

/* Persistent world belongs in static storage, not on the stack. */
static BtState S;

/* ATOL matches tests/brotato_physics_compare.py's body-solver gate: the core is
 * a transcription of the engine solver, not a bit-identical rebuild. */
static const float ATOL = 0.002f;

/* Live-slot set as a bitmask, so a birth's newborn can be told apart from the
 * units a wave-group event spawns in the same frames (section 3 runs past the
 * first group event of the wave). */
#define ALIVE_WORDS ((BT_MAX + 31) / 32)
static void alive_mask(const BtState* s, unsigned int* m) {
    for (int w = 0; w < ALIVE_WORDS; w++) m[w] = 0u;
    for (int i = 0; i < BT_MAX; i++) if (s->ealive[i]) m[i >> 5] |= 1u << (i & 31);
}
/* The slot that is live in `after` but not in `before`, or -1/-2 (none/two). */
static int newly_alive(const unsigned int* before, const unsigned int* after) {
    int found = -1;
    for (int i = 0; i < BT_MAX; i++) {
        unsigned int b = 1u << (i & 31);
        if ((after[i >> 5] & b) && !(before[i >> 5] & b)) {
            if (found >= 0) return -2;
            found = i;
        }
    }
    return found;
}
/* The unit that became live in `after`: the FIRST one spawned, since e_act is
 * the append order (entity_spawner.gd pushes per spawn) and the deferred flush
 * walks the birth list in order -- so a wave-group birth appended after the
 * caller's birth can never be mistaken for it. */
static int newborn_of(const BtState* s, const unsigned int* before, const unsigned int* after) {
    int best = -1;
    for (int i = 0; i < BT_MAX; i++) {
        unsigned int b = 1u << (i & 31);
        if (!((after[i >> 5] & b) && !(before[i >> 5] & b))) continue;
        if (best < 0 || s->e_act[i] < s->e_act[best]) best = i;
    }
    return best;
}

/* A kind whose body circle uses the large radius the wall case needs (the
 * engine fixture above used r = 22). */
static int kind_with_radius(float radius) {
    for (int k = 0; k < BT_NKINDS; k++) {
        if (BT_PHYSICS[bt_geom_index(k)].body_radius == radius) return k;
    }
    return -1;
}

/* The same, restricted to kinds that actually pool: bosses/elites queue_free
 * instead (boss.gd:47,81) and never reuse (bt_enemy_pool_poolable). */
static int poolable_kind_with_radius(float radius) {
    for (int k = 0; k < BT_NKINDS; k++) {
        if (BT_PHYSICS[bt_geom_index(k)].body_radius == radius &&
            bt_enemy_pool_poolable(k)) return k;
    }
    return -1;
}

/* Queue a birth attached during a node walk. SceneTree's copied process group
 * does not visit it until the next walk: first clear that creation hold, then
 * expire its countdown and run the deferred spawn before the physics step.
 * Identify the newborn by the live-set difference, since wave births may
 * coexist with this fixture. */
static int birth_and_activate(BtState* s, int kind, float x, float y) {
    unsigned int before[ALIVE_WORDS], mid[ALIVE_WORDS], after[ALIVE_WORDS];
    s->n_births = 1;
    s->births[0].kind = (unsigned short)kind;
    s->births[0].row = 0;
    s->births[0].neutral = 0;
    s->births[0].is_boss = 0;
    s->births[0].bclass = 0;
    s->births[0].active = 3;
    s->births[0].src = -1;
    s->births[0].charmed_by = -1;
    s->births[0].x = x;
    s->births[0].y = y;
    s->births[0].timer = 0.0f;
    alive_mask(s, before);
    float obs[BT_OBS_SIZE], reward = 0.0f, terminal = 0.0f;
    bt_core_step(s, 0, obs, &reward, &terminal);
    alive_mask(s, mid);
    check(newly_alive(before, mid) == -1,
          "a newly attached birth is not processed in its creation walk");
    bt_core_step(s, 0, obs, &reward, &terminal);
    alive_mask(s, after);
    check(newly_alive(mid, after) >= 0,
          "precondition: the flush adds the newborn to the live set");
    return newborn_of(s, before, after);
}

int main(void) {
    const int kind = kind_with_radius(22.0f);
    check(kind >= 0, "a 22-radius enemy kind exists in the generated tables");
    if (kind < 0) return 1;
    const float r = BT_PHYSICS[bt_geom_index(kind)].body_radius;

    /* ---- 1. newborn overlapping the arena's right wall ---------------- */
    {
        bt_core_init(&S, 1ull, 0, 1, (unsigned short)BT_CHARACTER_BULL,
                     (unsigned short)BT_WEAPON_NONE);
        /* Inside the wall body (inner face x = BT_ARENA_W), the same position
         * the recorded run's fourth wave-1 enemy was born at. */
        const float bx = 2047.131836f, by = 1043.144653f;
        check(BT_ARENA_W - bx < r, "birth position overlaps the arena wall");
        const int slot = birth_and_activate(&S, kind, bx, by);
        check(slot >= 0, "the newborn is live on its appearance frame");
        if (slot < 0) return 1;

        /* The first live snapshot is the post-step position: the overlap is
         * solved by the frame's own bt_phys_step, not one frame later. */
        check(S.ex[slot] < bx - 1.0f,
              "wall overlap is solved on the newborn's own first snapshot");
        check(fabsf(S.ex[slot] - 2040.882324f) < ATOL &&
              fabsf(S.ey[slot] - by) < ATOL,
              "first snapshot matches the engine's first-step position");
        /* The step used a zero commanded velocity (no Unit update yet): the
         * newborn keeps the depenetrated position and no movement input. */
        check(bt_v2lensq(S.phys.bodies[slot].vel) == 0.0f,
              "newborn commanded velocity is still zero after its first step");
        /* bt_core_step bumps `ticks` at the end of the frame, so the frame the
         * newborn appeared in is ticks-1. */
        check(S.e_hold_tick[slot] == S.ticks - 1,
              "the appearance frame's Unit update is held out");

        float obs[BT_OBS_SIZE], reward = 0.0f, terminal = 0.0f;
        bt_core_step(&S, 0, obs, &reward, &terminal);
        check(fabsf(S.ex[slot] - 2036.507568f) < ATOL,
              "second snapshot matches the engine's second-step position");
    }

    /* ---- 2. free space: unchanged appearance and next-tick motion ------ */
    {
        bt_core_init(&S, 1ull, 0, 1, (unsigned short)BT_CHARACTER_BULL,
                     (unsigned short)BT_WEAPON_NONE);
        /* Far from every wall and from the player's arena-centre start, so
         * nothing but the unit's own movement can change the position. */
        const float bx = 1324.0f, by = 968.0f;
        const int slot = birth_and_activate(&S, kind, bx, by);
        check(slot >= 0, "free-space newborn is live on its appearance frame");
        if (slot < 0) return 1;

        check(S.ex[slot] == bx && S.ey[slot] == by,
              "free-space newborn keeps its birth position on its appearance frame");
        check(bt_v2lensq(S.phys.bodies[slot].vel) == 0.0f,
              "free-space newborn has no commanded velocity on that frame");

        float obs[BT_OBS_SIZE], reward = 0.0f, terminal = 0.0f;
        bt_core_step(&S, 0, obs, &reward, &terminal);
        check(S.ex[slot] == bx && S.ey[slot] == by,
              "free-space newborn still has not moved when its first Unit update runs");
        check(bt_v2lensq(S.phys.bodies[slot].vel) > 0.0f,
              "the first Unit update commands a velocity used by the NEXT step");

        bt_core_step(&S, 0, obs, &reward, &terminal);
        check(S.ex[slot] != bx || S.ey[slot] != by,
              "free-space newborn's first movement lands exactly one step later");
    }

    /* ---- 3. a REUSED node carries its previous life's frozen velocity ----- */
    {
        const int pk = bt_enemy_pool_poolable(kind) ? kind : poolable_kind_with_radius(r);
        check(pk >= 0, "a poolable kind exists for the reuse case");
        if (pk < 0) return 1;
        bt_core_init(&S, 1ull, 0, 1, (unsigned short)BT_CHARACTER_BULL,
                     (unsigned short)BT_WEAPON_NONE);
        const float bx = 1324.0f, by = 968.0f;
        const int slot = birth_and_activate(&S, pk, bx, by);
        check(slot >= 0, "pooled case: the first life is live");
        if (slot < 0) return 1;
        const unsigned short inst = S.e_instance[slot];
        check(inst != (unsigned short)BT_POOL_NO_INST, "the first life owns a pool instance");

        /* Kill it with the death knockback (unit.gd:348 floors the RAW hitbox
         * amount at MIN_DEATH_KNOCKBACK_AMOUNT) and let the 1.0 s death clip
         * run: the node drifts on the knockback and free_entity() /
         * add_node_to_pool parks it on the frame the window ends
         * (entity.gd:79-100). */
        BtVec2 dkb = bt_death_knockback(bt_v2(0.0f, 1.0f), 0.0f);
        S.edkbx[slot] = dkb.x;
        S.edkby[slot] = dkb.y;
        bt_mark_enemy_dead(&S, slot, 0);
        float obs[BT_OBS_SIZE], reward = 0.0f, terminal = 0.0f;
        int frames = 0;
        while (S.edying[slot] > 0 && frames < 200) {
            bt_core_step(&S, 0, obs, &reward, &terminal);
            frames++;
        }
        check(frames == 60, "the death clip holds the node for 60 frames (t = 1.0 s)");
        check(S.pool_free_n[pk] == 1, "the parked node is in the kind's free stack");

        /* The frozen leftover is what Unit._integrate_forces_velocity held when
         * the node left the tree: the death drift decayed once per frame, so it
         * is smaller than the seeded knockback but still points along it. */
        const float fx = S.pool_lastvx[inst], fy = S.pool_lastvy[inst];
        check(fx != 0.0f || fy != 0.0f, "the parked instance retains its leftover velocity");
        check(fy > 0.0f && fabsf(fx) < fabsf(fy),
              "the retained velocity points along the death knockback (+y)");
        check(bt_v2lensq(bt_v2(fx, fy)) < bt_v2lensq(dkb),
              "it is the decayed drift, not the raw death knockback");

        /* Respawn: the pool hands the same instance back (a reuse), and the
         * leftover command applies on the step AFTER the appearance frame --
         * exactly where Physics2DServer's integrate_forces reads the member. */
        const float nx = 900.0f, ny = 500.0f;
        const int slot2 = birth_and_activate(&S, pk, nx, ny);
        check(slot2 >= 0, "the reused node is live on its appearance frame");
        if (slot2 < 0) return 1;
        check(S.e_instance[slot2] == inst, "the appearance reuses the parked instance");
        check(S.ex[slot2] == nx && S.ey[slot2] == ny,
              "the reused newborn keeps its birth position on its appearance frame");
        check(S.phys.bodies[slot2].vel.x == fx && S.phys.bodies[slot2].vel.y == fy,
              "the reused newborn commands its previous life's frozen velocity");

        bt_core_step(&S, 0, obs, &reward, &terminal);
        {
            BtVec2 got = bt_v2(S.ex[slot2] - nx, S.ey[slot2] - ny);
            BtVec2 want = bt_v2(fx * BT_DT, fy * BT_DT);
            BtVec2 err = bt_v2sub(got, want);
            check(bt_v2lensq(got) > 0.0f,
                  "the reused newborn moves on the frame after its appearance");
            check(bt_v2lensq(err) < 1e-8f,
                  "the reused newborn's step is its frozen leftover times the step");
        }
        check(bt_v2lensq(S.phys.bodies[slot2].vel) > bt_v2lensq(bt_v2(fx, fy)),
              "its first Unit update then commands the live chase velocity");

        /* With the pool empty the next spawn is fresh again and must NOT inherit
         * the frozen value (a reused instance id is never handed to a fresh
         * node, but the slot state must not leak either). */
        const int slot3 = birth_and_activate(&S, pk, 700.0f, 1200.0f);
        check(slot3 >= 0, "free-pool newborn is live on its appearance frame");
        if (slot3 >= 0) {
            check(S.e_instance[slot3] != inst, "an empty pool produces a fresh instance");
            check(bt_v2lensq(S.phys.bodies[slot3].vel) == 0.0f,
                  "a fresh newborn still commands no velocity on its appearance frame");
        }
    }

    printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) printf("test_brotato_birth_step: OK\n");
    return g_failures ? 1 : 0;
}
