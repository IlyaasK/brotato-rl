# Brotato RL migration handoff

## User intent

Train **Demon for Danger-5 endless**, using ArosRising's High Endless guide for strategy and credit assignment. Prioritize Demon/Ghost Scepter and the later Pruner/Potato Thrower/Excalibur/Spicy Sauce build; do not spend effort chasing Bull-only discrepancies. Preserve uncommitted/untracked work and private game assets. The user targets >5M training SPS on the RTX 5070 and roughly 200 KB hot state per environment, but neither target is verified. Correctness takes priority over speed or capacity cuts. Do not claim full-game parity or successful policy transfer without actual evidence.

## Files in this bundle

- `migration/game/brotato_recovered/`: recovered campaign sources.
- `migration/game/brotato_abyss/`: recovered Abyss DLC sources.
- `migration/game/Brotato.pck`, `BrotatoAbyssalTerrors.pck`, `steam_data.json`: copies of the user's game data; keep private.
- `migration/game/external/`: bridge-generated artifacts, offline Steam patch, and historical policy.
- `migration/game/rl_trace.contact161_normal.jsonl` and its metadata/summary: 480-row non-invulnerable game trace from the Mac.
- `migration/checkpoints/`: historical 141-observation Bull checkpoints. They are incompatible with the current 198-observation schema and must not be treated as a current policy.
- `migration/session/`: snapshot of the OMP session JSONL and its child-session/artifact directory. The snapshot was taken during migration preparation, not after it; this handoff records later facts. It may contain private data and raw tool output. Do not publish it or the game files.

The original Mac executables are not bundled. A pinned Linux Godot 3.7-dev1 (`0a9011743`) is now built at `~/tools/bin/godot-3.7-dev1`; GDRE Tools is at `~/tools/gdre_linux/`. `ocean/brotato/bridge/run_game.sh` uses xvfb for the engine's X11/GLX requirement. System Godot 4 is incompatible.

## Current state and evidence

### Current Linux development checkpoint

- **Named and fixed: the real game is not run-to-run deterministic because the physics server reports a step's simultaneous hurtbox/hitbox overlaps in a POINTER-ordered sequence, and that order decides which enemy a one-hit projectile damages.** Measured on the pinned engine (`~/tools/bin/godot-3.7-dev1`) with match41's exact config and its exact pack (`run_game.sh` with `BROTATO_SKIP_STAGE/SKIP_BUILD=1`, char `character_demon`, `weapon_ghost_scepter_1`, D5, seed 1, stream `handoff/stream_dgb_s1_1200.txt`, 1200 ticks, fresh run dir per run): **12 fresh runs of the same binary/pack/config produced 7 distinct traces** (first difference at tick 723 `obs[37]`, 977 `obs[35]`, or 1103 `obs[35]`; e.g. `r1` at 723 vs `r2`, `r2` vs `r3` at 1103). The frozen `run_match41/rl_out/rl_trace.match41.jsonl` is **one sample of that same set, not an old-payload artifact**: it is byte-identical (md5 `618b1921…`) to fresh run `d4`, and `r2`-vs-match41 first differs only at tick 1103. Per-row Math/Utils draw counters (rngdiag engine, `run_diag` recipe) are identical through the divergence tick and first differ one tick *after* it (977 same 18 draws, 978 4-vs-5), so the divergence is not a draw-order shift.
  Ground truth with the new read-only probe (`BROTATO_RL_ENEMY_DIAG`, dumped in `scratch_det2/enemy_diag.*.jsonl[.events]`): at tick 723 exactly three enemies (`@Enemy@735`/27481, `@Enemy@736`/27518, `@Enemy@737`/27555) newly enter the Ghost Scepter projectile's Hitbox (area 27634, from 26829) in one physics step, and the **entered order differs per run** -- `[27481, 27555, 27518]` vs `[27518, 27555, 27481]` -- and the first entry in that order is the one that dies (`d3`: 27481 dead at 723; `d4`/`d5`: 27518 dead at 723). The scene tree, instance ids, positions and hp of every other entity are bit-identical at tick 722, so the divergence is exactly this order.
  Engine source of the order: `unit.gd:610-611` answers every Hurtbox `area_entered` with `call_deferred("hurt_area_entered_deferred", hitbox)`, so resolution order = FIFO of the physics server's emissions; those emissions come from pointer-keyed containers -- `BroadPhase2DHashGrid::_check_motion` (`servers/physics_2d/broad_phase_2d_hash_grid.cpp:84-102`) iterates `Map<Element *, PairData *>` (ordered by the `Element *` heap address) to fire the pair callbacks that queue each `Area2DSW` monitor update, and `Area2DSW::call_queries` (`area_2d_sw.cpp:242-284`) emits one monitor callback per `Map<BodyKey, BodyState>` entry whose `BodyKey` orders by `RID::operator<` = `_data < p_rid._data` (`core/rid.h:66-68`), again a raw address. `ghost_scepter_stats.tres` has `piercing = 0` and `player_projectile.gd:107-113` `stop()`s the projectile on its first hit, so only the first-resolved victim is damaged and the whole run diverges from there.
  Settings that CANNOT fix it (each rejected with evidence): `--fixed-fps 60` already pins the timers -- measured from the same dump, `idle_frames == physics_frames - 1` for all 1200 rows with both counters advancing exactly `+1` per row (one idle frame and one physics step per main-loop iteration), and `main_timer_sync.cpp` `advance_checked` forces `p_idle_step = 1.0/fixed_fps`, so neither an idle-delta override nor `physics_jitter_fix` can change a step; this engine's 2D physics is `thread_model = 1` (Single-Safe, no separate thread; `physics_2d_server_wrap_mt.h:316`) and rendering `threads/thread_model = 1` (recorded by the bridge's new `RLBRIDGE: physics settings` line); and `physics/2d/use_bvh=true`, injected through an `override.cfg` next to the staged pack (`--main-pack` runs load `<pack dir>/override.cfg`, `core/project_settings.cpp:387-395`; verified applied -- the mod printed `use_bvh: true`), **still flips** (4 runs, enter orders `[27483,27520,27557]` / `[27520,27557,27483]` / `[27520,27557,27483]` / `[27520,27483,27557]`, and 3 x 3600-tick runs first differ at 603/726), because the `Area2DSW` Map above is untouched by the broadphase choice.
  Fix (bridge mod; `BROTATO_RL_ORDER_HURTS`, default on, exported by `run_game.sh`): `mod_main.gd` `_install_hurt_order` / `_on_hurt_ordered` / `_flush_hurt_queue` replace each Unit's `Hurtbox.area_entered` scene connection with a queue that defers once per step (at the same message-queue flush the vanilla per-event deferrals used) and resolves that step's events in ascending `(victim instance id, hitbox instance id)` order. Identical call set, call site and deferral point; only the order of *simultaneous* events changes, and a step with one hurt event is untouched. `damage_resolution` in the trace meta and summary records the mode plus `units_taken_over` / `hurts_resolved` counts. Verified: 3 consecutive fresh runs of the match41 config are now **byte-identical for all 1200 ticks** (md5 `e4f0f38c…`, which is also byte-identical to the vanilla-engine runs `r6`/`d2`, so the fix changes no value, only the ordering), and 3 further runs on the rngdiag engine are byte-identical to each other **including every per-row Math/Utils draw counter** (md5 `f209aed6…`). Long-run status: the 1200-tick acceptance is met (6 runs: 3 vanilla + 3 rngdiag, byte-identical as above). The **3600-tick stress config is NOT yet deterministic**: three complete runs of it (`BROTATO_WAVE_SECONDS=60` + `BROTATO_RL_INVULNERABLE=1`, 207/218 hurt events vs 24 in the 1200-tick run) with the fix ON all first differ from each other at the SAME tick **964** (`FL1/FL2`: `obs[45]` -0.016207 vs -0.016206; `FL1/FL3`, `FL2/FL3`: `obs[36]` 0.013897 vs 0.013898 -- ~1e-6 / 0.002 px, a FLOAT-level divergence, not a kill assignment; md5 `6c964a72`/`9741ace9`/`28a9a5fe`). The three-run `BROTATO_RL_ORDER_HURTS=0` control on the same pack first differs at **726** (`obs[37]` 0/1, a discrete kill assignment, md5 `a883439b`/`ec6fc730`/`4fe5c905`), i.e. the landed fix does remove the discrete multi-hurt flips (726 -> 964) but at least one more order-dependent source exists beyond the hurt resolution order, and the >3000-tick oracle claim does NOT hold yet. The capture and the probe for chasing it are in `/home/ilyaas/scratch_det2`: `./run2L.sh <tag>` (fix on) and `./run2L0.sh <tag>` (fix off) with `BROTATO_RL_ENEMY_DIAG` on, plus the pre-fix BVH 3 x 3600-tick set that differed at 603/726 (config is sensitive). The next suspects are the same class of pointer-ordered containers feeding an RNG-indexed pick or a float sum (`entity_spawner.on_group_spawn_timing_reached`'s `Utils.get_rand_element(enemies/…_to_remove_in_priority)`, `weapon.gd` `_targets_in_range` order, `RunData`/`ItemService` Dictionary iteration), which the enemy/event probe does not cover.
  **Second source, localized (not yet fixed).** Re-running the same 3600-tick config with `physics/2d/use_bvh=true` verified active (mod printed `use_bvh: true`) plus the hurt fix still leaves runs distinct (`BV1`/`BV2` at 963, `BV2`/`BV3` at 981), so the residual is NOT the broadphase pair order and NOT the Area2D order. The enemy dump (full precision) localizes it precisely: the first raw difference is at **tick 957** in ONE contact cluster -- `@Enemy@742` y `100.161041` vs `100.161049` (8e-6 px), together with nodes 27551/27125/27880/27199, whose mutual distances are 43.4-43.8 px against a 44 px combined collision radius (`baby_alien.tscn` `Collision` `CircleShape2D radius = 22`), and no other body differs. It is therefore a contact-dependent LAST-BIT effect in the units' physics motion (`unit.gd:135-211` `_physics_process`/`_integrate_forces`: `test_motion` + `velocity.slide(collision_normal)`, or the per-body sequential accumulation over `Body2DSW::contacts`), independent of the broadphase and of the hurt order. 3027 of the 3600 ticks contain an enemy-enemy contact yet the first difference only appears at 957, i.e. the responsible order is usually stable and flips occasionally -- the same rare-flip signature as source 1. Magnitude note for oracle use: ~8e-6 px becomes ~4e-9 in `obs` (divided by 2048), far below the 1e-5 comparison tolerance, so it does not move any *reported* divergence; the >3000-tick byte-identity acceptance is nonetheless still unmet. Experiment result: the same config with `<pack dir>/override.cfg` = `2d/use_bvh=true` + `2d/thread_model=0` (Single-Unsafe, i.e. no `Physics2DServerWrapMT` command queue) + `common/physics_jitter_fix=0.0` -- all three verified applied by the mod's `physics settings` line -- is ALSO still distinct (`/home/ilyaas/scratch_det7`, `T1` vs `T2` at tick 963 `obs[50]` -0.035894 vs -0.035895, the same first event the BVH-only set hit), so the residual survives every launcher-settable engine knob tried (broadphase, thread model, jitter fix) and both bridge orders. The recurring first event at tick 957-963 is therefore a specific contact-dependent integration step whose variation is not produced by any of those orders; the next bounded step is a velocity-level probe (add `mode`, `linear_velocity`, the game's `_integrate_forces_velocity` and `_current_movement` per enemy to `BROTATO_RL_ENEMY_DIAG`, one rebuild, two runs) to see which quantity differs first and thereby name the remaining container in `unit.gd:135-211`'s motion path. **Decision (Main, option (b)): keep the 1200-tick byte-identical oracle and record this residual as a known oracle limit rather than patching the engine.** Rationale, with the container search already done: the residual survives `use_bvh`, `thread_model` 0/1, `physics_jitter_fix` 0/0.5 and both bridge orders, so it is not in any launcher-settable path; a source sweep of the 2D server's pointer-ordered containers leaves nothing per-step in the body-body solver -- `BroadPhase2DHashGrid`'s pointer Maps are bypassed by the BVH, `Body2DSW::constraint_map` / `Area2DSW::constraints` / `Shape2DSW::owners` are joint- and ownership-only (`shape_2d_sw.cpp:39` and `physics_2d_server_sw.cpp:1134` are update/teardown, not per-step), and the contact storage (`Body2DSW::contacts`, a `Vector<Contact>`) is filled in pair order, which the BVH makes deterministic -- so naming the site needs an engine-side contact/velocity dump plus a patched second pinned engine, which is out of budget for a sub-tolerance effect. Keep using the 1200-tick deterministic captures as oracles (6 runs byte-identical, draw counters included); do not claim >3000-tick byte-identity until the velocity probe names and fixes the site.
  **Oracle status for every existing game capture** (match41, the stock-wave 300/480-row traces, `run_diag` traces, and the `v4_demon_*`/`dpfix*` captures): they were recorded with the retail ordering, so each one is a *sample* of a nondeterministic process and is **not** a valid parity oracle for any step where more than one hurt event resolves simultaneously. They remain usable for single-target mechanics, draw inventories up to their first ambiguous step, and as sanity samples. Re-record captures with the fixed bridge before using them as oracles. **Sim side:** `brotato_weapon_projectiles.h` `bt_wproj_detect`/`bt_wproj_enqueue_hit` enqueue in ascending enemy slot index; the game now resolves in ascending *victim instance id*. For a multi-overlap step the two must agree -- if the model needs a different key (e.g. the game's own `entity_spawner.enemies` order), say so and the comparator `_hurt_before` (mod_main.gd) is the one place to change.
- **Named and landed: the body-pair contact cache is solved in the pair's A-LOCAL frame (owner: Tick455; match41's first obs divergence, and the class behind the "not yet fixed" tick-957 contact cluster above).** `BodyPair2DSW::setup` works in a frame where A sits at the origin (`offset_B = B->get_transform().get_origin() - A->get_transform().get_origin()`, `xform_Au` untranslated, `xform_Bu` shifted by A's origin -- `body_pair_2d_sw.cpp:238-252`), so the SAT, the cached `local_A`/`local_B`, `normal = (point_A - point_B).normalized()` and `depth = normal.dot(global_A - global_B)` are all differences of vectors a few tens of px long. `brotato_physics.h` did the identical algebra in WORLD coordinates (positions of hundreds of px), and `normal` is a near-cancelling difference of two points sitting at the combined radius, so it rounds differently in the last bits. Localized on the deterministic match41 reference with the full-precision enemy dump (`scratch_det2/enemy_diag.F1.jsonl`): the first raw difference is **tick 383** (not 455) on the `baby_alien` pair `@Enemy@732`/`@Enemy@733` -- r = 22, `baby_alien.tscn` `CircleShape2D`, body offset (0,-3), centres exactly at the 44 px combined radius from tick 382 -- 1 ulp in x / 2 ulp in y, amplified by a contact that persists to ~tick 458, reaching `atol` at tick 454 `obs[41]` / 455. The fix stores `local_a`/`local_b` in that A-local frame and threads `offset_B` through `bt_phys_pair_add_contact` / `bt_phys_validate_contacts` / `bt_phys_pair_setup`. Verified: ticks 383-411 are now **bit-identical** to the game dump; the match41 replay's first divergence moves **455 `obs[41]` -> 520 `obs[8]`** (materials 31 vs 30, a ~3-tick pickup lag, a different mechanism) with 0 action mismatches; `v5_demon_s1/s2/s3` are unchanged at 1977 `obs[35]` / 1546 `obs[4]` / 1854 `obs[165]`. Regression: `tests/test_brotato_contact_solver.cpp` `[16] test_pair_frame_local` replays the match41 380-383 fixture on two r=22, `offset (0,-3)` bodies and pins the game's own tick-383 positions bit-exactly (it fails on the world-frame arithmetic: B `469.009735` vs the game's `469.009705`). Residual (op named, NOT yet fixed): the pair's **A/B assignment** -- which body is `BodyPair2DSW::A` and therefore which origin the A-local frame uses -- is fixed in the engine by `BroadPhase2DHashGrid`'s move/enter order (`_enter_grid` -> `_pair_attempt`, then the first `_check_motion` on either element fires `pair_callback(A,B)`), not by body index; the port assigns `a = min(body index)`. For match41's `@Enemy@732`/`@Enemy@733` pair the engine's A is `@733`, the port's is `@732`: a 2-body fixture replaying ticks 380-411 (two r=22, `offset (0,-3)` bodies, the recorded per-step velocities) reproduces **both** orders bit-exactly up to tick 410 and at tick 411 gives `@733.x = 411.652435` (port's order) vs **`411.652466` = the game's own value** (swapped order). So the residual 1 ulp is entirely this frame-origin choice. Two blanket rules were tried and REJECTED: "both bodies non-STATIC -> A is the higher index" and "A is the later-created (`BtState.e_object_uid`)" each break tick 383 `obs[45]` (0.315 px), i.e. the engine's order differs per pair and is history-dependent -- the next bounded step is an engine-side dump of `BodyPair2DSW::A`/`B` (or the broadphase `pair_callback` arguments) so the rule can be derived from evidence instead of guessed.
- Contract v4 is **198 observation floats / 31 discrete actions**, with phase-dependent action masks, HP-currency shop, lock/ban, level-up reroll and crate take/recycle. `config/brotato_demon_endless.ini` selects Demon, Ghost Scepter and endless. Historical notes below describe the pre-migration baseline, not current readiness.
- Trace labels now match that contract: `full_v4`, `obs_version=4`. The parser rejects mixed/stale labels and widths instead of silently calling them current. Parent ran seven schema-boundary regressions and a real-engine Demon/Ghost Scepter seed-1 smoke: 300 complete 198-float rows, 31-action bound, first enemy at tick 123, 240 verified movement steps and zero input mismatches. This validates capture/schema publication, not simulator trajectory parity.
- Demon profile and weapon data/formulas have source-backed tests. The real-engine weapon oracle reports 255 matching rows and one non-playable template skip. This is not an end-to-end trajectory parity proof.
- **A player leaving a wall keeps the engine's STEP-1 recovery on that frame (owner: WallRecovery2; the demon1b tick-199 player-position divergence).** `unit.gd:148-154` applies `global_position += result.motion` after EACH `test_motion` call, collided or not, and `Space2DSW::test_body_motion` writes the free-body recovery shift into that motion (`r->motion += body_transform - p_from`, `space_2d_sw.cpp:1207-1211`); `brotato_core.h`'s player block took the raw `motion` in the not-colliding branch and dropped it. A player that has settled against an arena wall INSIDE the 0.08 test-motion margin (`my_tile_map_limits.gd` walls, inner face y=0; rest pose py = 36.066345 = 0.0663 px gap) therefore lost the push-off: measured on `~/brotato_eval/demon1b_full/run_eval1/rl_out/rl_trace.eval1.jsonl` the game moved y **+5.311707** at tick 199 (action 4 off the top wall after ticks 190-198 holding action 1) and the core **+5.303303**. The 0.008404 px then rode the episode. Fixed by taking `res.motion` unconditionally from both calls. `tests/test_brotato_wall_recovery.cpp` (11 checks; fails on the previous code with surplus 1.4e-6 instead of 0.0084) pins the settled rest pose, the zero-motion recovery, the leave frame and the plain frame after it. Replay: first divergence moved **199 -> 223** (`obs[8]` materials 31 vs 30 plus `obs[10]` xp 0.0625 vs 0 -- the game's material+xp pickups at ticks 223 and 235 land in the core at 226 and 240, a pre-existing pickup-timing lag that self-corrects; the same rows are present pre-fix and it is the same class as `norm_ref`'s first divergence), player x/y now agree through **798** (was 199), and the tick-660 one-enemy count difference (game 6 / core 5) is **unchanged**, so that count flip is not this offset; the sim's episode still ends (terminal at 799, hp 10) while the game's continues to 1008. Canonical replays unchanged and with 0 action mismatches: `norm_ref` first divergence still tick **296** `obs[8]`, `match41` still **455** `obs[41]`, `v5_demon_s1` 1977 `obs[35]`, `v5_demon_s2` still **1546** `obs[4]`. The change can only fire on a frame that starts within the 0.08 margin of a wall, and none of those four replays brings the player closer than ~50 px to a wall before its first divergence (demon1b does: 0.0663 px at tick 193). `v5_demon_s2`'s 1546 is a DIFFERENT bug and not a wall separation: wave 6's first movement frame moves the game 7.65 px/frame against the core's 7.50 (a +2% speed stat the game applies at the wave start) with no wall within 700 px, and the core stays 2% slow for the rest of that wave. CPU sweep `BROTATO_TEST_NO_CUDA=1 tests/run_brotato_tests.sh`: **total=74 pass=66 fail=0 build-fail=0 skip=8**, the new `test_brotato_wall_recovery` PASS(11) included.
- Latest isolated CPU suite: **57 pass / 0 fail / 0 build-fail / 11 skip** (CUDA disabled; Metal/live-bridge opt-outs plus display-limited engine tests). A separate persistent-Xvfb run passed player visuals (35 checks), policy export (32), RNG (15) and weapon oracles (17). All four earlier CPU failures are closed; projectile tests pass 165 checks under ASan/UBSan, including 202 historical identities across 192 live slots. New item-modifier paths passed a separate nine-file focused run; these are scoped results, not a whole-game parity claim.
- The tick-125 Demon enemy-speed mismatch is fixed: the spawner drain now consumes its RNG words before deferred birth initialization, matching the game (first enemy speed 262, not 272). The new 19-check enemy-init regression fails against the previous order. **The tick-158 weapon-clock mismatch is fixed and landed too** (the two bullets below): on the immutable 300-row stock-wave capture (compared as `/tmp/norm_ref.jsonl`, i.e. the verified capture with its `obs[67]` enemy count re-normalized to count/100 -- the oracle file itself is untouched) the first remaining mismatch moved from tick 158 `obs[82]` to tick 170 `obs[40]`, with zero action mismatches. `audio_rng=0` and `particles_rng=0` match the bridge's suppressed cosmetic draws; legacy defaults remain 1.
- **The 3-second campaign probes' pre-spawn offset was a missing global draw: the WaveTimer's TickTimer clock tick.** `ui/hud/wave_timer.gd:14-17` starts the `main.tscn:882` TickTimer (no node properties: `wait_time` 1.0, repeating) on the first frame the wave clock reads below 6 s, and `:29-31` plays `SoundManager.play(Utils.get_rand_element(tick_sounds), 0, 0.1, true)` on every timeout. `tick_sounds` is the scene's own one-clip export array (`ui/sounds/clock_tick_01.wav`), so its `Array.pick_random` draw is ONE global word in BOTH audio modes (the bridge's `audio_rng=0` neutralization empties the sound-manager queues/arrays, not scene export arrays). Measured with the rng-diag engine (`BROTATO_ENGINE=$HOME/tools/godot-src-rngdiag/bin/godot.x11.opt.tools.64`, `BROTATO_DIAG_SITES=<file>` for the call-site log, and the per-row `rng_math_draws_step` counters): the game draws exactly one extra `Array.pick_random` at each 1.0 s wave-clock boundary -- ticks 60/120 for `BROTATO_RL_WAVE_SECONDS=3`, tick 240 for `=9` (nothing before the clock drops under 6 s, so a 20 s wave draws none for the first 840 ticks). The core now models `bt_wave_tick_sound`/`bt_wave_tick_timer_step` (`BtState.tick_sound_left`), and its per-tick global draw counts match the game's for ticks 0..178 (probe seed 1) and 0..160 (probe seed 2). Replaying the actual probes: first divergence moved from tick 123 to **tick 179** (`enemies` 0 vs 5) for `rl_trace.v4_demon_probe_s1.jsonl` and to **tick 175** (`obs[82]` weapon cooldown, 8.98e-3) for `...s2`, both 0 action mismatches, both beyond the initial spawn at 123. Regression control: `rl_trace.v4_demon_endless.jsonl` (wave 20, `--start-wave 20`) still first diverges at tick 63, and the 20 s-wave global stream is byte-identical to the pre-fix core for 480 ticks, so a 20 s capture's first spawn (tick 123) cannot move. `tick_sound_left` lands in existing struct padding: every pre-existing field keeps its offset/size and `sizeof(BtState)` is unchanged (1,484,784), so the CUDA state-layout evidence is untouched -- but the `tests/brotato_determinism_hash.cpp` digests DO change for natural-duration runs, because the fix adds real draws (a behavior change, not a re-layout).
- **The `audio_rng=0` sound-PICK model was wrong and is landed.** The bridge's neutralization (`mod_main.gd` `_clear_sound_queues` + `_pin_floating_text`; `rl_inject.gd` has no sound handling at all) empties ONLY `SoundManager.sounds_to_play`, `SoundManager2D.sounds_to_play` and the floating-text manager's four arrays: a weapon's `shooting_sounds`/`custom_hit_sounds` and a unit's hurt sounds are never emptied, and the source evaluates `Utils.get_rand_element(<array>)` BEFORE `SoundManager*.play` (`ranged_weapon_shooting_behavior.gd:10`, `unit.gd:298`, `unit.gd:642`, `player.gd:440`). `bt_weapon_audio_shoot`/`_hit` and the six `bt_combat_audio_*` picks therefore draw in BOTH audio models; only the playback-pitch rand_range (`sound_manager_parent.gd:45`) and the queue admission stay gated. Measured on the stock-wave capture, the game's first cooldown draw sat exactly ONE `Array.pick_random` word after the core's (offset 6 = the core's 51.191212, offset 7 = the game's 46.807313), and keeping the pick makes that capture's `obs[82]` match through every shot. Regression: `tests/test_brotato_audio_rng.cpp` (25 checks, re-pinned to the correct model) plus `tests/test_brotato_weapon_ranged.cpp` test 6b (the shot's spread/pick/projectile/cooldown order).
- **The ranged recoil FREEZE was four frames short.** `RangedWeaponShootingBehavior.shoot()` chains two `recoil_duration` tweens and `weapon.gd:255-256` stops the cooldown while `_is_shooting`; `scene/animation/tween.cpp:752-766` completes a tween on the first idle step whose `elapsed > duration`, accumulated in real_t = **float32** on the pinned build, and the second tween's first step lands one frame after the first tween's last. The freeze is `2k+1` frames with `k = min{ k : float32_sum(k, 1/60) > recoil_duration }` -- NOT `2*ceil(d*60)-1` and NOT a binary64 accumulator (0.05 needs 3 steps, not 4). `bt_ranged_recoil_freeze_frames()` implements it; the shipped Ghost Scepter (d = 0.1) freezes 15 frames (the cooldown resumes 16 frames after the shot), exactly the capture's plateau. Regression: `tests/brotato_weapon_oracle_project/weapon_recoil_oracle.gd` measures the boundary on the pinned engine for twelve recoil_duration values and `weapon_recoil_dump.cpp` dumps the core's, compared by `test_ranged_recoil_freeze_matches_core` in `tests/test_brotato_weapon_godot_oracles.py` (all twelve match: 3,5,5,7,11,15,17,17,19,21,23,27); `tests/test_brotato_weapon_ranged.cpp` test 6 pins the seven shipped values.

- `tests/brotato_core_trace.cpp` previously reset twice without re-seeding when applying recorded wave duration; that harness bug is fixed. Canonical debug `start_wave` must be set before the first wave prologue; it grants no catch-up stats or items.
- Frozen state after compaction/capacity fixes was **1,483,960 bytes (~1.415 MiB)** before the later item-bonus fields. ~200 KB is not achieved. A proposed 192-pair pet pool was withdrawn: valid dense pet clusters exceed it. A measured peak is not a source-proven bound. Include all cold/scratch/rollout storage in residency figures, and fail on implementation overflow rather than silently dropping entities.
- Parallel GPU modules exist for physics/combat/spawn/items/observation plus PCG skip-ahead. **Whole-step CUDA parity and integrated speed remain unverified.** The cooperative scheduler is test-only; production must compile and run the plain one-thread-per-environment kernel. A standalone hardware probe passed 8,388,608 cross-lane checks with bare `__syncwarp`, fence-plus-warp-barrier and CTA barrier, so no warp-barrier publication defect was found. The earlier 32-lane physics fault is still unexplained: a stubbed physics-only reproducer passes, but the full harness has not. Known lane defects remain for pet-world dispatch inside serial spans and multi-warp leader selection; capacity faults must trap before invalid rollouts reach the learner.
- **The BT_MAX/BT_MAX_PROJ per-tick capacity-loop regression is fixed in the physics broadphase, not by lowering caps.** `bt_phys_update_pairs` (the CPU probe's top hot spot: 55.6% of the `-pg` profile at the default caps) walked every body pair of the `body_count = BT_MAX + 4 = 196` table each step, live or not. It now visits only pairs whose two bodies are BOTH active this step or were in the previous `active_pairs` list -- the only source of persistent pair slots, so every other pair is provably a no-op with no slot to release -- and it visits them in the same ascending pair-index order, so the live set, the pool/free-stack state, the pair slots and every trajectory are unchanged. Measured with `tests/brotato_state_size.cpp` run mode (`run 1 <steps>`, identical action stream, 3 reps, min; old caps = `-DBT_MAX=100 -DBT_MAX_PROJ=64 -DBT_MAX_CONS=16 -DBT_MAX_PET=128`): the default-caps/old-caps time ratio was **1.570x / 1.429x / 1.350x** at 8k / 20k / 50k steps before the fix and **1.204x / 1.140x / 1.145x** after (same-build comparison; PerfTrainer measured 1.20x / 1.14x independently on the same instrument). At 8k the two cap sets run a byte-identical trajectory (tick 7994, wave 5, kills 54, ecount 100, 206 live enemy pairs, identical per-run summaries for all three runs), so the residual 1.204x there is pure per-capacity O(n)-per-slot overhead (`body_count` 196 vs 104 in `bt_phys_begin_step`/`integrate_velocities`/the candidate marking/`bt_phys_test_body_motion` plus the `BT_MAX_PROJ` 1024-vs-64 scans) -- the depth-independent O(n^2) pair walk is what the fix removed. Rows past 8k partly mix in a workload difference: at 50k the old-cap build clamps at ecount 100 where the default-cap build reaches ~130. The fix also speeds up the OLD-cap build itself by 0.757x / 0.904x / 0.909x, and absolute default-caps probe time drops 1.70x at 8k and 1.29x at 50k (0.427 s -> 0.248 s, 4.191 s -> 3.230 s). Digests unchanged: `tests/brotato_determinism_hash.cpp` TOTAL `1e361c33a6c7986d`, `tests/brotato_traj_hash.cpp` bull 1500-step `cbbe13f7260663dc` (Bull/Knight/Demon x none/sword/Ghost Scepter at 2000 steps and the whole 72-profile determinism matrix byte-identical), `tests/test_brotato_core.cpp` 631 checks / 0 failures, full CPU sweep green (60 pass / 8 skip, CUDA disabled; the one `test_brotato_recover_game` failure is an artifact of the private work-mirror's parent directory and passes 59/59 in the repo). No `BtState` layout change: nothing was added, so no pre-existing offset moved, `tests/brotato_state_fields.inc` is unchanged and there is no new CUDA/GPU contract. The crit-particle `bt_fx_crit_particles` fix and the GPU shuffle-scan work landed alongside are untouched.
- **A prototype enemy-slot high-water mark (`BtState.e_hwm`, placed in existing padding) measured only 2.3-4.6% and is NOT landed.** It bounded ~30 per-tick enemy scans by "1 + highest live-or-dying slot" (refreshed at the top of `bt_core_step`, raised on activation). It is exact for the simulator but not for callers that fill `ealive`/`edying` directly: the reserve-slot cull count (`tests/test_brotato_rng_jump.cpp`), the boost-zone control (`tests/test_brotato_enemy_curse.cpp`) and the dying-candidate/selection-order cases (`tests/test_brotato_gpu_observe.cpp`) all hand-build state and call the bounded helper directly, and each then silently deviates from pinned source behavior. Five-rep A/B on top of the landed fix: 8k 0.249 -> 0.239 s, 20k 1.116 -> 1.090 s, 50k 3.338 -> 3.186 s. The residual default-caps/old-caps gap is per-capacity O(n)-per-slot overhead at 8k on identical trajectories (1.204x) plus the larger live-entity population at depth (measured +4.0-6.9% enemy-steps at 50k steps) and the un-listed `wproj`/`expl` capacity scans -- not the O(n^2) pair walk, which is what the landed fix removed.
- Reset/init measures **17.0 us per `bt_core_reset`** (~15 calls per 50k-step probe run, under 0.01% of it), so the O(capacity) reset/clear loops were left as they are: bounding them would have to prove per-slot "cleared value equals a full memset" against the whole-state memcmp tests for no measurable gain.
- **State representation compaction (PerfStateShrink):** isolated `sizeof(BtState)` is **1,494,312 -> 1,434,216 bytes** (-60,096, 4.02%); this does **not** reach 200 KB or establish a proportional traffic/SPS improvement. Physics `active_pairs` stores pool slots in `unsigned short` (1536-slot bound, compile-time range guard), saving 6,144 bytes across both worlds without reducing either capacity. Root movement floats/flags remain per pooled instance; boss-state nodes now occupy a separate descriptor-stable bank (79,872 -> 30,530 field bytes including mapping). Source proof: `boss.gd:20-24` creates state movement nodes, `:47-48` forbids respawn and `:81-83` queue_frees; the core recycles a freed boss descriptor before allocating another, so `BT_MAX` banks retain every possible live boss, with a loud defensive overflow. Tests assert every pooled kind has zero state nodes and fill/recycle all banks. Fixed-stride init-value addressing removes 4,612 bytes of redundant offset/stride/used metadata and its dependent lookup read, preserving every binary64 word's original `id*BT_MAX_KIND_INIT_OPS` placement, including previous-wave bits and the loud overflow/scratch path. No capacity, float arithmetic, RNG ordering or per-kind constants changed. The regenerated field table covers all 599 fields. Isolated 20k-step Bull/Knight/Demon trajectories and three-seed campaign/endless/all-item determinism digests match; real-game first divergences remain 432/296/455 with zero action mismatches. Strict CUDA parity and integrated 4096-env GPU training A/B belong to PerfLayout; no GPU speedup is claimed here.
- **Hot physics-cache compaction (PerfStateShrink follow-up):** `BtPhysContact` **76 -> 56 B**, `BtPhysPair` **168 -> 124 B**, each `BtPhysWorld` **319,088 -> 251,460 B**, and isolated `BtState` **1,434,216 -> 1,298,960 B** (-135,256; combined reduction from the earlier 1,494,312 baseline: 195,352 B / 13.07%). Removed write-only cached depth and kept `ra`/`rb` as setup-local float vectors with the exact original operations; the impulse helper already ignored them because all supported bodies have zero angular response (`body_2d_sw.cpp:212-244`). Pair endpoints now use bytes (the source's 196-body bound is compile-time guarded), packed after the contacts; the write-only `used` flag is gone, with live-list/map lifetime tests retained. No body/pair/contact capacity changed. CPU instrumentation over 3 x 20,000 Demon/Ghost Scepter ticks starting at endless wave 40 observed identical 8,234,422 live-pair visits and 6,601,469 active-contact setups before/after. The sampled live-pair-record span is **23,056 -> 17,018 B/env-tick** (-26.2%); eliminated cached field stores represent at least **2,475 source-level bytes/env-tick** on that workload. These are logical footprint/store counts, **not measured GPU DRAM traffic** (cache lines, compiler store elimination, repeated solver accesses and body/map traffic are not represented). Private probe/artifacts: `/home/ilyaas/bt_physics_compact/`. CPU sweep **65 pass / 0 fail / 7 skip**, three-seed 20k campaign/endless/all-item hashes identical (`f5b2b85893560d09`), separate 20k Bull/Knight/Demon trajectories identical, CUDA strict/physics syntax preflights pass. Replays preserve **617/296/455**, zero action mismatches: the baseline moved 432 -> 617 due to WaveStartCooldown's intervening purchase-cooldown fix, not compaction. Regenerating the state field table is byte-identical because existing ranges use `sizeof`. PerfLayout owns integrated strict CUDA/runtime SPS measurement; no GPU speedup is asserted here.
- The trainer alone exceeded 5M SPS on a cheap GPU environment with large minibatches; that does not establish Demon throughput. Include solver scratch, cold pools and rollout/learner buffers when budgeting residency, not just `sizeof(BtState)`.
- Checkpoint files now contain registered tensors packed in registration order without padding. Exporter/native-forward tests cover real trainer-written files. Current default 198/31/256/2 checkpoints are 1,808,384 bytes.
- The real-game evaluation runner is exercised: artifact-driven masks match all 35 held-crate decisions; native/reference forward selected identical actions on 900 observations. A frozen 5,372-decision bot stream replays exactly through the same simulator binary. A matched 1,200-action game run and its frozen simulator produced 14 kills each but materials 27 vs 36. Replaying that same immutable trace on the newer core gives materials 27 vs 30, zero action mismatches, and, after the weapon-clock fixes below, first divergence at tick 326 `obs[36]` (the same small kill-knockback drift, zero action mismatches). Those are different core revisions; the material change is not attributable to the bag-anchor correction.
- Current replay owners: DemonWeaponClock (stock-wave weapon clock -- landed: the `audio_rng=0` sound picks and the ranged recoil freeze) and DemonPrologueFix (short-wave/campaign pre-spawn offset -- landed: the WaveTimer TickTimer clock tick, see above). BridgeGaps owns live capture diagnostics; CudaVerify/GpuIntegrator/PerfGpuKernel own CUDA correctness/integration/measurement. WeaponItemFix landed acquisition-driven scaling and weapon-count bonuses (including Focus/Spider/Jelly/Excalibur), with source-backed consumer tests. State layout is held stable for CUDA evidence: the TickTimer fix adds one field inside existing padding, so no pre-existing offset moved.
- **First kill's death-knockback DIRECTION landed (fixed): the weighted direction samples the LAGGED enemy Node transform.** `unit.gd:281` pairs the attacker's `global_position` with the VICTIM's own `global_position`, and a MODE_CHARACTER enemy's Node transform is one physics step behind the integrated body (`brotato_state.h:749-765`), so at the frame of the hit it still reads the PRE-step position. Every `bt_knockback_direction_weighted` caller (melee, weapon projectiles, pet/turret shots, the charmed contact, item explosions) now passes `s->ehx/s->ehy` for the victim; the player term stays `s->px/s->py` (MODE_KINEMATIC writes it in the same frame). New `[64]` in `tests/test_brotato_core.cpp` pins the SAMPLE, not the formula (the fixture separates the lagged and integrated positions and checks the queued `die()` seed follows the lagged one); the melee knockback fixture now states `ehx/ehy` explicitly and `test_brotato_weapon_melee` (175) / `test_brotato_core` (623) are green. The drift direction on both captures now agrees to <=0.002 deg, and the first divergence moved from tick 170 `obs[40]` to **tick 244 `obs[45]`** (stock, ref -0.033146 vs -0.0331349969, abs_err 1.100e-5) and from tick 326 `obs[36]` to **tick 356 `obs[46]`** (match41, ref 0.019608 vs 0.019597372, abs_err 1.063e-5), 0 action mismatches on both. The leftover ~0.006 deg drift residual on LATER kills was the weapon AIM's sample, and it is landed too: `ranged_weapon_shooting_behavior.gd:18-19` fires at `_parent.rotation`, which `weapon.gd:243-262` computes from `_current_target[0].global_position` -- also one step behind, and `bt_ranged_step` now aims with `s->ehy[tgt]/s->ehx[tgt]` (regression: test 18 in `tests/test_brotato_weapon_ranged.cpp`, whose shared spawn fixture now states `ehx/ehy` explicitly because these module tests drive the module without `bt_core_step`'s refresh). `bt_wproj_knockback` also now stores `unit.gd:333`'s WEIGHTED direction for a POSITIVE amount (it kept the raw hitbox direction before; the melee path already did) -- `tests/test_brotato_weapon_projectiles.cpp` `[9]` was rewritten to that source semantics. Full `tests/test_brotato_*.cpp` sweep on the change: 44/44 pass. Replays on the landed tree: 0 action mismatches on both captures; first divergence is now **tick 278 `obs[82]`** (stock, ref 0.94428 vs cand 1, abs_err 5.572e-2) and **tick 420 `obs[82]`** (match41, ref 0 vs cand 1).
- **Named and landed: the extra 9 global words were a CPUParticles2D restart (the weapon's critical-hit particle).** `obs[82]` is weapon slot 0's `cd` = `clamp(cooldown_left / st.cooldown, 0, 1)` (`brotato_weapon_observe.h:137-148`); the Ghost Scepter fires at ticks 158/220/278 in BOTH captures, and at 278 the sim drew 48.2967 where the game's counter is 44.3812. Re-running the EXACT capture config (seed 1, `character_demon`, `weapon_ghost_scepter_1`, endless, `wave_seconds -1`, `audio_rng 0`, 300 ticks) through the rng-diag engine with `BROTATO_DIAG_SITES` reproduced the published trace **byte-for-byte** and gave per-row `rng_math_draws_step`; the game consumed **9 more global words at tick 222** than the core (31 vs 22), and all 9 come from address-resolved `CPUParticles2D::_particles_process` sites (`scene/2d/cpu_particles_2d.cpp:864,866,867,868,869,872,877,879,890`) that appear at NO other tick in the run. That is exactly one particle restart of `particles/critical_particles.tscn` (amount 1, `one_shot`, explosiveness 1.0, POINT shape), played by `EffectsManager._on_weapon_did_crit` (`effects_manager.gd:42-58`) for a crit (or one-shot) hit whose Hitbox carries a `from` (`unit.gd:312-315`, wired per Unit at `main.gd:905`). It is NOT sound/sFX: the blood hit particles and the gold pickup ARE suppressed by the bridge's `visual_effects=false`, while this play is ungated and its CPUParticles2D is a runtime pool instance, so the bridge's particle suppression never clears it. Landed: `bt_fx_crit_particles` (`brotato_item_explosions.h`, nine draws with the per-site citation) called from the shared hit primitive on `is_crit && has_from`, with regression `[65]` in `tests/test_brotato_core.cpp` pinning the 9-word delta and both gates. The manager's other ungated plays (`on_enemy_healed`, `on_unit_stats_boost`, `on_enemy_speed_removed`, `on_one_shot`) are the same class and are still unmodelled -- none fires in the two captures. Per-tick global draw counts now match the game at tick 222. New first divergence: stock-wave **tick 279 `enemies` (ref 2 vs cand 3 -- the sim's kill lands one tick later)**, match41 unchanged at 420 `obs[82]` (no crit before then); 0 action mismatches on both.
- **The "core draws one EXTRA word at ticks 61/241" reading was a MEASUREMENT artifact, not a model gap.** My draw counter summed both core RNG streams (`s->rng` + `s->utils_rng`) while the trace separates them (`rng_math_draws_step` = engine global Math, `rng_utils_draws_step` = `Utils._rng`). Counting them separately on the stock capture: the game's utils steps are 772 at tick 0 (boot), then 1 at **tick 61** and 1 at **tick 241** -- and the core draws exactly those same two utils words there; its Math per-tick counts then match the game's EXACTLY for the whole run except tick 0 (boot accounting: the core's prologue draws happen before tick 0) and two attribution shifts below. Totals agree: Math 543 (526 after the boot) = core 526; utils 774 (2 after the boot) = core 2. So nothing to fix at 61/241 and `bt_spawn_poll`/`bt_birth_flush` ordering is not implicated (the game's tick-60 group is 3 words and the core draws the same 3 words; the earlier "t60=3 + t61=37 vs 38" reading came from the same mixed counter).
- **FIXED and landed: the deferred projectile-hit queue (owner: projectile-hit timing).** The required fix from the previous revision of this bullet is in `brotato_weapon_projectiles.h` + `brotato_weapon_projectile_types.h` (`BtHitQueue`, `BT_HITQ_CAP`, the `BT_CAP_HITQ` capacity row): `bt_wproj_spawn` now pairs the shot's hitbox with its Hurtbox targets on the SPAWN frame, at the SPAWN position (the enable flush already happened for that frame's `step`; a nested `projectiles_on_hit` child spawned by the deferred hurt sets its `ignored_objects` from its spawner BEFORE its first detection pass and is queued with `armed = 0`, so it pairs at its spawn position but does not move until the next frame), and the pair's consequences -- `bt_enemy_fly_react`'s roll, the crit roll, the damage, `die()`, the `on_hit` children, the pierce/bounce/stop branch -- run one frame later, in the next projectile phase's flush (`bt_wproj_apply_hit`, the `epend`-style pending record this bullet asked for). The drain re-validates every entry against the shot's `owner_uid` and the target's `bt_wproj_eid`, skips a hitbox `stop()` already deactivated, and keeps entries appended during the flush (a child's own pairs) for the next frame. `bt_wproj_detect` refuses to pair a DISABLED hitbox, so a delayed shot (`DelayedPlayerProjectile.delay`) and a stopped one stay silent. **MEASURED: the stock capture's first divergence moves from tick 279 `enemies` (2-vs-3) to tick 296 `obs[8]` (0.31 vs 0.299999982), 0 action mismatches; match41 is unchanged (tick 455 `obs[41]`, identical candidate value), so the attribution-shift divergence the previous bullet described is closed.** `tests/test_brotato_weapon_projectiles.cpp` re-encodes the timing (spawn-frame pairing, one-frame-deferred consequences) and adds regressions for the spawn-frame hit, a moving hit, a pierce shot framing several hurtboxes in one frame, and the fail-closed queue bound (227 checks). **Capacity/layout (for the CUDA/Metal backends): `sizeof(BtState)` 1,484,784 -> 1,487,864 (+3,080 B: `BtHitQueue` = 3,076 B, its `n` is 16-bit because `BT_HITQ_CAP = 256` no longer fits a byte); `BT_HITQ_CAP` is sized from the DEEP peak-occupancy probe's new `hitq_peak` metric (13 runs incl. the waves 40/50/60 endless entries peak at 60 pairs in one frame) with >4x headroom, and `tests/brotato_state_fields.inc` was regenerated (581 fields).** CROSS-CUTTING: the new `X(HITQ, ...)` row takes `BT_CAP_NCLASSES` from 38 to 39 and shifts every class after `WPROJ_POOL` by one (`BT_CAP_WPROJ_SET` 36 -> 37, `BT_CAP_EXPL_SET` 37 -> 38); the new `BT_CAP_HITQ` itself is class 23, i.e. below the 32-bit boundary, so the GPU latch's high-half packing (CudaBoundaryReview's F1) is not made worse by HITQ directly, but the two per-live-entity classes it displaced stay above 32 and the widened class set makes that trap's blast radius one class larger. NOTE for the enemy-projectile path: `enemy_projectile.gd` extends `Projectile` (same `Hitbox.enable()`/`set_deferred` machinery) and the player's Hurtbox runs the same `unit.gd:610-611` deferred handler, so the `pr*` pool's player damage is deferred in the source too. **LANDED (same ticket, second landing): the `pr*` -> player hit is now the queue's `np`/`pa[]` half** (`bt_player_hitq_enqueue` from `bt_eproj_phase`, drained by `bt_player_hitq_apply` in `bt_player_hurt_flush`, i.e. at the SAME flush position the contact hit uses -- BT_CONTACT_APPLY_PHASE's default body is now that flush, and `btf_combat_phase_player_contact` in brotato_gpu_combat.cuh calls it too). The pair's frame neither damages the player nor stops the shot; every shot that reports the player is queued (no one-hit-per-frame gate: the source runs one deferred handler per reported pair, and the iframe guard inside `bt_player_damage` turns the later ones away); the shot stops when its own hit resolves, damage dealt or not (`enemy_projectile.gd:12-13`); the guard is `hitbox.active` == `pralive` (a slot the pool already reused is that same node in the source, so the handler reads the live slot -- hence no identity token on this half); over capacity the pair drops and the same BT_CAP_HITQ latches. Measured: **stock first divergence 296 `obs[8]` and match41 455 `obs[41]` both UNCHANGED, 0 action mismatches on either; full CPU sweep 70 total / 63 pass / 0 fail / 0 build-fail / 7 skip; new `tests/test_brotato_enemy_projectiles.cpp` 49 checks** (spawn-frame report + next-frame hit, moving hit, three shots in one frame matching a direct `bt_player_damage` sequence with the iframe gate, dodge/armor/lethal ordering identical incl. the RNG state, and the fail-closed 256 bound). Layout: `BtHitQueue` gained `np` + `pa[BT_HITQ_CAP]`, so `sizeof(BtState)` 1,487,864 -> 1,488,376 (+512); `tests/brotato_state_fields.inc` needs no regeneration. **NOT covered by the replays:** neither capture has an enemy shot hit the player before its first divergence, so the new branch is proven by the unit regressions, not by a capture. A deep-endless ROLLOUT that exercises it is NOT reachable from `tests/brotato_core_trace.cpp`: the bare core never advances the wave clock (that is the env's job), so a 20 000-tick Demon rollout stays on wave 1, where every one of its 5281 player hits goes through the CONTACT path and zero through the projectile path (measured with an instrumented scratch build). A run that kills the Demon with enemy SHOTS therefore needs the env/bridge wave advance (same-file follow-up: `brotato.h`/the bridge harness), or a wave whose enemies shoot in wave 1. **PREVIOUS REVISION of this bullet (kept for the mechanism):** The real remaining divergence was a one-tick ATTRIBUTION shift of an identical word block: the game's tick 279 is 21 Math words, the core drew the game's first 18 at tick 280 (`bt_wproj_step`/`bt_credit_kill`/`bt_drain_kill_q`/`bt_item_expl_tick_cand` sites) and 3 other words at 279, so the kill landed one tick late, and a second 1-word shift sat at 296 -> 299. Mechanism (pinned engine sources): `main/main.cpp:2391-2406` runs, per frame, `Physics2DServer::sync() -> flush_queries() -> main_loop->iteration()` (the `_physics_process` pass) `-> message_queue->flush() -> Physics2DServer::step() -> end_sync() -> step() -> message_queue->flush()`; `MessageQueue::flush()` keeps draining calls queued DURING the flush, so a `set_deferred` issued inside a flush lands in the SAME flush, i.e. `Hitbox.enable()` (`overlap/hitbox.gd:105-106`) is already ACTIVE for the spawn frame's `step()` with the shot at its SPAWN position (its first `_physics_process` move is the next frame, `projectile.gd:34`), while the node added at that flush gets no `_physics_process` that frame (`SceneTree::_notify_group_pause` iterates a COPY of the group, `scene/main/scene_tree.cpp:1164-1186`). The enemy's Hurtbox is an Area2D under a MODE_CHARACTER body, so `step(t)` tests it at the PRE-step Node transform (`ex/ey(t-1)`, `brotato_state.h:749-765`), and the pair reported at the next frame's `flush_queries` makes the victim's deferred handler (`unit.gd:610-611`) run at THAT frame's message flush, so the crit roll, the damage and the deferred `die()` all land ONE FRAME AFTER the pair.
- **Named and landed: the tick-420 `obs[82]` mismatch was the ranged weapon firing 2 ticks early — the target sample and the fire-band narrowing.** `obs[82]` is weapon slot 0's `cd`; the core fired the Ghost Scepter at tick **420** while the game fired at **422** (game cd 0 -> 0.95668 at 422). match41 re-run on the rngdiag engine with its exact config and stream (seed 1, `character_demon`, `weapon_ghost_scepter_1`, D5, campaign, `audio_rng 0`, `particles_rng 0`, the 1200-id `stream_dgb_s1_1200.txt`, `BROTATO_DIAG_SITES`): per-tick Math counts are identical for ticks **1..419**, the first mismatch is tick 420 (game 4, core 14 — the shot's 10-word block pulled 2 ticks early; the per-step Utils counts match through 599). Two source defects in `brotato_weapon_ranged.h`: (1) `bt_ranged_pick_target` measured `s->ex/s->ey` (this step's integrated body) while `weapon.gd:248` measures `target.global_position`, the NODE transform one physics step behind the body (`brotato_state.h:749-765`) — exactly like the aim angle already fixed; (2) the band gate compared the raw float `tdist` while `weapon.gd:281` calls `Utils.is_between(number: int, min_value: int, max_value: int)` (`utils.gd:298`), which NARROWS the float toward zero — verified on the pinned 3.7-dev1 engine (`is_between(350.639496,0,350) == true`, `(351.4) == false`). With `ehx/ehy` PLUS an int cast the lagged distances cross the `max_range+50` band on the game's own ticks (350.639 at 316 -> fires; 353.777 / 352.192 at 420/421 -> no; 345.046 at 422 -> fires). Landed `ocean/brotato/brotato_weapon_ranged.h`; `tests/test_brotato_weapon_ranged.cpp` gains section 19 (2 failures against the previous code, 0 after); `tests/test_brotato_player_weapon_effects.cpp`'s `place_enemy` fixture now sets `ehx/ehy` (it drives `bt_ranged_step` directly, like `spawn_at` in the ranged test). Measured on the landed tree (on top of DeferredHitLand's queue): match41 first divergence **420 `obs[82]` -> 455 `obs[41]`** (a pre-existing ~1.4e-5 float drift, identical in a queue-only build), first per-tick Math-count mismatch **420 -> 520**, stock capture **296 unchanged** (identical to the queue-only build), **0** action mismatches, full CPU suite **61 pass / 0 fail / 0 build-fail**. The melee path (`bt_melee_pick_target`, its aim in `bt_melee_begin_swing` and its `in_range` gate) still reads the body sample and the float compare — the same defect, not on the Demon path.
- **Measured attribution of the remaining per-tick Math/Utils count shifts (A/B on the landed tree; Match41Tick420).** Arm **A** = landed (DeferredHitLand's wproj + pr halves + the ranged fix); arm **B** = pre-queue `ocean/brotato` (the `wip_t420/.base` snapshot, before the first queue landing) + the ranged fix; both replayed over the same tick/action stream and compared **per-tick Math and Utils COUNTS** (the columns the diag trace carries) against `run_diag/rl_out/rl_trace.t420.jsonl`. Artifacts `t420_landed_draws.jsonl` (A) / `t420_preq_draws.jsonl` (B), comparator `cmp.py`. This is the measurement a trace-value comparison cannot make. Result: (1) **Math** mismatch ticks A 73 / B 84 and the SETS DIFFER — B-only: 483, 484, 525, 544, 545, 603, 604, 639, 665, 666, 723, 724, 764, 787, 1034, 1081, 1092, 1094, 1147, 1166, so the wproj half is a LIVE and partially effective candidate: it clears **483/484** (the 18-word "kill lands one tick late" block, matching the stock `enemies` 279 -> 296 measurement) and relocates others; A-only: 523, 638, 759, 788, 913, 914, 992, 1033, 1099, 1100, 1171 — the residual to check against the wproj half's own draw sites. (2) **Utils** mismatch ticks are IDENTICAL in both arms — exactly 600/601, 780/781, 960/961, 1140/1141 — so the four 1-tick Utils shifts are a THIRD mechanism, excluded for BOTH the hit queue and the ranged fix; the 180-tick (3 s) spacing is the lead, not the hit queue. (3) `(tick 520, game 1 word, core 0)` is present in BOTH arms, so it is upstream of both landings; the missing word is one game global `Array::shuffle` (2-element) draw, only its re-supply tick moves (A 523, B 525), and `bt_buffer_boost` never runs in this run (wave-1 D5 spawns only kind 24), so its GDScript caller still needs the diag-engine stack attribution. Note the reference comparison did NOT move in either arm (match41 **455 `obs[41]`**, stock **296 `obs[8]`**, 0 action mismatches), i.e. the queue moves the sim's values without moving the first reference divergence.
- **Resolution of the pre/post-723 capture-validity question (GameDeterminism), and what of the 455 record stands.** The pre-fix game trace's run-to-run divergence is ONE explained class: `unit.gd:610-611` defers each Hurtbox `area_entered` damage, so a step's simultaneous hurt events resolve in the physics server's FIFO emission order, which is pointer-ordered (`broad_phase_2d_hash_grid.cpp:84-102`, `area_2d_sw.cpp:242-284` via `RID::operator<`); at **tick 723** three enemies newly enter the projectile Hitbox in one step, the enter order flips run to run, and with `ghost_scepter_stats.tres` piercing 0 + `player_projectile.gd:107-113 stop()` the first one dies -- everything at 722 is bit-identical. Not a draw-order shift: the per-row Math/Utils counters are equal THROUGH the divergence tick and first differ one tick later. Fixed on the game side (`BROTATO_RL_ORDER_HURTS`, default on, exported by `run_game.sh`) by resolving each step's hurt events in ascending **(victim instance id, hitbox instance id)**; 3 fresh match41-config runs are byte-identical over 1200 ticks (md5 `e4f0f38c...`) and equal to vanilla runs r6/d2, so the fix changes no value; ids, node names, sibling indices, positions and hp are bit-identical across boots for a fixed config, so the key is portable. **STANDS (all measured below the first ambiguous step):** the ranged 420 -> **455 `obs[41]`** result, the first Math-count mismatch at **520**, and the Utils shift at **600/601**. **WITHDRAWN:** the "Utils shift every 180 ticks" pattern (780/781, 960/961, 1140/1141) -- only 600/601 is inside the window -- and every Math/A-B tick at or after 723, which must be re-derived. **NEW INTERFACE ITEM (owner: the hit queue):** the CORE resolves simultaneous hurt events in ascending **SLOT** index (`bt_wproj_detect` scans slots ascending, `bt_wproj_enqueue_hit` appends in scan order) while the fixed GAME canonicalizes on ascending victim **INSTANCE ID**; slot index is an allocator artifact (a pooled respawn keeps its identity but can land in a lower slot), so the two orders can differ at the first step with 2+ simultaneous hurt events (tick 723 here) even though they agree before it. Recommended convergence: sort the enqueue by ascending `bt_wproj_eid`. NOT landed. **Oracle:** a clean deterministic match41-config capture is being published at `/home/ilyaas/brotato_eval/run_match41_det/rl_trace.match41det.jsonl`; re-verify the 420/455/520 work against it (the pre-fix captures are single samples and are not oracles past their first ambiguous step).
- Parent found and DemonReplay corrected a CUDA initialization argument-order mismatch: the kernel accepted `audio_rng, start_wave`, while its launch passed `start_wave, audio_rng`. CudaVerify must exercise non-default values through the actual create path. Duplicate physics-backend wrappers also blocked CUDA compilation at this checkpoint.
- Capacity checks must survive same-tick entity removal and episode auto-reset. A post-step scan of only live entities is insufficient; StateCompact owns sticky-loss enforcement. Do not call fixed bounds exact for arbitrarily high endless waves.
- Keep canonical baseline captures ungranted (one Ghost Scepter). Granted/stress captures need unique names and matching replay setup; validate JSON and metadata before publishing a capture atomically.
- Capture validation reads the new `.capture.<pid>` path, not a stale canonical trace. Runtime `SCRIPT ERROR` prevents publication; arrays are staged with the capture and published only after all gates pass. Parent injected a post-run error after a real 300-tick engine run: exit 3, canonical trace **and arrays** hashes unchanged. This is publication fault-injection evidence, not a gameplay error reproduction.
- **Named and landed: the charging behaviour's attack clock is a FRAME clock (owner: ChargePrepTiming; the deep-start captures' tick-185 `obs[35]` hold).** Both deep-start captures (`~/brotato_run/rl_out/rl_trace.v4_demon_deepstart.seed1.jsonl` and `~/brotato_run_dsfix/rl_out/rl_trace.auto1.jsonl`) held the wave-20 `predator` (kind 65) one physics frame EARLIER in the game than in the core. `charging_attack_behavior.gd:63-67` does `_current_cd = max(_current_cd - 60 * delta, 0)` with the counter in FRAMES from `get_cd()` (module `cooldown`/`max_cd_randomization`), so a 120-frame cooldown expires on frame 120; the animation's t=0 method then runs `start_shoot()` (`_can_move = false`, mass x5) at that same frame's deferred flush, i.e. the NEXT frame's movement input is zero and the enemy's last step is the frame after the trigger. The core held that clock as SECONDS (`eatk = frames/60`, decremented by `BT_DT`): the float32 accumulator's rounding residue stays POSITIVE, so the 120-frame cooldown left `+1.233e-6 s` after its 120th decrement and the game's `max(...,0)` counter landed on 0 one frame earlier -- the core took one extra 5 px step (game holds at x 1529.5636, the core stepped to 1526.4060). `eatk` now counts frames (all arms: initial cd, cooldowns, the `shoot_at_f - 0.5` animation keys, `get_cd() + charge_duration * 60`, `LARGE_NUMBER`, and `brotato_enemy_init.h`'s `BT_INITDEST_ATK_CD` value is no longer `/60`), and the charge dash clock (`echarge`) is `bt_timer_frames(charge_duration)` FRAMES -- the `_unlock_move_timer`'s own countdown, so the charger's 0.75 s is 45 frames, not the 46 the seconds accumulator held. Regressions: `[27]` in `tests/test_brotato_enemy_motion.cpp` (lock frame == `cooldown_f` after the arm, the cached step then the hold, `shoot` key at `+shoot_at_f`, unlock at `+bt_timer_frames(charge_duration)`, plus the charger's 45-frame dash) and its merge-gate mirror `[68]` in `tests/test_brotato_core.cpp`; the same checks fail on the previous seconds clock (7 and 4 checks). Measured on the landed tree (`replay_cpu.py <trace> --audio-rng 0 --particles-rng 0`): deepstart.seed1 185 -> **277**, dsfix.auto1 185 -> **238**, everything else unchanged (stock `/tmp/norm_ref.jsonl` 296, match41 455, `v4_demon_s1/s2/s3` + `probe_s1/s2` 300, `v4_demon_deepstart` 63, `v4_demon_endless` 239, `v4_check` 125), zero action mismatches, full CPU sweep 65 pass / 0 fail / 7 skip. **Next divergence, first measured (not the charge clock):** tick 277 `obs[35]` -- the reference's `enemy_nodes` drops 7 -> 6 because the game frees its frozen 41-damage predator node at (1440.01,974.95) with FULL hp and no death window, while the core keeps all seven until its `BT_POOL_DEATH_FRAMES` run from the tick-239 wave-end clean-up ends at ~300 (positions agree to <0.02 px until then); the 4 s-wave captures after the same clean-up show the same class as a sub-pixel drift (`dsfix.auto1`'s 238 `obs[41]` is the first tolerance crossing, growing to a real difference by 260).

- **Fixed in the BRIDGE (recapture required to see it): obs[165..168] lock flags must be DURABLE in every phase (owner: PriceFreeze; v5_demon_s3 row 1854).** `rl_obs.gd` emitted a slot's lock flag only when a LIVE offer matched a `RunData` lock entry by my_id, so the GO frame (scene swapped, offers cleared, `current_wave` already advanced) reported 0 for every slot while `RunData.locked_shop_items` still held the lock -- and the core's durable `shop_locked[]` read 1. The observer now keeps the entry's own flag for a slot with no live offer (the records occupy the leading slots in push_back order: base_shop.gd:360-380 fill_shop_items starts from `player_locked_items`, cleared only on the next shop entry, base_shop.gd:110-120). Landed with the patch_manifest hash; the in-shop rows are unchanged (the live-offer match still rules them), so every existing capture keeps its old 0 on those rows -- **only a recapture confirms the fix**, and `tests/test_brotato_live_bridge.py::test_durable_lock_flag_survives_the_go_transition` is that recapture (engine lane).
	  MANIFEST HYGIENE (blocking `build_mod_pck.py verify`/the pack build's check): after concurrent mod landings several payload hashes are stale -- rl_cfg.gd and rl_policy.gd were refreshed by this ticket, at least one more is still stale; owners must refresh theirs (`--refresh-hashes`) or every verified build refuses.

- **Localized (NOT fixed): v5_demon_s1's tick-1977 spawn position is a GDScript GLOBAL-RANDOM draw deficit.** Faithful rng-diag re-run (recipe above) of the v5 s1 config to 1990 ticks, per-row `rng_math_draws_step` vs the core's per-tick counter (probe7-style state diff): the game draws **+12 at tick 1913, +3 at 1914, +6 at 1973, +11 at 1987** where the core draws 0 -- 15 words of drift by the 1977 spawn, whose position then differs (obs[35]/obs[36]). The return address resolves to `GDScriptFunctions::call` (modules/gdscript/gdscript_functions.cpp:440) = a SCRIPT calling the global random builtins (`randf`/`rand_range`/`randi`); the sibling address `Array::shuffle` (core/array.cpp:347) is the spawner shuffle the core already models (its 3-draw bursts every 3 frames match). An initial hypothesis (MusicManager playlist `shuffled_tracks.shuffle()`) was implemented, measured INEFFECTIVE (the fixed-mod recapture still shows the same 12 draws) and reverted byte-exactly (`mod_main.gd` sha256 45fd07092bc3a6e5... = the manifest value). Next: name the GDScript caller -- the rngdiag build now has a working call-site hook (patched modules/gdscript/gdscript_functions.cpp: every script `randf`/`randi`/`rand_range` logs `<physics_frame> <builtin> |<file>:<line>:<fn> ... |levels=N main=<> caller=<>` into $BROTATO_DIAG_RAND; the patched engine is ~/tools/godot-src-rngdiag/bin/godot.x11.opt.tools.64, rebuild = ~/tools/sconsenv/bin/scons -j3 platform=x11 target=release_debug tools=yes, ~15 s). Measured with it: the four deficit frames are script-level `rand_range` calls -- 4 at engine frame 1914, 1 at 1915, 2 at 1974, 3 at 1988 (= 12/3/6/9 words, matching the per-row deficits 12/3/6/11) -- and the instrumented engine reproduces the capture bit-for-bit (0 differing rows over 1990). The GDScript STACK is still empty (`levels=0`) with main==caller and the stack size forced to 1024 in the diag branch (patched gdscript.cpp init + null-debugger guards + diag thread-guard relaxation in gdscript.h), so the remaining suspect is that these calls do not run through GDScriptLanguage::enter_function (e.g. a yield/signal resume or a builtin entered from C++) -- next: expose _debug_call_stack_pos/_debug_max_call_stack in the hook, or set `debug/settings/gdscript/max_call_stack` through an override.cfg next to the pack. ELIMINATED by measurement: pets/structures/trees (the capture has 0 pet_nodes/living_trees at 1900-1974) and the SoundManager playback pitch (singletons/sound_manager_parent.gd:45 draws it in _process, i.e. only on the queue pop, which audio_rng=0 already suppresses -- the core's model is right); artifacts: `~/brotato_run/rl_out/rl_trace.diagv5mus2.jsonl` (1990 rows, bit-identical to the old capture), `/home/ilyaas/wsreplay/{core_draws_s1_1990.txt,sites_v5mus2.txt,verify_music_fix.py}`.
	  LANDED (owner: PriceFreeze): **weapon-granted summon effects join the player's effect aggregation.** `bt_register_summon` was split into `bt_register_summon_row(row, mod)` + the item loop, and `bt_weapon_register_summons(wid, mod)` now registers a weapon's own `BT_WEAPONS[wid].fx_first/fx_count` rows from `bt_weapon_insert` (run_data.gd:905-915 add_weapon -> apply_item_effects folds WeaponData.effects exactly like an item's). Producer: `weapon_pruner_1..4` carry `items/all/garden/garden_effect_1.tres` (a TurretEffect spawning `entities/structures/turret/garden/garden.tscn`), i.e. the GARDEN the StructureTimer spawns -- the core owned none because only items were scanned. Also fixed the crash that exposed: `bt_spawn_summon_row` indexed `BT_ITEMS[E->item]` for the body geometry, and a weapon row carries `item == BT_ITEM_NONE` (0xFFFF) -> OOB read/SIGSEGV on the garden's second spawn (v5 s1 tick 1974); it now falls back to the row's own scene. Measured: **s2 divergence 1546 -> 1551, match41 455 -> 520**, v5 s1 replay no longer crashes (still 1977), s3 1854 / norm 296 / endless 359 / deepstart 63 unchanged. REMAINING (named): the core now draws the garden but ONE FRAME LATE -- its per-second gates use `cur_time = tick_in_wave / 60` (`tick_in_wave % 60 == 0`), while the game's StructureTimer/TickTimer are IDLE-phase Timers whose first timeout lands one frame earlier: with the transition tick at `tick_in_wave == 0` and the game's elapsed int crossing at that same row, the faithful form is `(tick_in_wave + 1) / 60` (core draws at 1914/1975 where the game draws at 1913/1974 = +12/-12 in the per-row counter diff). That is the next, small, source-grounded fix.

	  UPDATE (VM hook): the caller is now NAMED. This revision's `GDScriptLanguage::enter_function` is never reached (measured enter=0 max=1024 pos=0), so the patched VM dispatch hook `BROTATO_DIAG_RAND_VM` (modules/gdscript/gdscript_function.cpp, OPCODE_CALL_BUILT_IN) is what works; it reproduces the capture exactly. s1 config: engine frame 1914 = 2x `zone_service.gd:125 get_rand_pos_in_area` + 2x `zone_service.gd:105 get_rand_pos` (one GROUP's position pair + one unit position pair = the 12 words); frame 1915 = `entity_birth.gd:47 start` (birth rotation -- the core ALREADY draws it in `bt_pop_to_birth`, so that +3 is a one-frame drain offset, not a missing draw); frame 1974 = 2x `get_rand_pos_in_area`; frame 1988 = `main.gd:1456/1457 on_structure_wanted_to_spawn_fruit` (dist + destination = 3 rand_range). The game's wave-7 group-position draws land at frames 1914 (x2) and 1916 (x4) while the core's step 1913 (= frame 1914) draws 0 -> the remaining gap is the group FIRE identity/timing. Next: dump the core's per-frame group fires for wave 7 (probe2-style) and diff against that frame table; then fix the core's spawn path for that group, regression, replays, sweep, land.
	  GROUP IDENTIFICATION (wave 7, frame 1914): the fired group's signature is exact -- its base position comes from `ZoneService.get_rand_pos(area/2 + d)` (`zone_service.gd:105`) and its unit position from `get_rand_pos_in_area` (`zone_service.gd:125`), i.e. a group with `area != -1`, `spawn_edge_of_map = false` and a spawn_timing <= 1 s. ELIMINATED against the source corpus: zone-0 wave-7's five groups (timings 1/10/30, areas -1/200), the base all-waves (rows 117-119: timings 10/25/10), the DLC all-zones group (row 126 = `dlcs/dlc_1/zones/abyss/000_in_all_zones/group_1.tres`: timing 25, area -1), Bait's item group (row 300 = `zones/common/bait/group_bait.tres`: timing 2, area -1 -- and the item-extra table has no other entry), every horde group (zone-0 rows 120-124: timings 1/8/15/30/25, only row 120 has timing 1 and it is area -1/edge true), and the elite group (`zones/common/elite/group_elite.tres`: is_boss true -> `spawn_start_wave` fires it at the wave's FIRST group check, i.e. the wave start the core already models). So the remaining candidate is a group the core's live list lacks and that is NOT in any table above -- most likely an item extra group the run owned (the capture carries no item list: `rl_state.json` only stores the trace arrays). MISSING INPUT: the run's owned items/weapons at wave 7 (only the bridge can dump them, e.g. one line per owned item with its `extra_enemies_*` effect rows), or log the fired group's identity game-side by printing `p_state->self`'s script properties in the VM hook. With that, the core's live-group build for that group is a small, verifiable fix (regression + replays + sweep + land).
	  INVENTORY AT STEP 1913 (dumped from the core, which matches the capture through 1976): weapons = 1x WEAPON_PRUNER T1 (the Ghost Scepter is gone), **zero owned items**, n_bk_active = 0, n_exg_active = 0, scalars 158/182/183/222 = 0, pending_extra_elite = -1, elite schedule = waves 12/14/18 (type 0, kinds 60/54/59) -> the frame-1914 fire is NOT item-, elite- or horde-driven. The core's 9 live groups are verified COMPLETE against the source: the zone's wave-7 list is exactly 5 (`zones/zone_1/007/wave_7.tres`, conditional empty), the zone's `groups_data_in_all_waves` is exactly 3 (`zone_1_data.tres` -> 000_all/group_1..3), the DLC all-zones list is exactly 1 (row 126), so no list entry is missing. The frame-1914/1974 draws are TOP-LEVEL (signal-receiver) calls: the VM hook sees `p_state == nullptr` for them (unlike the 1988 `main.gd:1456` fruit draws, whose caller `on_structure_wanted_to_spawn_fruit` and `self=Node(res://main.gd)` the hook does print), i.e. they come from a signal receiver such as `entity_spawner.on_group_spawn_timing_reached` or the StructureTimer timeout. NEXT INSTRUMENTATION (small, decisive): log at the ENTRY of `GDScriptFunction::call` (not at the builtin dispatch) the called method's name plus its OBJECT arguments (`p_instance`'s script path + `p_args`), so the group Resource passed to `on_group_spawn_timing_reached` prints its `resource_path`/`spawn_timing`/`area` directly; that names the extra group, after which the core fix (one group fire / its repeat or spawn gate) + regression + replays + sweep + land is small. Note the game fires its timing-1 groups at frame 1914 while the core fires the same two at its step 1915 (= frame 1916, matching the game's second batch), so the gap is one EXTRA group fire in the game's frame 1914.
	  GROUP-FIRE HYPOTHESIS ELIMINATED (new call-entry log `BROTATO_DIAG_CALL`, patched at the ENTRY of GDScriptFunction::call: logs every called method whose name contains "group" or whose argument is a wave-group Resource, with its resource_path/timing/area/edge/interval): in wave 7 the game fires exactly ONE group, at frame 1916 -- `on_group_spawn_timing_reached` with `res://zones/zone_1/007/group_1.tres` (timing 1, area -1, edge True, interval 2) -- which is exactly what the core fires. There is NO group call at frame 1914, so the frame-1914 draws (2x `get_rand_pos_in_area` + 2x `get_rand_pos`) come from a caller with no "group" in its name and no group arguments: by that draw signature (an `area` position pair + an `area == -1` position pair) and its ~1 s cadence it is the StructureTimer path (`_on_StructureTimer_timeout` -> `EntitySpawner`'s structure branch, entity_spawner.gd:536-563), i.e. a STRUCTURE/PET the core does not have (`n_summon_fx`/`pet_n` stay 0 at 1913, and the run owns no items -- so the source is a weapon- or profile-granted summon, not an item). The frame-1916 log also shows many `get_spawn_pos_away_from_players` re-calls (the away-from-player rejection loop), which the core models. NEXT: identify the game's structure/pet source at wave 7 (the `summon_fx`/`StructureTimer` equivalent of that weapon/profile, e.g. a DLC weapon effect on the owned Pruner), model its spawn draws, then regression + replays + sweep + land.
- **Named and landed: a shop offer's PRICE is frozen at its creation wave (owner: PriceFreeze; the v5 3-second probes' tick-617 divergence).** `shop_item.gd:129-140 set_shop_item(path, p_wave_value = RunData.current_wave)` stores `value = ItemService.get_value(wave_value, ...)` (then the hp_shop `/20` ceil) when the offer's ShopItem is created, and re-runs that with the entry's OWN stored wave for a carried lock (`shop_item.gd:244 lock_player_shop_item` keeps `[item, wave_value]`, `base_shop.gd:439 set_shop_items` recreates the node) -- so the still-open shop keeps ITS prices while the GO frame has already advanced `current_wave`. The core recomputed them live from `s->wave` in the observer, the legality row and the buy gate, which made v5 s1/s2/s3 row 617 read `[0,2,2,2]` where the game keeps `[0,1,2,1]`. Fix: `BtState.shop_price_wave[4]` (stamped wherever a slot's offer is created: `bt_progress_roll_shop`; `keep_lock` is off in the RL configuration, so a carried lock can only come from the same shop and shares that stamp), read through `bt_shop_slot_price` -> `bt_wshop_price_units_at` (new wave-explicit forms `bt_shop_price_at` / `bt_weapon_value_from_at` / `bt_weapon_price_at`; the old current-wave wrappers stay for item_service-current-wave callers). Every read site switched: CPU observe (`bt_observe_shop_price`, the offer rows), the GPU observe mirror (`brotato_gpu_observe.cuh`), `bt_action_legal`, the buy cost in `bt_progress_shop_action`, and the host env's info path (`brotato.h`). `tests/brotato_state_fields.inc` regenerated (+8 bytes, `shop_price_wave` at offset 366; `log` stays at offset 0). Measured: replay divergence moved **v5 s1 617 -> 1977 `obs[35]`, s2 617 -> 1546 `obs[4]`, s3 617 -> 1854 `obs[165]`** with 0 action mismatches, `norm_ref` 296 / `match41` 455 / `v5_demon_endless` 359 / `deepstart.seed1` 63 unchanged; the new regression `tests/test_brotato_weapon_shop.cpp` [8c] fails 4/4 slots with the live price (A/B) and passes with the stored one; `test_brotato_gpu_observe` 12/12 (CPU writer == GPU writer).

  Next divergences to hand out: s1 1977 `obs[35]` (an enemy position), s2 1546 `obs[4]` (player x off by 7.3e-5), s3 1854 `obs[165]` (a shop offer's lock flag).

- **Named and landed: a SHOP purchase took the Weapon node's creation draw (owner: WaveStartCooldown; the v5 3-second campaign probes' spawn positions).** `RunData.add_weapon` (`run_data.gd:905-915`) only appends the loadout copy -- the shop scene has no Player node, so `Weapon._ready`'s `get_next_cooldown(true)` (`weapon.gd:137-142`) runs at the NEXT wave's scene build (`player.gd:315-320` `apply_items_effects` = this core's `bt_weapon_wave_begin`). `bt_weapon_insert` created the runtime unconditionally, so every shop weapon buy charged the shop ONE `rand_range` (3 global words) early. Measured with the rng-diag engine: a FAITHFUL re-run of `rl_trace.v5_demon_s1` (see the recipe below) gave per-row `rng_math_draws_step` and the core's per-tick counter had exactly ONE differing row in 0..379 -- tick 306 (the successful weapon buy): game 0 words, core 3; after the fix (runtime created only while `phase == 0`, i.e. an arena scene is live) all 380 rows match. Replays: v5 s1/s2/s3 first divergence moved **432 `obs[35]` -> 617 `obs[146]/[150]/[154]`** (0 action mismatches), `norm_ref` 296 / `match41` 455 / `v5_demon_endless` 359 / `deepstart.seed1` 63 unchanged. The 617 divergence is a distinct, well-defined defect: at the GO frame the wave has already advanced, and the reference keeps the **frozen wave-2 shop price** of the still-open shop (`[0,1,2,1]`) while the core recomputes the offer prices LIVE with the advanced wave (`[0,2,2,2]`) -- the game sets an offer's price when its ShopItem is created; the core's `bt_wshop_price_units` is called from the observer each row.

  rng-diag counter recipe (the one the previous agents used; the two extra knobs are what makes it FAITHFUL):
  `BROTATO_RUN_DIR=$HOME/brotato_run BROTATO_SKIP_STAGE=1 BROTATO_SKIP_BUILD=0` (rebuild the pack from the current mod sources once, otherwise the staged pack is an older schema and its action driver differs) `BROTATO_ENGINE=$HOME/tools/godot-src-rngdiag/bin/godot.x11.opt.tools.64 BROTATO_DIAG_SITES=<sites.log> BROTATO_CHAR=character_demon BROTATO_WEAPON=weapon_ghost_scepter_1 BROTATO_RL_DANGER=5 BROTATO_WAVE_SECONDS=3 BROTATO_ENDLESS=0 BROTATO_RL_SEED=1 BROTATO_RL_MAX_TICKS=380 **BROTATO_RL_SCRIPT_HOLD_TICKS=1** (the mod default is 30, which silently holds each scripted movement) `BROTATO_RL_SCRIPT_SHOP_ACTIONS=15,9,23,27,22,26,4,0,1,8` `BROTATO_RL_SCRIPT_LEVELUP_ACTIONS=29,30,4,0,1,2,3` bash ocean/brotato/bridge/run_game.sh`.  Then verify fidelity row for row against the capture (obs prefix/action/wave/enemies must match: `check_fidelity.py`), and compare the trace's `rng_math_draws_step`/`rng_utils_draws_step` columns against the core's per-tick counts.  Working artifacts (outside the repo): `/home/ilyaas/wsreplay/{check_fidelity.py,cmp_draws.py,probe7.cpp}` -- `probe7` counts a step's global/utils words WITHOUT touching the core, by diffing `BtRng.state` across the step (PCG32 advances one state per output).

- **Named and landed: a dying enemy's `death` clip can be CUT SHORT by a behavior Timer, so the wave-end node window is not always 61 rows (owner: DeathSpeedTruth; the deep-start captures' wave-end node lifecycle).** The landed window model (`BT_POOL_DEATH_FRAMES` 60 + `BT_POOL_DEATH_IDLE_EXTRA` 1) assumed the clip plays at `playback_speed` 1 throughout. It does not: a killed unit's behavior Timers are plain CHILD nodes, so Godot keeps firing them, and `charging_attack_behavior.gd:124-127` (`on_unlock_move_timer_timeout`) re-writes `playback_speed = _idle_playback_speed` (`enemy.gd:25` `rand_range(1,3)`, drawn once per NODE). `AnimationPlayer` defaults to `playback_process_mode = IDLE` and advances `PlaybackData::pos` (`scene/animation/animation_player.cpp:775-819`, a **float32**) by `playback_speed * delta` per idle frame, and the `death` clip's t=1.0 method key fires on the first frame whose advance reaches the clip length (the float32 sum of sixty 1/60 steps is 0.99999970, so it takes 61 advances) — so a Timer that expires mid-death shortens the window (measured windows: seed-1 wave-20 predator 38 rows, wave-22 horned_bruiser 39, wave-23 horned_bruiser 58, a wave-22-start horned_charger 37, vs the 61 norm). **Ground truth** (`BROTATO_RL_ENEMY_DIAG`, extended per-enemy fields: instance id / dead / `cleaning_up` / `current_animation` / `playback_speed` / `current_animation_position` / `_idle_playback_speed` / per-attack-behavior class + `_unlock_move_timer` `time_left`/`is_stopped`): four captures recorded with `run_game.sh` (private run dirs `~/brotato_run_dsdeath/{a,b,c,d}`, `DISPLAY=:151` + `BROTATO_XVFB=0`, `BROTATO_RL_SEED` explicit, endless + invulnerable + 4 s waves); 50 of 50 expiry deaths verified row-for-row, and the writer is provably the Timer (the switch row is the one where `time_left` reads 0/stopped and `_move_locked` flips 1->0). **Landed model** (`brotato_state.h` appends `edpos`/`edspd`/`edidl` after `rew`, prefix-stable so no offset moves; `bt_enemy_dying_step` advances the position, keeps ticking `echarge` on the dead slot and rescales `edying` from `bt_death_frames_left(edpos, edidl)`): the deep-start captures now reproduce their early removals exactly (seed-1 w20 `enemy_nodes` 7->6 at **277** and 6->0 at 300; `auto1` 7->6 at **280**, 300) — the obs[67] rows differing from the reference drop 211->188 (seed1) and 516->496 (auto1) — this names and fixes the "next divergence, first measured" note in the charge-clock bullet above (it was not a frozen node: the clip was running at 2.3986x). `test_brotato_core` gains a `bt_core_step`-driven regression pinning the rescaled window (fails 4/4 when the writer is ignored). Replays with `--audio-rng 0 --particles-rng 0`: 0 action mismatches on all seven tracked captures; first divergences unchanged (norm_ref 296, match41 455, deepstart 63 `enemies`, auto1 238); the v5 captures' candidate traces are byte-identical with and without this change.

### Historical pre-migration evidence

- Pre-migration schema was 161 observation floats / 21 actions; historical 79/141-input policies are incompatible with both that schema and current v4.
- Live Bull shop smoke: 1,500 rows, zero incomplete observations; one scripted purchase cost the observed 17 gold and removed the offer. This used invulnerability, so its CPU replay is not an end-to-end shop-parity proof.
- Normal seed-1 480-row Bull replay: first observation tolerance failure at tick 188 (`obs[36]`, absolute error 1.1698e-5 at atol=rtol=1e-5); both game and CPU first take damage at tick 278 and first heal at tick 308. Health first differs at tick 329. All recorded actions match. Full transfer parity remains unproven.
- Contact timing now accounts for the prior enemy Area2D position and deferred player damage. `tests/test_brotato_contact_timing.cpp` passed 16 checks. Enemy hurtbox and charmed-enemy contact timing remain unvalidated.
- Regen timer pauses at full health and the regeneration stat is truncated to int as in source. `tests/test_brotato_core.cpp` passed 252 checks after this change.
- Metal parity test on the prior core: Bull trajectory and determinism passed, but Knight/hatchet exact state comparison fails at step 200: melee rotation differs by 2.38e-7. No current-build Metal result after the latest regen change. CUDA syntax was probed on the Mac but CUDA runtime was not verified; actual NVIDIA hardware/toolkit are required.
- Historical trained 141-input Bull policy scored below its baseline and stalled in the game's shop. No successful Demon transfer has been established. A short trainer smoke or boosted-HP/invulnerable stress run is not a trained-policy result.
- Full details: `ocean/brotato/bridge/bridge_status.json` and `README.md`. Historical throughput and test results there are not guarantees for the current build.

## Remote setup

From the copied repository root, source locations can be supplied to compatible tools using:

```sh
export BROTATO_CAMPAIGN_ROOT="$PWD/migration/game/brotato_recovered"
export BROTATO_DLC_ROOT="$PWD/migration/game/brotato_abyss"
```

Some bridge/build scripts and manifest entries still refer to the old Mac absolute paths; inspect and migrate their configuration and external artifact roots rather than assuming this bundle is automatically runnable. Verify the NVIDIA GPU and driver (`nvidia-smi`), CUDA toolkit, compiler, Python environment, and Linux binaries first. Do not commit private retail assets or the session archive.

If OMP on the remote host supports session resume, try `omp --resume <path-to-migration/session/*.jsonl>` with the exact main JSONL filename; the adjacent same-stem directory contains child transcripts. Resume across machines/path changes has not been tested. Alternatively start a new session and give it this handoff. A transcript snapshot is sensitive and is not a substitute for this current-state summary.

## Remaining work

1. Close **Demon** replay differences against freshly validated, fully unlocked captures with matching audiovisual RNG, frame timing, starting wave and action-mask configuration. Preserve stock source mechanics; document evaluation-only settings explicitly.
2. Finish race-free CUDA integration. Serial mutations execute on one lane; cooperative phases use explicit context and synchronization. Prove byte-exact CPU/GPU results across concurrent environments, shops, upgrades, resets and endless.
3. Compact state without dropping game entities, altering arithmetic/RNG order or hiding allocations outside the reported footprint. Stop training on implementation capacity exhaustion.
4. Measure integrated Demon environment SPS and end-to-end training SPS separately. Compile success, phase microbenchmarks and cheap-environment trainer ceilings are not that measurement.
5. Train a new **198-input / 31-action Demon endless** policy after those gates, export it, and compare repeated seeded evaluation in simulator and the real game using `bridge/eval_game.py`. Report wave reached and failures without conflating invulnerability/bonus-HP stress results with policy performance.

## Idle-phase StructureTimer tick (wave 7 garden frames) - landed
- `bt_structure_timer`'s second boundary was one frame late against the real
  game: main.tscn's StructureTimer is an autostart IDLE-phase Timer with
  wait_time 1.0, so on the sim's step index the faithful boundary is
  `(tick_in_wave + 2) % 60 == 0` with `cur_time = (tick_in_wave + 2) / 60`
  (the plain `% 60` form is what a physics-phase count gives).
- Evidence: the per-frame RNG counter diff of v5_demon_s1 (trace
  `rl_trace.diagv5s1b.jsonl` vs the sim's own per-step counters) goes from
  8 mismatching rows to **2**: the garden's StructureTimer spawn draws move from
  core rows 1915/1916 onto the game's 1913/1914 (the game's 12-word
  `get_rand_pos_in_area` + `get_rand_pos` pair), and rows 1917/1975/1977 line up.
  The two leftovers are tick 1974 (a second structure/fruit spawn, 18 vs 4) and
  tick 1987 (11 game draws, 0 sim) - the **garden's FRUIT spawns**
  (`main.gd:1451-1462 on_structure_wanted_to_spawn_fruit`), still unmodelled;
  they are the next piece.
- Replays with `--audio-rng 0 --particles-rng 0`: v5 s1 first divergence moves
  1977 -> **1974** (`obs[77]`), i.e. onto the unmodelled fruit frame; s2 1551,
  s3 1854, norm_ref 296, match41 520, endless 359, deepstart 63 all unchanged
  (no regressions), 0 action mismatches everywhere. `demon1b` eval1 cannot be
  replayed ("replay needs every physics tick/action").
- Tests: tests/test_brotato_core.cpp's structure fixtures were re-phased to the
  idle-phase frames (queue on step 59, birth countdown from 60, structure alive
  at 120, repeat spawn 780) and a new regression block asserts that owning the
  Pruner registers a weapon-granted summon row (`BT_ITEM_EFF_ROWS[r0].item ==
  BT_ITEM_NONE`), that the garden spawns on the idle-phase 1 s tick, and that its
  body geometry comes from the row's own scene (the old `BT_ITEMS[BT_ITEM_NONE]`
  lookup was an out-of-bounds read that SIGSEGV'd on the second spawn).
- Full CPU sweep after the change: green - `total=74 pass=66 fail=0 build-fail=0
  skip=8` (`BROTATO_TEST_NO_CUDA=1 tests/run_brotato_tests.sh`, log
  `/home/ilyaas/wsreplay/sweep_idlephase.log`).

## Garden fruit cadence (animation phases) - landed
- Root cause of the last two counter rows: the core emitted the fruit's whole RNG
  cycle on the frame the garden became a live pet, but the game's `shoot()` sits
  behind `Turret.should_shoot()` -> the shoot ANIMATION: turret.gd:110-121 sets
  `_is_shooting` and plays "shoot", the animation's method frame calls
  `shoot()` (sound + `wanted_to_spawn_fruit`), and only
  turret.gd:155-157 `animation_finished` rolls `_cooldown =
  _get_next_cooldown()`.  Modelling it as two phases
  (`BT_GARDEN_SHOOT_DELAY` = 13 frames measured on the oracle: pet alive at 1974,
  fruit draws at 1987; `BT_GARDEN_ANIM_TAIL` = the 0.1 s/6 frame animation tail)
  puts the fruit's 11 draws (sound 1 + tier pick 1 + dist 3 + destination 6) and
  the roll's 3 draws on the game's frames.
- The phase mark reuses `pet_lm_timer[]`, which only the BT_ITEMEFF_BOT_O_MINE
  landmine tick visits; the readiness decision (`!(timer - BT_DT > 0)`) is
  unchanged, so `bt_structure_spawning_scan_range`/`_scan` and therefore the GPU
  backend (`brotato_gpu_itemsfx.cuh`, which calls `bt_structure_spawning_tick_cand`)
  need no change.
- Evidence: the per-frame RNG counter diff of v5_demon_s1 over all 1990 rows is
  now **0 mismatching rows** (was 2).  Replays with `--audio-rng 0
  --particles-rng 0`: v5 s1 first divergence 1974 -> **2064** (`obs[77]`); s2 1551,
  s3 1854, norm_ref 296, match41 520, endless 359, deepstart 63 unchanged; 0
  action mismatches.
- Tests: new regression block asserts the first fruit lands exactly 13 frames
  after the garden becomes a live pet (the old immediate-emission code fires it on
  that frame) and that the drop is the tier-common fruit consumable -
  tests/test_brotato_core.cpp, 697 checks, 0 failures.  Verified against the old
  code by rebuilding with BT_GARDEN_SHOOT_DELAY = 0: the cadence check fails
  ("the first fruit lands 13 frames after the garden").  The structure-pool
  garden block was re-phased too: a fresh garden now starts its shoot animation
  (pet_timer == BT_GARDEN_SHOOT_DELAY, not 0) and the manual tick asserts no
  fruit during the animation plus one out afterwards -
  tests/test_brotato_structure_pool.cpp, 56 checks, 0 failures.
- Full CPU sweep after the fruit cadence: green - `total=74 pass=66 fail=0
  build-fail=0 skip=8` (`BROTATO_TEST_NO_CUDA=1 tests/run_brotato_tests.sh`, log
  `/home/ilyaas/wsreplay/sweep_fruit2.log`).

## Demon-only training and sprite viewer correction

- `config/brotato.ini` now selects Demon / Ghost Scepter / Danger 5 / endless,
  4,096 environments, horizon 128, minibatch 32,768 and a 1B-step target.
  The Demon endless config path links to this single configuration. Existing
  guide shaping is retained: HP/Harvesting/Luck/items 0.5, pivot 1.0,
  materials 0, matching reward/learner gamma 0.999. Invulnerability is off.
- The previous `train_demon` 1B checkpoint and `demo_build` video were already
  Demon-only. Bull/Knight remain supported simulation profiles, not a
  character mixture in those training runs.
- Renderer fix: neutral tree IDs and enemy-kind IDs are different domains.
  The stationary zone-0 tree (`eneutral=1`, `ekind=1`) incorrectly selected
  enemy sprite 1, Anglerfish. A separate neutral texture table fixes the art;
  no AI or game mechanics changed. Weapon sprites now use simulated origins,
  aiming, melee tween and ranged recoil rather than a static ring. Character
  labels/appearance follow the live state. Enemy art is still single-frame
  PNGs, not complete Godot animation clips.
- Verification: 20,000 host simulation steps / 38 resets remained Demon-only
  with guide shaping enabled. Current CPU suite: 66 pass, 0 fail, 0 build-fail,
  8 skip (`/home/ilyaas/nv_tmp/demon_current_cpu_suite`). Optimized CUDA trainer
  built; a 32,768-step GPU training smoke and its evaluation completed,
  effective config confirmed Demon and matching gamma. Live Xvfb viewer and
  60-second recording show trees and dynamic weapon transforms.
- Isolated current-source trainer: `/home/ilyaas/train_demon_current/puffer`,
  also copied to the working repo's `puffer`. Fresh training runner:
  `/home/ilyaas/train_demon_current/run_1b.sh`; old checkpoints are untouched.
  The initial corrected GIF (old Demon checkpoint) was delivered and checksum-
  verified at `ilyaasmac:~/Downloads/brotato_demo_fixed.gif`.
- Separate `--cpu` viewer build remains blocked by pre-existing C/C++ source
  incompatibilities (`bt_core_init` default argument and malformed declaration
  in `src/puffercpu.c:625`); the CUDA train/eval path above is exercised.
- Separate visual-only wave-20 smoke recorded two moving bosses with health bars
  over 12 seconds (`train_demon_current/viewer_boss_smoke/boss_smoke.mp4`).
  That smoke used an isolated invulnerable config; training remains mortal.
- Fresh `demon1b_current` run completed successfully: 999,817,216 steps
  (1B target rounded to complete rollout batches), 1,907 epochs, about 20 minutes.
  Final checkpoint is
  `train_demon_current/runs/demon1b_current/ckpt/brotato/demon1b_current/0000000999817216.bin`.
  Exported 203-input / 31-action policy: `train_demon_current/policy_export/policy.json`,
  checkpoint SHA-256 `5430a11dfdbbb31477b8006647bddcbf0730f1af655ea572920de5cb62937f55`.
  Final training-window wave reached was 3.233; the separate built-in evaluation
  reported 1.647. These are simulator results, not a new real-game transfer test.
- Re-recorded the freshly trained checkpoint with the corrected viewer:
  `train_demon_current/videos/demon_current_sprites.mp4` (60 s) and
  `train_demon_current/videos/brotato_demon1b_current.gif` (35 s). Inspected
  the recording: Demon label, aiming weapons, combat through wave 3.
  Delivery of this NEW GIF failed: SSH connections closed on two attempts;
  Taildrop reported `ilyaasmac` offline and returned HTTP 502. The earlier
  `brotato_demo_fixed.gif` delivery remains verified; no new-file delivery claimed.

## Fresh trained-policy replay investigation

- Earlier real-game policy scores are invalid performance evidence: the bridge
  did not configure its sampler or reset the recurrent state. The zero xorshift
  state always samples the first action with nonzero mass; uninitialised MinGRU
  memory also produced startup values around 6.9e28 instead of the reference
  13.286673 on identical observations. The bridge now configures the resolved
  seed/mode and resets recurrence; the policy loader explicitly zeroes its state.
  Old recordings remain useful for replaying their exact actions against the
  simulator, not for judging the trained policy. Repaired captures are below.
- Retail-order seed-1 replay exposed newborn targeting one frame too early.
  A deferred enemy appears in the scene before its weapon Range entry is
  delivered. Ranged selection now skips its birth hold tick. Pinned-engine probe:
  birth at physics frame 3 has no Range entry; entry arrives at frame 4.
  The new regression fails before the fix; ranged tests pass 162 checks after.
  Exact-action replay moves the first difference from tick 135 (weapon clock)
  to tick 139 (enemy-relative observation). This is not full trajectory parity.
- A fresh 2,400-row scripted shop/structure capture replays with zero action
  mismatches; its first remaining observation difference is tick 2064, obs[77]
  (nearest consumable relative Y). Artifacts: `brotato_eval/demon1b_current_parity/`
  `run_eval1/rl_out/rl_trace.script_shops.jsonl` and `replay_shops/`.
- Birth holds now store full `int` episode ticks with sentinel -1. The previous
  16-bit field/comparison repeated the birth hold every 65,536 ticks and treated
  the no-hold sentinel as a birth at tick 65,535. Both boundary checks failed
  before the correction and pass after it.
- Player tangent-wall motion now uses the script-level `RigidBody2D::_test_motion`
  verdict (`server_collided && collision_safe_fraction < 1`), not the raw server
  flag. The old gate applied the tangent displacement twice. The real-engine
  oracle passes; nine body differential cases match; wall regression passes
  41 checks. The native differential fixture uses the same corrected gate.
  Old seed-1 replay moves from tick 163 (player position) to tick 194 (materials),
  with zero action mismatches. The material pickup investigation is still open.
- Focused RTX 5070 smoke passes five newborn-target/wall-verdict checks. This
  does not replace the full CPU/CUDA state/trajectory comparison after all edits.
- Repaired policy seed-2 runs under `brotato_eval/demon1b_xvfb_fix_seed2{,_resv}`
  each record 1,800 frames: observations and sampled actions are byte-identical;
  both startup policy values are 13.286673. The completed ordered seed-1 run in
  `demon1b_harness_fixed` reaches wave 4, with 6,513 valid policy steps and
  zero input-verification mismatches. Its current exact-action replay first
  differs at tick 134, obs[50] (enemy-relative X); diagnostics reproduce its
  first 300 observation/action rows exactly.
- Concurrent evaluators previously reused display :414 because display numbers
  depended only on the episode tag. One run ending killed the other's X server.
  `eval_game.py` now reserves a free display under a process-held exclusive flock
  for the entire launch, with run-root/PID/tag preferences. Mid-run failures are
  not retried or relabelled successful. The rejected retail partial is retained.
- A fresh isolated **retail hurt-order** seed-1 evaluation now completes:
  `brotato_eval/demon1b_harness_fixed_retail_isolated/results.json`. Demon D5
  endless, sampled actions, normal mortality, no grants: wave 4, death on wave 4,
  5,982 recorded steps, 154 kills, 9 buys, 15 rerolls, 7 level-up choices.
  No bridge/policy failure or shop stall. This is one measured seed, not proof
  of simulator parity or a mean policy score.
- The repaired bridge also fixes stale crate offers: a hidden crate container
  retained item data, so the observer kept selecting the crate action clause
  during level-ups. Seed 2 repeated rejected crate actions until the watchdog.
  Crate observation now uses the action handler's visible-container predicate.
  Actual seed-2 verification crossed the old tick-4879 lock: one crate taken,
  seven level-ups selected, zero crate refusals, longest level-up phase seven
  frames; run completed on wave 4. No artificial progression timeout was added.
  A watchdog/no-summary run is now a failed, unscored capture (`n/a`), excluded
  from means rather than reported as a warning with an invented wave-zero score.
- Latest three-seed real-game evaluation uses the repaired sampler, recurrence
  and crate observer, and **retail hurt order** (`order_hurts=false` verified in
  all metadata): `brotato_eval/demon1b_real_validated/results.json`.
  Seeds 1/2/3 reach waves 4/3/1 and die there after 5,656/4,019/1,105 frames,
  with 134/82/13 kills and 11/7/0 purchases. All three complete successfully:
  no shop stall, policy failure or bridge failure. Mean wave reached is 2.67,
  not a win or a trajectory-parity claim. Sorted-hurt runs and old uninitialised
  policy runs must not be pooled into this result.
- Retail hurt ordering is now the bridge/launcher default; sorted diagnostic
  ordering requires explicit `BROTATO_RL_ORDER_HURTS=1`. A new 300-frame real-game
  smoke with the variable unset completes and records `config.order_hurts=false`.

### Integrated pickup and pooled-motion checkpoint

- Item-area callbacks run at the returned-snapshot query boundary. The bridge
  records AFTER that flush and BEFORE the next node walk, so running callbacks
  at core-step entry delayed the observed pickup by one row. Geometry uses
  updated player/item poses and lagged NPC Area poses. Tests use the rotated
  16-half-extent item rectangle rather than its centre alone. Pet query poses
  are initialized on creation and preserved during compaction.
- Potential shaping snapshots its starting state before the stat refresh and
  callback effects; the existing telescoping reward regression covers this.
- Pooled enemies retain their final cached command velocity across reuse.
  Death drift reads the Unit command member, not the contact solver's velocity.
  Moving projectile damage ahead of the enemy AI walk was rejected: it regressed
  the first death frame (retail seed 1, tick 133). Projectile handlers again drain
  after the movement/AI walk, including standalone projectile-step callers.
- Current exact-action replays (audio/particles RNG both 0), under
  `~/brotato_eval/parity_integrated/`: `retail1_deferred` first differs at tick 134,
  obs[50], reference 0.134323 versus 0.134338140. `old3_deferred` first differs at
  tick 375, obs[60], reference 0.267580 versus 0.252733678. Its old pooled-spawn
  mismatch rows 304/305/307/309 now match all observations at unchanged tolerances.
  Both replays consume every recorded action with zero action mismatches.
- Remaining birth-initialization RNG ordering is NOT fixed by moving damage to
  frame entry: that changes gameplay before AI. Resolve the deferred birth/hurt
  boundary without repeating that reorder. Tick 375 exposes a previously hidden
  sixth-nearest enemy after another node's death animation ends; it is not proof
  that the underlying difference starts on that row.
- Full CPU regression run: 66 pass, 0 fail, 0 build-fail, 8 skip, in
  `~/nv_tmp/deferred_pickup_integrated`. CUDA was excluded from that run.
  The strict CUDA harness compile recipe now forwards pthread to the host
  compiler (`-Xcompiler=-pthread`); bare `-pthread` was rejected by nvcc.
- Focused follow-up regressions pass: non-combat/dead-player callbacks cannot
  consume an overlapping gold, and corpse drift follows the cached Unit command
  even when solver velocity differs (`~/nv_tmp/callback_owner_regressions`).
- Both standalone pickup timing oracles pass on the pinned Godot engine:
  moving player callback at frame 13, x=1106.5; moving NPC callback at frame 11,
  Node x=67.500008. The NPC's detection pose is older than its callback-time
  synchronized Node pose; comments were corrected to distinguish them.
- Pre-final-loot-change normal-backend strict CUDA run PASSES:
  `~/nv_tmp/deferred_pickup_cuda/log/test_brotato_cuda.log`. Demon campaign and
  endless profiles each match 20,000 steps x 32 environments; the short-wave
  Demon profile also exercises HP-currency shops and level-ups, with a separate
  locked-loot-pool run. Observation/reward/terminal/mask and sampled full-state
  comparisons are bit-exact, including reset and deterministic replay checks.
  All four math probes match host libm over 8 million inputs each.
- That CUDA run uses the normal one-thread-per-environment backend, NOT the
  experimental cooperative scheduler. Its kernel-only benchmark reaches about
  2.54M env-steps/s at 1,536 environments; this is not PPO training throughput or
  a sustained deep-crowd measurement. Full-game simulator/retail parity remains
  unproven despite CPU/CUDA agreement.
- Read-only material diagnostics added to the existing enemy diagnostic file
  (`materials`: transforms/rotation/scale/monitorable/idle/owner/speed/value).
  A 300-row retail seed-2 exact-action rerun is byte-identical in observations
  to the original capture; diagnostic data is at
  `~/brotato_eval/parity_integrated/materials_seed2.jsonl`.
- Two source-backed loot fixes: death effects originate at ehx/ehy (the Node
  pose), not the integrated corpse ex/ey; newborns initialize both poses.
  Gold/consumable homing reads the player's pre-movement pose because those
  containers precede Entities in main.tscn. Actual gold rows 257-261 match that
  target frame. These fixes do not alter the recorded game oracle.
- Final retail seed-2 replay now moves from tick 262 (materials/XP) to tick 300
  (obs[6], invulnerability timer lasts one extra row in sim), with zero action
  mismatches: `parity_integrated/retail2_flush_snapshot`. Seeds 1 and 3 still first
  differ at ticks 134 (obs[50]) and 245 (obs[35]); final outputs are
  `retail1_snapshot` and `retail3_snapshot`.
- Cooperative GPU combat remains UNSAFE/test-only: whole-step serial/armed
  digest first differs at tick 36, env 2, in
  `~/nv_tmp/deferred_pickup_gpu_combat/log/test_brotato_gpu_combat.log`.
  Standalone projectile/enemy-projectile/contact phases pass; that does not
  excuse whole-step divergence. A queued bounce must resolve before deriving
  cooperative projectile movement hints; the host equivalence probe with that
  ordering passes 120 snapshots with zero mismatches.
- Invulnerability observation boundary: `Timer::is_stopped()` reads
  `time_left <= 0`, whereas Timer's timeout signal fires at `< 0`
  (pinned engine timer.cpp:54,136-141). The core incorrectly counted the exact
  zero state as running. `bt_iframe_frames` now stops counting at zero.
  The regression fails before (16 versus 15 running rows) and passes after;
  the minimum-duration non-integral interval stays 11 rows.
- Retail seed 2 now matches through tick 484; first mismatch is tick 485,
  obs[60] (enemy-relative position), reference 0.598315 versus 0.598417997.
  All 4,019 recorded actions still match. Output:
  `~/brotato_eval/parity_integrated/retail2_iframe_zero/`.
  This supersedes the tick-300 result above; full-game parity is NOT claimed.
- Final timer-corrected CPU regression run is green: 66 pass, 0 fail,
  0 build-fail, 8 skipped, at `~/nv_tmp/iframe_zero_final_cpu`.
  Core has 711 checks; stats has 118, including the failing-before exact-zero
  timer regression. Godot pickup oracles and exact-action replays provide
  runtime proof beyond these regression suites.
- Timer-fix non-regression replays: retail seed 1 still first differs at tick
  134, obs[50] (0.134323 versus 0.134338140); retail seed 3 still at tick 245,
  obs[35] (0.003068 versus 0.00412106514). Each consumes every recorded action
  with zero action mismatches; outputs `retail1_iframe_zero` and
  `retail3_iframe_zero` under the same integrated replay directory.
- Post-timer-change CUDA runtime smoke passes on sm_120: the actual device
  `bt_iframes` -> `bt_iframe_frames` path produces 15 running rows for 1/10 HP,
  11 for the minimum-duration window, and 0 for a zero duration. Compiled with
  nvcc `--fmad=false -Xcompiler=-ffp-contract=off`. Throwaway probe removed.
- Pickup-snapshot normal CUDA parity run PASSES:
  `~/nv_tmp/pickup_snapshot_cuda/log/test_brotato_cuda.log`.
  Demon campaign/endless each match 20,000 steps x 32 environments; shortened
  waves exercise shops and level-ups, with a locked-pool profile as well.
  Observation/reward/terminal/mask and sampled full-state comparisons are exact;
  independent determinism runs and all four 8-million-input math probes pass.
  This full CUDA build preceded the final one-line exact-zero timer fix;
  the post-fix device runtime boundary smoke is the separate proof above.
- Next unresolved retail replay differences: seed 1 tick 134 (birth/hurt RNG
  ordering), seed 2 tick 485 (enemy-relative position), seed 3 tick 245
  (enemy-relative position). Do not widen tolerances, reorder all damage ahead
  of AI, or claim CPU/CUDA agreement establishes simulator/game parity.

### Retail-preserving scheduler cutover and reproducibility boundary

- User chose **preserve retail and fix mechanics**, not a sorted diagnostic
  oracle or replay-time injection of recorded callback ordering.
- Two unchanged game-only seed-1 runs consumed the same 1,320 action IDs with
  identical settings. Observations are exactly equal through tick 1118, then
  differ at tick 1119, including the enemy damaged. Artifacts:
  `~/brotato_eval/parity_closure/repro_{a,b}/`.
  Patched pack SHA-256:
  `9ac958ef6ac73baeffd948395ffee2ba07d3d9f9fd0285bad4b834fd3e7d24f1`;
  launcher SHA-256:
  `daa3958398a5716619d72daba21ed81462501f74643dc569ad4ae7565cf86f62`;
  action-file SHA-256:
  `e9b4502baf87ca500f70413b480610e06bd9afc9e354a31228601ec7446963e1`.
  Both metadata fingerprints are
  `e9ca2c9e15c00976bd188c25017b469326db1fbee5405d2c12800c153b4ca6e7`.
- Source ordering dependency: `Area2DSW::call_queries` walks monitored-overlap
  maps in RID order (`area_2d_sw.cpp:201-235`, `area_2d_sw.h:70-79`), and
  `RID::operator<` compares allocator pointers (`core/rid.h:70-71`).
  Seed/actions alone therefore do not specify every retail callback ordering.
  Do not change the game oracle or accept simulator mismatches on this basis.
- Landed mechanics:
  - Main node walk -> deferred projectile hits -> births -> pool returns ->
    deferred weapon shoots -> physics integration, matching
    `main.cpp:2389-2408`. Reused corpses no longer collide for an extra step;
    newborn init RNG follows hit/death RNG in the measured source order.
  - Births attached during a process-group walk are not visited by its copied
    node list (`scene_tree.cpp:1162-1167`); countdown and deferred activation
    preserve that boundary, without the old same-walk decrement.
  - WaveManager evaluates only at integer `time_left` transitions. Its first-time
    groups precede its separate repeat list, in repeat-registration order.
  - Enemy force callbacks now apply the existing zone-clamp/target-arrival
    equations (`unit/unit.gd:164-212`), without random target refresh.
  - Observed `Timer.is_stopped` and actual Hurtbox re-enable have separate
    countdowns: exact-zero observation does not enable a collision one frame early.
  - Trees are excluded from enemy observations, the parallel observation
    writer, and trace `enemies`/`enemy_nodes` fields; dying Enemy nodes remain.
  - Regenerated `tests/brotato_state_fields.inc` covers the added runtime state.
- CPU gate: **66 passed, 0 failed, 0 build failures, 8 skipped** at
  `~/nv_tmp/retail_scheduler_cpu_final/`. New cases cover group queue order and
  integer-clock gating, target arrival without overshoot, exact-zero Hurtbox
  collision gating, and live/dying neutral observation exclusion. The charge
  clock fixtures retain actual movement until their lock, rather than arriving
  at their movement target before testing the lock transition.
- Exact-action retail replays, unchanged `atol=rtol=1e-5`:

  | Seed | Rows | Previous first difference | Current first difference | Action mismatches |
  |---|---:|---:|---|---:|
  | 1 | 5656 | 134 | 1058, obs[35] | 0 |
  | 2 | 4019 | 485 | 602, obs[36] | 0 |
  | 3 | 1105 | 245 | 682, obs[37] | 0 |

  Outputs: `~/brotato_eval/parity_closure/final_scheduler_seed{1,2,3}/`.
  These are still **DIVERGED**, not full-parity results.
- Remaining diagnoses: seed 1 has an enemy-contact position difference after
  arrival snapping; seed 2 accumulates wall-contact float drift (a raw one-ULP
  position difference is already visible at tick 134; observation tolerance is
  first exceeded at 602); seed 3 damages a different one-hit-projectile victim
  when multiple enemies overlap. Allocator-dependent callback ordering is a
  source-backed candidate for that victim choice, not a proven explanation for
  every remaining difference. The separate tick-1119 game/game split does not
  waive any of these earlier failures.
- No training was started during this cutover. Rebuild the trainer before a new
  run because `BtState` gained scheduling fields. The 203-input/31-action policy
  format is unchanged, but old checkpoints were trained on earlier dynamics;
  neither their files nor the existing trainer executable were replaced.
- Final normal-backend CUDA check passed on RTX 5070 (`sm_120`) after ALL of the
  contact-role, contact-set and deferred-shot changes:
  `~/nv_tmp/final_cuda/log/test_brotato_cuda.log`. Demon campaign and endless
  profiles each cover 20,000 steps x 32 environments, with exact
  observations/rewards/terminals every step and sampled full-state comparisons.
  Reset, action masks, shops, upgrades, determinism and all four 8-million-input
  math probes passed. Host and device trajectory digests agree
  (`0x8ca96cab47f0fe66`, 8 envs x 1500 steps) and the locked-loot-pool run is
  bit-exact field by field against the host. Short-wave kernel benchmark:
  2,411,787 env-steps/s at 1,536 environments; this is neither PPO nor sustained
  deep-crowd throughput. Earlier logs: `~/nv_tmp/wall_roles_cuda/`,
  `~/nv_tmp/retail_scheduler_cuda/`. This closes CPU/CUDA verification for the
  cutover, not simulator/game parity.
- Full C++/python suite on the final code: 75 total, 67 passed, 0 failed,
  8 skipped (`~/nv_tmp/final_suite/`).

### Measured contact-pair roles (wall contacts)

- The contact frame is not symmetric in floating point: `BodyPair2DSW::setup`
  stores `offset_B`, `ga = local_A` and `gb = local_B + offset_B` in A's frame,
  and the impulse order follows A/B. Roles therefore have to be *measured*, not
  assumed from body index order.
- Instrumented the pinned engine source (`servers/physics_2d/body_pair_2d_sw.cpp`,
  dormant unless `GODOT_PAIR_LOG` is set) and built it to
  `~/nv_tmp/godot-pairlog`. A wall contact reports
  `A_mode=0 A_type=4 B_mode=3 B_type=3`: A is the STATIC wall rectangle, B the
  CHARACTER circle. `~/tools/bin/godot-3.7-dev1` itself is unchanged.
- The engine is bit-invariant to how the wall's shape centre is decomposed:
  body at origin with child offsets, or the retail `MyTileMapLimits` body at
  (-64,-64) with children placed by `global_position`, both converge to
  `x=2023.14880371`. The core now uses the retail decomposition (body origin,
  shape offset) *and* the measured roles, and reproduces that value bit-exactly;
  the previous lower-index-first roles gave `2023.14892578`, exactly one float
  ULP later, which is what accumulated into seed 2's earlier drift.
- Effect on the unchanged recordings: seed 2 first divergence moved from tick
  602 to tick 810 (obs[82], a spawn-count/health field). Seeds 1 (1058, obs[35])
  and 3 (682, obs[37]) are unchanged. Still not parity.
- Reproduce: `g++ -std=c++17 -O2 -Wno-narrowing -ffp-contract=off -I. -Iocean/brotato
  ~/nv_tmp/parity_run.cpp -o ~/nv_tmp/parity_run -lm` then
  `~/nv_tmp/parity_check.py`; the isolated case is `~/nv_tmp/parity_close_wall.cpp`
  against `~/nv_tmp/parity_close_wall.gd`.
- Engine oracle source is now instrumented; rebuild it with
  `~/tools/sconsenv/bin/scons platform=x11 target=release_debug tools=yes -j24`.
  `scons` is not on PATH and is not installed system-wide.

### Player-contact set: every reported pair gets its own aftermath

- Root cause of seed 1's tick-1058 divergence: the core kept only ONE queued
  contact (`BtState.epend`, the lowest slot) and applied the enemy-side
  aftermath only for it, inside `if (taken > 0.0f)`. Retail defers one handler
  per reported pair (`area_2d_sw.cpp:213-243` delivers `area_entered` per
  monitored pair; `unit.gd:610-611` defers each), and the damage guard sits
  INSIDE the handler (`player.gd:425/535`), so an enemy whose hit the
  invincibility timer turned away still reaches `hitbox.hit_something`
  (`unit.gd:608`) and therefore `enemy.gd:321-322`'s decaying slow plus the
  pursuer reset (`pursuer.gd:94-99`).
- Measured consequence: at tick 1057 two baby_aliens overlap the player's
  Hurtbox. Retail applied the −10 `decaying_bonus_speed` to BOTH, so the second
  enemy's next command was 124 px/s instead of 134; the equal-mass enemy↔enemy
  pair solve then transferred +4.92 px/s on the contact normal to the first
  enemy, which is exactly the measured (0.064209, 0.051024) px single-frame
  difference. The core's single-slot rule gave the first enemy +10 px/s too
  much. Independent evidence: the player took exactly one damage event
  (hp 0.9 -> 0.8, max 10), the diagnostics' decay history for the partner is
  −115, −120, −115, −110, and there is no weapon-hit event anywhere near those
  ticks, so the −10 has no other producer.
- Fix: `BtState.e_contact[BT_MAX]` records every reported pair
  (`bt_player_contact_phase`); `bt_player_contact_apply` still damages only the
  lowest slot but runs the slow and the pursuer reset for every recorded one.
  The GPU probe mirrors it one byte per slot (no shared-word races).
- Effect: seed 1's first divergence moved from tick 1058 to 1173 (obs[41], the
  second enemy's relative x, 4.4e-5 px apart). Seeds 2 (810) and 3 (682) are
  unchanged. Regression: `tests/test_brotato_contact_timing.cpp` case [5]
  (two overlapping enemies: both slowed, exactly one damage event); reverting
  the fix makes exactly those two checks fail.
- Fixtures that queue a contact by hand (`tests/test_brotato_core.cpp` pursuer
  and movement-switch blocks, `tests/test_brotato_combat_phase_parity.cpp`'s
  serial-vs-parallel reconstruction) now set the reported bit alongside `epend`,
  mirroring what `bt_player_contact_phase` records. Their assertions are
  unchanged.

### Deferred shot: the frame's flush runs hurt draws before shot draws

- Second root cause, found independently: `weapon.gd:192-195` fires through
  `call_deferred("deferred_shoot")` for every Weapon. `flush_queries` runs
  before `SceneTree::iteration` (`main/main.cpp:2389-2406`), so the hurt's
  `call_deferred` is queued FIRST and the single FIFO flush
  (`scene_tree.cpp:603-611`) runs the hurt handler's two draws
  (`player.gd:302` dodge `randf`, `player.gd:440` hurt-sound pick) BEFORE the
  shot's four (accuracy `weapon.gd:353-355`, shooting-sound pick
  `ranged_weapon_shooting_behavior.gd:10`, per-projectile spread `:18`,
  `get_next_cooldown` `weapon.gd:315`).
- The core drew the shot inline in `bt_ranged_step` and applied the hurt later,
  i.e. the same six words in the opposite order. Both sides re-align at the end
  of the frame, so the ONLY visible symptom was the shot's cooldown draw: seed 2
  tick 792 assigned 51.2522 where retail assigned 49.1098, which the observer's
  `clamp(left/cooldown)` then hid until tick 810, and which moved the next shot
  from retail's 857 to the core's 859. Freeze length was never wrong: both are
  15 ticks (`bt_ranged_recoil_freeze_frames(0.1f) = 2k+1`, k=7).
- Fix: `BtState.wrng_pend[]/wrng_pend_rot[]` record the decision and
  `bt_ranged_flush()` fires it in the flush phase, immediately after
  `BT_CONTACT_APPLY_PHASE` in `bt_core_step`. Stats and the weapon origin are
  re-read at flush time, as the source's `shoot()` does.
- Measured: seed 2 tick 810/811/812 now read 0.981059313 / 0.95978272 /
  0.938506126 against retail's 0.981059 / 0.959783 / 0.938506, and the next
  shot is 857. Seed 2's first divergence moves from tick 810 to tick 854
  (obs[35], the nearest enemy's x, ~0.016 px). Seeds 1 (1173) and 3 (682) are
  unchanged.
- Melee has the SAME deferral in the source (`weapon.gd:192-195` is the shared
  base class) but assigns its cooldown inline when the swing starts
  (`bt_melee_*` -> `bt_wfx_next_cooldown`, brotato_weapon_melee.h:897). The
  header documents "the deferred-shoot frame no longer exists" as a deliberate
  choice; that note is contradicted by the source and should be revisited with
  the same `wpend` pattern once a melee trace is available to validate it.
- Tests: `tests/test_brotato_weapon_ranged.cpp` and
  `tests/test_brotato_player_weapon_effects.cpp` drive the module directly, so
  their fixtures now call a `ranged_frame()` helper (`bt_ranged_step` +
  `bt_ranged_flush`), which is what the real frame does; their assertions are
  unchanged. A new case in the ranged test is the regression: two identical
  states, one with a queued contact, must produce DIFFERENT cooldown draws
  because the hurt's two draws precede the shot's four. With the old inline shot
  exactly that check fails.

### Deferred melee swing (same flush, slot order)

- The deferral is not ranged-only: `weapon.gd:192-195` is the shared Weapon base,
  so a melee swing's draws belong in the same flush. Landed as
  `bt_melee_begin_swing` (decision, sets `wpn_melee_pending`) plus
  `bt_melee_flush_slot` / `bt_melee_flush`, and `bt_core_step` now runs ONE
  slot-ordered flush pass (`brotato_core.h:7462-7479`) that dispatches per slot:
  a slot holds exactly one weapon, so "ranged then melee, per slot" degenerates
  to plain ascending slot order, which is what retail's tree-order
  `_physics_process` walk plus its `call_deferred` FIFO produce.
- Why order matters here: seed 1 carries a MIXED loadout (measured from the
  traces: `present_i = obs[79+8i] != 0`, `kind_i = int(round(obs[79+8i+2]))`
  → seed 1's dominant table is melee at slots 0,1,3 and ranged at 2,4,5; seeds 2
  and 3 are all-ranged). A ranged-then-melee two-pass order would draw
  ranged-before-melee and diverge on seed 1.
- Regression: `tests/test_brotato_weapon_melee.cpp::test_melee_deferred_swing_order`
  (two identical states, one with a queued contact). Fixed: `wpn_cd[0]`
  45.6530876 vs 44.9748764. Deferral reverted: both 44.9748764 (exactly one
  check fails). Melee 182/182 and ranged 168/168 pass with the fix.

### Contact narrowphase: support axis and frames

- Root cause of seed 1's first raw difference (tick 1091, enemy @Enemy@731,
  x 497.766479 vs retail 497.766266 = ~7 ULP): the engine **re-normalizes the
  SAT axis** before building the circle supports
  (`collision_solver_2d_sat.cpp:327` and `:341`:
  `shape_A->get_supports(transform_A->basis_xform_inv(-best_axis).normalized(), …)`),
  while the core passed `best_axis` (the TEST_POINT axis
  `bt_v2normalized(ca - cb)`, measured |axis| = 0.99999994, i.e. not exactly
  unit) straight into `bt_v2mul(axis, radius)`. For a near-tangential
  circle↔circle pair the two contact points are a catastrophic cancellation
  (~20 px points differing by ~0.005 px), so that 1 ULP of support error becomes
  a 3.56e-4 rad error in the contact normal — measured independently by scanning
  the contact angle, which reproduces retail's post-solve velocity at
  δ = +3.57e-4 rad — and a 0.1% impulse error, i.e. 2.13e-4 px of position
  error. FIXED in `brotato_physics.h` (the supports now use
  `normalize(±best_axis)`, and the rectangle branch is passed the same
  normalized axis). Wall pairs and any pair whose axis is already an exact unit
  vector are bit-unchanged.
- Seed 2's tick-539 residual is NOT the narrowphase, and the earlier "retail's
  normal there is exactly (0,-1)" premise is retracted as a trace-semantics
  misreading. Measured on the pinned engine with the exact retail geometry (both
  wall decompositions, the circle CHARACTER body at (565.629456, 1517.54846),
  r=22, shape offset (0,-3)): the engine reports
  `local_pos=(565.629455566,1536.548461914)`,
  `local_normal=(-0.000111284,-1)`,
  `collider_pos=(565.629394531,1536.0)` — i.e. the engine's own closest point is
  1 float32 ULP below the support's x, exactly as the core computes it, and not
  `(0,-1)`. Independently: row-T `body_velocity` equals row-(T-1) `command`
  bit-identically, so a row's "x preserved, y zeroed" describes the PREVIOUS
  step's normal; step 538's normal is exactly (0,-1) and the core already
  matches it, while step 539's impulse `(+0.004845,-18.819945)` is a tilted
  normal `n.x/n.y = -2.5744e-4` on both sides. No (frame, support order,
  alignment) combination tried reproduces all seven measured impulses, so the
  endpoint-order idea was rejected rather than guessed into the code. The
  remaining seed-2 discrepancy is therefore downstream of the contact data:
  re-derive the acceptance criterion from the per-step impulse relation
  (`bodyv(row S+1) - cmd(row S)`) before changing anything.
- Both of these are the same *class*: a 1 ULP contact-point difference amplified
  by a small penetration or a near-tangential pair. Neither is a wider tolerance
  question and neither is allocator-dependent.

- Verdicts for the three first-raw (float32-exact) differences, each measured
  against the retail diagnostics rather than inferred:
  - **seed 3, tick 293 (y, 1 ULP)** = the binary64 `decaying_bonus_speed`
    accumulator. GDScript keeps it in binary64 and steps it by
    `60 * (double)(float32)1/60 * 5` = 5.0000002607703209 per tick; the core
    stepped an exact 5.0f in a float32 field, so after ~30 frames the move-speed
    scalar was one float32 ULP low and the dominant command component and the
    integrated position each moved 1 ULP. Independently reconstructed from
    retail's own printed column: `-203 @253 -> -2.99999 @293` is 40 steps of
    5.00000026. Fixed (`bt_decay_t`, `BT_DECAY_STEP_*`, binary64 `bt_move_speed`
    narrowed once in `bt_move_input`, `bt_decay_t edecay[BT_MAX]`).
  - **seed 1, tick 1091 (x, ~7 ULP)** = the un-normalized SAT axis in the circle
    supports (see the narrowphase section above). Fixed.
  - **seed 2, tick 539 (x and y, 1 ULP each)** = world-space vs shape-local
    contact generation frames (same section). Being made faithful.
  - A scout confirmed the decay fix alone does NOT explain seeds 1 and 2 at those
    ticks: there the bias is below half an ULP of the move speed, so the
    binary64 model and the float32 model produce a bit-identical speed scalar.

### Remaining replay divergences (measured, not explained away)

- Current first RAW (float32-exact) differences, nearest enemy vs the
  diagnostics in `~/brotato_eval/parity_closure/full_enemies{1,2,3}.jsonl`:
  seed 1 tick 1091 x (2.1e-4 px, ~2 ULP); seed 2 tick 539 x (6.1e-5, 1 ULP) and
  y (1.2e-4, 1 ULP); seed 3 tick 293 y (1.2e-4, ~1 ULP). The tolerance-crossing
  ticks are much later (1173 / 854 / 682) because the difference is one ULP of
  the position and only grows through `normalize()`-based steering. So what
  remains is the same *class* of defect the wall contact had: a single rounding
  step somewhere in the enemy's per-frame motion, not a behavioural difference.
  Reproduce with `~/nv_tmp/parity_close_probe.cpp` (build against the current
  core) and compare the nearest enemy's position as float32, not as text.
- Seed 3, tick 682, obs[37]: every enemy position matches exactly, and both
  sides have killed exactly one enemy — but a *different* one. Retail kills the
  enemy at (42.675, 1514.066) = `@Enemy@740`; the core kills the one at
  (94.592, 1514.681), the *older* instance `@Enemy@733`, because the core
  orders simultaneous victims by ascending `e_object_uid`
  (`brotato_weapon_projectiles.h:960-1015`).
- Verdict after source + measurement: retail's order here is not reproducible in
  principle. `RID::operator<` compares the raw `RID_Data*` of the
  `Area2DSW`/`Body2DSW` allocation (`core/rid.h:70-72`, pointers mode is the
  build default), every stage that can reorder simultaneous victims is keyed by
  a heap address or by LIFO insertion (monitor queue `SelfList::add` push_front,
  `core/self_list.h`; `Map<Element *, PairData *>` in the hash-grid broadphase),
  and repeated identical runs produced **7 distinct traces in 12 runs** (3
  different `area_entered` orders in 4 BVH runs). Nothing in that chain is keyed
  by instance id, slot, distance or creation order. ASLR alone does not flip it
  (a uniform heap-base translation preserves order); the allocator's free/reuse
  history does.
- Consequence for comparison: the existing captures — including the seed-3
  reference — were recorded with `damage_resolution.enabled=false`, i.e. the
  vanilla `BROTATO_RL_ORDER_HURTS=0` path, whereas the core implements the
  deterministic instance-id order that the bridge's `ORDER_HURTS=1` diagnostic
  produces. The core is not answering the retail question at this frame; it is
  answering the deterministic one. `EVAL.md:92-99` already documents that
  `ORDER_HURTS=1` captures "are not retail performance evidence".
- Decisive measurement (RUN): re-captured seed 3 with `BROTATO_RL_ORDER_HURTS=1`
  and compared at tick 682. Under the deterministic ordering
  (`mod_main.gd:_hurt_before`, `rl_cfg.gd:183`: ascending (victim instance id,
  hitbox instance id) — the same rule the core implements at
  `brotato_weapon_projectiles.h:960-1015`), **4/4 captures across two packs kill
  `@Enemy@733`, the core's victim, and agree with the core to max |Δ| = 9.01e-06
  with zero fields over tolerance**. The `ORDER_HURTS=0` reference kills
  `@Enemy@740` instead. So this residual is a capture-convention difference, not
  a core defect.
- The reference's victim is confirmed to be a *sample* of a non-reproducible
  order, by direct measurement rather than inference: two identical
  `ORDER_HURTS=0` runs on the same pack/engine/actions disagree at row 682 and
  choose different victims (1200 vs 1105 rows; 423 rows differ). Also, one
  `ORDER_HURTS=1` run emitted `@740` first at tick 681 (so vanilla would have
  resolved `@740`) yet still resolved `@733` — its takeover counters
  (`units_taken_over=17`, `hurts_resolved=31/32`) confirm the flag took effect.
- The new captures' own first divergence is ticks 714-718 (|Δ| 1.1-1.6e-05),
  i.e. the float-order class handled above, with **0 applied-action mismatches**.
  Artifacts: `~/nv_tmp/order_hurts_seed3/` (REPORT.txt, run_{h1,h1b,h1full,h0,h0b,oldA,oldB}.log,
  packs `126da306…` fresh and `2d27250e…` = the reference pack).
- Do not special-case tick 682 and do not widen tolerances.
- Seed 2, tick 854, obs[35]: after the deferred-shot fix the first difference
  is no longer the weapon clock. It is the nearest enemy's relative x, ~0.016 px
  apart, with every selected enemy listed at the same printed position and the
  player bit-identical; not yet root-caused.
- Seed 1, tick 1173, obs[41]: the tick-1058 contact-set divergence above is
  resolved. The new first difference is the second-nearest enemy's relative x,
  4.4e-5 px apart (obs[41] = 35 + 6, i.e. enemy 2 field 0). Retail's
  `body_velocity` lags its own `command` by one row throughout, which is engine
  timing, not a core error; no root cause established for this residual yet.

### Policy transfer recipe (train -> export -> play in the real game)

- Config: `config/brotato.ini` (Demon, danger 5, endless) is what `./puffer train`
  and `./puffer eval` load by default; policy dims `hidden_size = 256`,
  `num_layers = 2`; core schema is `BT_OBS_SIZE` floats (161) and
  `BT_ACTIONS = 31` (brotato_state.h:318).
- Build the GPU trainer: `env TMPDIR=~/nv_tmp ./build.sh brotato --cu` (the
  existing `./puffer` is the CUDA build; back it up first). Measured: ~8 min on
  24 cores, and the rebuilt binary's config smoke passes.
- Smoke (proves the loaded config is really Demon, not Bull):
  `./puffer train --headless --base.run_id=smoke --base.log_dir=/tmp/smoke/logs
  --base.checkpoint_dir=/tmp/smoke/ckpt --train.total_timesteps=8192`, then check
  `character = demon`, `starting_weapon = weapon_ghost_scepter`, `endless = 1`,
  `gamma = rw_gamma = 0.999` in `/tmp/smoke/logs/brotato/smoke.ini`.
- Train: same command with a real budget and a real `--base.checkpoint_dir`; the
  trainer writes `puf_save_weights` checkpoints (float32, registration order,
  8-float aligned) into that directory.
- Export: `python3 ocean/brotato/policy/export_policy.py --checkpoint <ckpt.bin>
  --output <artifact.json> --hidden 256 --layers 2 --actions 31` (omit
  `--obs-size` to take the live core width, or pass 161 to pin it; the exporter
  rejects any other width).
- VERIFIED on this machine (smoke, not a real run): one epoch is 524288
  transitions (4096 agents x horizon 128); a budget below that produces no
  checkpoint at all, so use >= 1e6 for any smoke. `./puffer train --headless
  --base.run_id=exportsmoke --base.log_dir=/tmp/ck_smoke/logs
  --base.checkpoint_dir=/tmp/ck_smoke/ckpt --train.total_timesteps=1000000`
  wrote `/tmp/ck_smoke/ckpt/brotato/exportsmoke/0000000000524288.bin` in ~1 s and
  printed the metric table (perf 1.000, score 5.750, episode_length 535).
- Export VERIFIED on that checkpoint:
  `python3 ocean/brotato/policy/export_policy.py --checkpoint <bin> --output
  /tmp/ck_smoke/policy.json --hidden 256 --layers 2 --actions 31` wrote a
  2.4 MB artifact reporting `format pufferlib-brotato-policy v1`,
  `layout obs=203 hidden=256 layers=2 actions=31`, `core schema obs=203
  matches=True`. NOTE: the live core schema is **203**, not the 161 quoted in
  earlier handoff revisions.
- Play that artifact in the real game (the item-10 command):
  `python3 ocean/brotato/bridge/eval_game.py --policy /tmp/ck_smoke/policy.json
  --action-source policy --seeds 1 ...` — eval_game.py:2531 passes it to the
  launcher as `BROTATO_RL_POLICY_ARTIFACT` and sets `BROTATO_POLICY=1`, so the
  game runs the trained policy and the harness reports the game-side score.

### Coverage beyond Demon + ghost scepter (7 new captures)

Captured with `eval_game.py --action-source script --seeds 1 --max-seconds 180
--game-only` and `BROTATO_RL_ORDER_HURTS=1` (pack `550f7a65…`), then replayed
through the CPU core with atol=rtol=1e-5. All captures exited 0 and every row
was accepted at strict tick order.

| profile | trace (under `~/nv_tmp/`) | ticks | first divergence |
|---|---|---|---|
| Knight + `weapon_knife_1` (melee) | `coverage/run_melee_1/…/rl_trace.melee_1.jsonl` | 898 | tick 215 obs[37] game=1.0 sim=0.0 |
| Knight + `weapon_sword_2` | `coverage_shop/run_knight_1/…` | 1038 | tick 172 obs[82] game=1.0 sim=0.0 |
| Boss, `--start-wave 20` (predator tick 63, invoker tick 66, max_hp 30713 both) | `coverage/run_boss_1/…` | 5639 | tick 262 obs[70] game=3.2 sim=0.0 |
| Shop, script default (6 shops, 0 buys) | `coverage/run_shop_1/…` | 10800 | tick 172 obs[82] |
| Shop + `SCRIPT_SHOP_ACTIONS=0,8` (0 buys, 1 failed) | `coverage/run_shopbuy_1/…` | 10800 | tick 172 obs[82] |
| Shop + purchases (`ACTIONS=3 SHOP=0,8 HOLD=1`, 4 buys) | `coverage_buy/run_shopbuy2_1/…` | 10800 | tick 257 obs[82] |
| Bull, weaponless (Bull has no weapon slot) | `coverage_bull/run_bulls_1/…` | 10800 | tick 519 obs[41] game=-0.010815 sim=-0.0108257 |

- These diverge far earlier than the Demon endless traces (172-519 vs 854-1173)
  and they are NOT ULP-scale: obs[82] is weapon slot 0's remaining-cooldown term
  reading 1.0 in the game against 0.0 in the core, i.e. the game still has the
  weapon mid-cooldown where the core has it ready. That is a systematic weapon
  CLOCK difference in the campaign profiles, and it is the next thing to
  root-cause — it is not explained by the deferred-shot fix, the melee deferral,
  the decay fix, or the contact work.
- The landed melee deferred-swing change is observation-neutral on all nine
  traces held (including the melee one), so none of these captures validate it;
  its regression test is the evidence it currently rests on.
- Shop-phase parity is still evidenced only by the pre-existing Demon
  `script_shops` capture (7 buys, first divergence tick 1415 obs[45]), because
  the earliest shop in the new captures (tick 1319) lands after their first
  divergence.
- `BROTATO_RL_ORDER_HURTS=1` reproducibility horizon measured at ticks 3756 and
  4420 (a level-up-stall cascade), so those caps are "no divergence within the
  window", not parity.

### ULP work: what is fixed, what is measured, and what is still open

- Fixed and verified at the defect's own tick against the full-precision retail
  diagnostics (`~/brotato_eval/parity_closure/full_enemies{k}.jsonl`), not against
  the 6-decimal trace text:
  - **seed 1, tick 1091** (7 ULP in an enemy x): the circle supports now use the
    normalized SAT axis as the engine does. Measured 3/10 enemies off with a
    worst case of 7 ULP before, 0/10 off after.
  - **seed 3, tick 293** (1 ULP in y): `decaying_bonus_speed` is a binary64
    accumulator stepped by 60 * (double)(float32)1/60 * 5. Measured 1/4 off
    before, 0/4 off after, and the tick-293 command velocity narrows to the
    retail float32 exactly. Its float32 revert reproduces the defect, so the A/B
    is closed.
  - **seed 2, tick 539** (1 ULP in x and y): NOT the narrowphase. The pinned
    engine, given the exact retail geometry, reports the same 1-ULP-off closest
    point and the same tilted normal our core does, so our contact data is
    faithful there. The remaining candidate is downstream of the contact data;
    re-derive the per-step impulse relation before changing anything.
- Regression and its fix (found by bisect, not by inspection): my support-axis
  normalization was correct for `get_supports` but I also moved the MARGIN onto
  the normalized axis. The engine normalizes only for the supports
  (`collision_solver_2d_sat.cpp:326/343`) and applies the margin along the RAW
  axis (`:334` `+= -best_axis * margin_A`, `:351` `+= best_axis * margin_B`), so
  the normalized form flipped the A-side sign by 2*margin = 0.16 px on every
  contact that uses a margin — which is the player's circle sample in the motion
  query. Symptom: the player's x pinned against the wall for hundreds of frames
  and the replays first diverged at 844/439/426 instead of 1173/854/682. Fixed by
  keeping normalized supports and raw-axis margins; the 1173/854/682 baseline is
  restored and the isolated wall oracle stays bit-exact (2023.148803711).
- Also decided from the source and landed: the `esup` comparison uses the real
  decayed speed (`brotato_core.h`, `get_move_speed` is
  `max(0, speed + bonus_speed + decaying_bonus_speed)`), not the `0.0f` the code
  previously passed.
- Honest status of the headline metric: the three tolerance crossings are
  **unchanged at 1173 / 854 / 682**. The fixes above remove the specific
  differences they target, but a long tail of other differences reaches the
  tolerance first — e.g. with everything above landed, seed 3's first
  full-precision difference is now tick 135 (@Enemy@734, x 16.544888 vs
  16.5448837) and seed 1's is tick 1200 on the PLAYER (939.262268 vs 944.644348,
  the same retail pull/knockback the player never reproduces). Those are the next
  targets, not the ones just fixed.
- Measurement note: comparing against the trace's obs is only meaningful at the
  1e-5 tolerance, because the bridge prints observations at 6 decimals; exact
  float32 comparisons must use the diagnostics file (full precision) or the
  engine.

### Seed 1's remaining divergence is a cascade, not a separate defect

With every fix above landed, seed 1 matches the retail diagnostics exactly
through tick 1199 (player px/py identical to the last bit at 1194-1199) and then
at tick 1200 the retail player does NOT move where ours moves 5.382 px, after
which both are pinned at the floor. Retail's player is blocked starting one frame
earlier than ours; by 1200 the difference is 5.382 px = 1.35 frames of walking
(240 px/s / 60). The block is an obstacle whose position differs, and the first
enemy-level difference in this seed is the 4.4e-5 px at tick 1173 (obs[41]),
so the player's jump is downstream of that enemy difference, not an independent
player bug. Target the enemy difference at (or before) 1173, not the player.

### Seed 1's tick-1119 difference is the ordering convention, not a core defect

Measured directly (new capture, same bridge pack `126da306…`, same action file,
`BROTATO_RL_ORDER_HURTS=1`, 1800 ticks, CHECK OK, 0 input mismatches):

| run | victim at tick 1119 |
|---|---|
| vanilla reference `run_eval1` (OH=0) | `@Enemy@745` |
| core (ascending `e_object_uid`) | `@Enemy@731` |
| bridge with `ORDER_HURTS=1` | **`@Enemy@731`** — agrees with the core |

The simultaneous set is visible in the bridge's own event log: three enemies
(`27164`, `28062`, `28294`) entered the weapon hitbox area in one flush at
physics frame 1120, so the victim really is a precedence question — and the
ordered rule picks the same unit the core picks. So the earlier framing ("seed
1's gap is a cascade from a core defect at 1119") is corrected: the 1119 victim
difference is a capture-convention difference, exactly like seed 3's tick 682.
The same capture also settles seed 3: under `ORDER_HURTS=1` (`run_h1full`,
1248 rows) the core's first divergence moves off tick 682 to tick 715
(obs[45], 0.025 px).

What remains for seed 1 under the deterministic oracle is a fresh 1-ULP
difference: comparing the core against the OH=1 capture's diagnostics, the first
full-precision difference is tick 1162 on `@Enemy@745`'s **y**
(1500.913086 vs 1500.91296; 1 ULP at 1500 is 1.22e-4). Inputs at that tick are
identical — command `[239.484222, 46.725891]`, speed 244, speed_rand -6, decay
0, knockback 0 — and the frame has an active ENEMY-vs-ENEMY contact pair
(`[3,10]`) plus a wall contact (`[1,194]`), so this is the same class as the
earlier contact-frame fixes but on a dynamic-dynamic pair. That pair's A/B roles
come from the engine's broadphase creation order, which this core approximates
as lower-body-index-first; whether that approximation is the cause is the next
thing to measure, not to assume.

- Artifacts: `~/nv_tmp/order_hurts_seed1/` (run_s1h1, s1h1_enemy_diag,
  s1h1_enemy_diag.events, run_s1.sh), `~/nv_tmp/order_hurts_seed3/run_h1full/`.
- Replay acceptance must be run against `ORDER_HURTS=1` captures. Against the
  vanilla captures the crossings read 1173 / 854 / 682, but at least two of
  those are provably convention differences.

### Campaign weapon trigger: the first systematic (non-ULP) divergence

- Profile: `character_knight` + `weapon_sword_2`, script actions, campaign
  (`~/nv_tmp/coverage/run_knight_1/rl_out/rl_trace.knight_1.jsonl`, 1038 rows).
  The game's slot-0 cooldown resets (= shots) at ticks **172, 254, 337, 416,
  498, 575, 662, 739, 825**; the core fires at **173, 255, 338, 415, 497, 580,
  664, 745, 826** — ±1 frame at the boundary, then drift, because
  `get_next_cooldown()` draws a RANDOM cooldown, so a one-frame shift in *when*
  the draw happens moves every later shot.
- The decision terms, measured with one shared probe init
  (`~/nv_tmp/bt_probe_init.h` — every scratch probe must use it or the regime
  differs and you get a phantom divergence): at the END of tick 171 the core's
  `tdist` is 251.782 (> `max_range+50` = 250, so no fire in 172 — consistent
  with our own state), and at the END of 172 it is 245.981 (so we fire in 173).
  The game fires in 172, i.e. its decision saw a distance ≤ 250 at the START of
  172, when the player-to-enemy centre distance was 257.63.
- So the open question is precise: what distance does the game measure? The
  source measures from the WEAPON NODE's `global_position` to the target's Node
  position (`weapon.gd:243-254`), not from the player centre. Our `bt_melee_origin`
  puts the weapon at player+(0,+6) for this facing; ~4-6 px more offset toward the
  target would explain the frame difference. Measured, not inferred: the bridge's
  `BROTATO_RL_ENEMY_DIAG` dump now carries, per weapon, `global_position`,
  `max_range`/`min_range`, `targets_in_range`, `target_valid`, `target_dist`,
  `target_pos` and the player's `_current_movement`
  (`bridge/mod/.../mod_main.gd:1418-1447`), so a capture answers it directly.
- Probe-artifact warning (cost real time twice): the same tick had 4 enemies in
  one probe and 5 in another purely because one set `wave_ovr` and the other did
  not. The enemy set, not the code under test, was what differed.

### Fixed: melee `should_shoot` band test must truncate the distance to int

- Source: `weapon.gd:268-291 should_shoot` (shared by melee and ranged) tests
  `Utils.is_between(_current_target[1], min_range, max_range + 50)`, and
  `Utils.is_between(number: int, min_value: int, max_value: int, including := true)`
  (singletons/utils.gd:298-302) declares its arguments **INT**, so GDScript
  narrows the float distance toward zero *before* comparing.
- The ranged path already reproduced that with a C int cast and an engine
  verification (`brotato_weapon_ranged.h:630-640`); the **melee** path was still
  comparing floats (`brotato_weapon_melee.h:1206`), so a target a fraction of a
  pixel outside the band was rejected where the game accepts it.
- Measured on the retail Knight campaign capture (same pack, seed 1, script
  actions, `~/nv_tmp/knight_diag/harness1/`): at tick 172 the game's logged
  `_current_target[1]` was **250.195923** against `max_range` 200, and it fired
  (`int(250.195923) = 250 <= 250`); the core's float compare said
  `250.01 > 250` and waited. First three swings: game 172/254/337, core
  **173/255/338 before → 172/254/337 after**.
- Regression: `tests/test_brotato_weapon_melee.cpp::test_band_test_truncates_to_int`
  (a target 0.4 px outside the band must still swing-start; 1.4 px outside must
  not). Reverting only the int cast makes exactly that check fail. Suite: 187
  checks in that file, 0 failures.
- Instrumentation added (diagnostic only, no behaviour change): the bridge's
  enemy diag now carries, per weapon, `global_position`, `max_range`/`min_range`,
  `targets_in_range`, `target_valid`, `target_dist`, `target_pos` and the
  player's `_current_movement` (`bridge/mod/.../mod_main.gd:1418-1447`), which is
  what turned this from a guess into a measurement. `check_gdscript.sh` passes.
- Next divergence in that same capture, now at tick 182 obs[37] (nearest enemy
  hp fraction: game 1.0, core 0.0): our swing damages/kills a different enemy
  than the game's. That is the next class.

### Next class: melee hitbox window and in-window entry (measured, not yet fixed)

Same retail capture (Knight + `weapon_sword_2`, seed 1, script actions, pack with
the instrumented mod, `~/nv_tmp/knight_diag/harness2/` and `.../run_k2/`):

| | hitbox live window | first damage frame | enemy at that frame |
|---|---|---|---|
| game | 179-198 | **183** | `@Enemy@729` (1235.397, 969.028) |
| core | 180-199 | **182** | (1235.131, 973.236) |

- The game's own record is `hitbox_disabled` (the Hitbox's CollisionShape2D
  `disabled`, flipped by `_collision.set_deferred("disabled", …)` in
  overlap/hitbox.gd:105-110), logged per frame now in the bridge diag; the core's
  equivalent is `wpn_melee_hit_on[]`. So this is measured on both sides, not
  inferred from damage.
- Two things differ and they are NOT the same one frame: the window STARTS one
  frame later in the core (180 vs 179) while the damage lands one frame EARLIER
  (182 vs 183), i.e. the in-window entry is two frames apart (+2 vs +4 from the
  window start). Positions are bit-identical through 181 and the enemy moves
  ~4.2 px/frame, so the in-window difference is a ~4 px geometry difference, not
  a deferral: the hitbox rect/extents or its animated centre offset, or the
  enemy hurtbox radius, differs slightly. Source geometry for this weapon:
  `weapons/melee/sword/sword.tscn` — Hitbox `Collision` at local (-32, 0) with a
  RectangleShape2D of extents (112, 32), sprite at (24, 0).
- Do NOT change the window and the geometry independently without re-measuring:
  moving the window one frame earlier while leaving the entry as-is would put the
  damage one frame EARLIER still.
- Instrumentation to reuse: the diag's per-weapon `hitbox_disabled`,
  `sprite_position`, `tween_runtime`, `target_dist`; the core's `wpn_melee_hit_on`
  and `wpn_melee_phase` via the probe in `~/nv_tmp/melee_terms2.cpp`; and
  `~/nv_tmp/compare_weapon_decision.py` for decision-by-decision comparison.

### Fixed: a swing's overlap damages one frame later (the deferred Hurtbox handler)

- Source: every Hurtbox's `area_entered` is connected to a handler that
  `call_deferred`s the real damage (`unit.gd:610-611`), so an overlap seen in
  frame N damages in frame N+1's `MessageQueue` flush -- the same mechanism the
  player-contact path already models ("an overlapping static enemy damages one
  step late").
- Measured on the retail Knight capture using the game's own logged hitbox
  geometry, not inferred from damage: at tick 182 the game's rect (centre
  (1241.411, 876.213), rot 93.70 deg, half-extents (112, 32)) already contained
  the target's hurt centre (local (94.23, 0.20)) and the damage still landed at
  **183**.  The core damaged in the detection frame, so every melee kill was one
  frame early -- measured as the first divergence at tick 182.
- Fix: `bt_melee_queue_hit` records `[object uid, weapon slot, detection tick]`
  (`BtState.mhit_*`, 64 entries; overflow applies immediately so a hit is never
  dropped) and `bt_melee_mhit_drain` runs in the frame's flush, before the
  slot-ordered shot flush, delivering only entries whose stamp is older than the
  current tick.  Applied to the ENTITY KEYED ON THE OBJECT UID, because a
  recycled slot is a different unit.  `bt_melee_apply_hit` re-reads the weapon's
  stats, effect rows, origin and rotation at delivery time, as the source's
  deferred handler reads the live state.
- Verified: the overlap queues at 182 with the target still at 4 hp (`mhit_n=1`)
  and the damage lands at 183 -- the retail frame.  The capture's first
  divergence moved **182 -> 267**.  Across the three Demon traces nothing moved
  (1173 / 854 / 682), which is the expected blast radius: those weapons are
  ranged.
- Regressions: `test_melee_hit_is_deferred_one_frame` (the overlap frame must not
  damage; the next frame must) -- reverting the queue makes exactly its two
  checks fail -- and the melee fixture now advances the tick and drains the flush
  before the `_physics_process` pass, which is what the real frame does.

