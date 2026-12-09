# Roadmap

Phased; each phase ends with an observable acceptance test. Rough timeline for
one engineer with CUDA familiarity. Oracle work is non-negotiable and first.

| Phase | Deliverable | Acceptance | Est. |
|---|---|---|---|
| **M0** | Instrumented real game (decompile → mod): RNG logs, stat goldens, replay traces | Logs generated for sweep of seeds/builds | 3–5 d |
| **M1** | C core sim + stats engine + data-table generator | L1/L2 tests green; random policy completes episodes | 1–2 w |
| **M2** | PufferLib emulation wrapper + PPO skeleton | 500+ envs; 20k+ steps/s; no hangs | 2–3 d |
| **M3** | Scripted shop + movement training | D0 win rate ≥50% (100 seeded runs) | 1–2 w |
| **M4** | Danger ladder → D5 | D5 win rate ≥50% | 2 w |
| **M5** | Learned shop (combat frozen) | Full-run autonomous win rate parity vs scripted shop | 2 w |
| **M6** | CUDA port of Tier-A env | Same-seed diff vs oracle within contract; 500k+ steps/s | 2–4 w |
| **M7** | Character curriculum; domain randomization | ≥10 characters D5; transfer test in real game | 2–3 w |
| **M8** | Real-game transfer deployment (mod bridge) | Trained policy wins real-game seeded runs at parity | 1 w |

## Sequencing rules

1. **No Tier B (CUDA) before Tier A (C) passes L1–L3.** C is the oracle; kernels
   are written against C, never against GDScript.
2. **No learned shop before movement wins D0.** Credit assignment needs a
   competent enemy-facing policy to measure against.
3. **No full 62-character training before 3–5 characters pass.**
4. Game patches: regenerate goldens + traces; re-run L1–L3; a failing test blocks
   any training run.

## Open questions (tracked here until decided)

- Exact weapon/class pools per character — from decompiled data, not wiki.
- Frame-skip value that preserves wave difficulty curve (4 vs 6 vs 8).
- Whether shop autos (combine, auto-equip) run on host side or in-env.
- Naming for the C/CUDA project (placeholder: `cristal`, `potato-sim`).
- Repo/ToS posture: sim owns no game assets; data-driven tables regenerated locally.

## Outcome Summary (Achieved)

- **M0–M1 (Oracle & Bridge):** Full `247`-item / `77`-weapon / `66`-enemy C/CUDA parity core (`Pufferlib/ocean/brotato/`) + headless Godot 3.7 mod (`rlbridge-headlessrl`) with `74+` automated parity tests.
- **M4–M6 (`brotato_fast` SoA GPU Engine + Learned Shop):** `3.7M` env steps/s (`7.4M` FPS at `K=2`, `4,096` envs on a single RTX 5070) with a `612.5K`-parameter `D=32` Count-Aware DeepSets + `L=2` MinGRU + `6`-head Pointer-Network Decoder + Decoupled Critic (`35.08` mean wave, `84.4%` Danger-5 win rate in sim).
- **M8 (Zero-Shot Real-Game Transfer):** **`22.63` mean wave**, **`100%` (`8/8`) Wave 11 Elite clear**, **`50%` (`4/8`) full Danger-5 Campaign/Endless victory**, and **Wave `35` (`12,722` kills)** inside unmodified retail Godot 3.7 via `eval_game.py` + `gdnative_policy.cpp`, plus live browser WebAssembly deployment at [ilya.as/brotato](https://ilya.as/brotato).