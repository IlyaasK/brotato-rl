# brotato-rl

A high-throughput C/CUDA reinforcement-learning environment, custom entity-recurrent policy architecture, and real-game evaluation bridge for **Brotato** (**Demon · Danger 5 · Endless Mode**), built on [PufferLib 5.0](https://github.com/PufferAI/PufferLib).

**Live interactive browser demo (WebAssembly + 100B policy):** **[ilya.as/brotato](https://ilya.as/brotato)**

---

## Results (100B Timesteps · Single RTX 5070)

Trained end-to-end from scratch on a single NVIDIA RTX 5070 (12 GB VRAM) at **3.7M env steps/s** (`7.4M` physics frames/s at `K=2` action repeat across `4,096` GPU-resident environments) using Muon + AdamW, consumed-head PPO masking, and `L=2` MinGRU BPTT (`horizon = 128`).

| Evaluation Environment | Mean Wave | Danger-5 Win Rate (`W20+`) | Wave 11 Elite Clear | Peak Wave | Peak Kills |
|---|---|---|---|---|---|
| **`brotato_fast` C/CUDA Simulator** (64 episodes) | **35.08** | **84.4%** | **96.9%** | **Wave 52** | **22,600+** |
| **Unmodified Retail Godot 3.7 Game** (8 fixed seeds, headless bridge) | **22.63** | **50.0%** (`4/8` wins; `6/8` reach W20) | **100.0%** (`8/8`) | **Wave 35** | **12,722** |

Zero-shot inside the real retail Godot 3.7 binary, the policy autonomously executes the **Durandian Demon Endless** strategy:
1. **1-HP Ghost Scepter Farming (Waves 1–9):** Spends Max HP down to `1 HP` in early shops to stack 6 Ghost Scepters and Economy/Harvesting items (`Crown`, `Bag`, `Piggy Bank`, `Hunting Trophy`, `Garden`, `Dangerous Bunny`, `Recycling Machine`), farming `+30` to `+80` permanent Max HP per wave while dodging bullet hell at 1 HP.
2. **Item-Pool Thinning & Fish Hook Cursing:** Uses `Ban` tokens on low-value items to concentrate the Tier III/IV shop pool and `Lock`s high-leverage items (`Padding`, `Tardigrade`, `Giant Belt`, `Spicy Sauce`, `Anvil`, `Pearl`) so `Fish Hook` curses them before purchase.
3. **Endless Transition (Waves 20–35+):** Converts banked Materials (`50% Gold -> +1 Max HP per 13 Gold` + `Padding`), combines into high-tier ranged AoE (`Potato Thrower`, `Obliterator`, `Nuclear Launcher`, `Sniper Gun`, `Ghost Scepter IV`), and kites dual Wave-20 Bosses and Wave-30+ Endless Elite hordes behind `Tardigrade` hit-nullification charges.

---

## Repository Layout

Game files (`.pck` packs, sprites, fonts, audio, decompiled GDScript, and Steam data) are **not** included in this repository. You need your own retail copy of Brotato (and the Abyssal Terrors DLC for real-game evaluation).

- **`Pufferlib/ocean/brotato_fast/`** — **3.7M SPS GPU Training Engine, Custom Policy, & WebAssembly Demo**
  - `brotato_fast_state.h` / `brotato_fast_core.h`: Compact `~5 KB` state (`BtFastState`) and CPU reference core implementing all `247` items, `77` weapons, `66` enemy/elite/boss types, Demon Max-HP currency, retail wave gold-drop decay, `Lock`/`Ban`/`Curse`/`Combine` shop mechanics, domain randomization (`dr=1`), and Endless archetype curriculum (`W1` + `W12–W150`).
  - `brotato_fast_gpu.cuh` / `brotato_fast.cu`: Structure-of-Arrays (`BtfSoa`) CUDA backend captured inside 4 CUDA-graph kernels (`interwave`, `combat`, `weapon_proj`, `observe`) with deterministic `2×` BF16 bitwise reproducibility and zero `compute-sanitizer` errors.
  - `brotato_fast_net.cu` / `brotato_fast_net_cpu.h` / `brotato_fast_policy.cu`: **612.5K-parameter** custom network:
    - **Observation (`224` floats):** `56` ego/wave/economy scalars + `4 × 10` shop/level-up/crate offer tokens + `6 × 6` equipped weapon tokens + `96` (`4 × 3 × 8`) ego-centric polar threat/projectile/loot radar + `16` key item counters.
    - **Encoder:** Shared `D=32` Item/Weapon/Stat embedding lookup + **Count-Aware DeepSets `[Max || ScaledSum]`** (`max` + `1/sqrt(N)` sum pooling over owned items & weapons) + dedicated Shop/Weapon/Radar towers → `256`-dim LayerNorm representation.
    - **Core:** `2`-layer, `256`-hidden **MinGRU** parallel-scan recurrent state across waves and shops.
    - **Decoder:** `6`-head factored action space `ACT_SIZES = {18, 4, 4, 4, 4, 6}` (`18` phase-masked verbs + bilinear **Pointer-Network** target heads for `Buy`, `Lock`, `Ban`, `Level-Up`, and `Combine/Recycle`) with consumed-head PPO gradient masking, interwave-only `verb_eps` exploration, and a **Decoupled 2-Layer GELU Value Critic**.
  - `brotato_fast_web.cpp` / `web_shell.html` / `web_build.sh`: Standalone 60 FPS Raylib 5.5 + Emscripten WebAssembly app powering [ilya.as/brotato](https://ilya.as/brotato) (falls back cleanly to vector shapes when built without extracted retail art).
- **`Pufferlib/ocean/brotato/`** — **Bit-Exact C/CUDA Parity Oracle**
  - Frame-by-frame C/CUDA reimplementation of Brotato's GDScript & Godot 3 physics/RNG (`brotato_core.h` + `brotato_*.h`), verified by `74+` unit & trace-replay tests (`Pufferlib/tests/*brotato*`) and documented in [`Pufferlib/migration/HANDOFF.md`](Pufferlib/migration/HANDOFF.md).
- **`Pufferlib/ocean/brotato/bridge/`** — **Real-Game Godot 3.7 Evaluation Mod (`rlbridge-headlessrl`)**
  - Runs the unmodified retail game headlessly, constructs live `203`-float (`brotato`) or `224`-float (`brotato_fast`) observations + `40`-logit factored masks, injects all combat and shop/ban/lock/combine actions through the game's own handlers, and logs per-frame JSONL traces (`eval_game.py`, `replay_cpu.py`, `build_mod_pck.py`).
- **`Pufferlib/ocean/brotato/policy/`** — **Checkpoint Exporter & Native GDNative Inference**
  - `export_policy.py`: Exports PufferLib `.bin` checkpoints (`--fast-v46` / `--fast-v47` or legacy `--actions 31`) to JSON with SHA-256 weight verification.
  - `gdnative_policy.cpp` & `brotato_policy.gd`: In-process C++ GDNative (`libbtpolicy.so`) and GDScript policy runners for real-game evaluation at `20×` real-time speed.
- **`Pufferlib/config/brotato_fast.ini`** — Full `100B`-step training configuration.
- **`docs/`** — Original research survey, architecture design, fidelity contract, and roadmap notes.

---

## Quickstart

### 1. Build & Train `brotato_fast` (CUDA)

```sh
cd Pufferlib
./build.sh brotato_fast --cu                      # Builds CUDA trainer -> ./puffer
./puffer train --base.config=config/brotato_fast.ini --base.run-id=demon_endless --headless
```

### 2. Export Policy & Evaluate in Real Retail Brotato (Godot 3.7)

Requires Godot `3.7-dev` (commit `0a9011743`) and your own retail `Brotato.pck` patched via `build_mod_pck.py`:

```sh
cd Pufferlib

# 1. Build the fast C++ GDNative policy library for Godot 3
g++ -O3 -shared -fPIC -std=c++17 \
    -Iocean/brotato_fast ocean/brotato/policy/gdnative_policy.cpp \
    -o ocean/brotato/policy/libbtpolicy.so

# 2. Export a trained checkpoint (.bin -> .json)
python3 ocean/brotato/policy/export_policy.py \
    --checkpoint checkpoints/brotato_fast/demon_endless/<ckpt>.bin \
    --output build/demon_policy.json \
    --fast-v47

# 3. Run 8 seeded Danger-5 Endless games inside real Godot 3.7
python3 ocean/brotato/bridge/eval_game.py \
    --policy build/demon_policy.json \
    --action-source policy \
    --character character_demon \
    --weapon weapon_ghost_scepter \
    --danger 5 --endless \
    --seeds 1,2,3,4,5,6,7,8
```

### 3. Build the Interactive WebAssembly Demo

Requires Emscripten (`emcc`). Without proprietary game art, the demo compiles out-of-the-box and renders clean vector shapes; if extracted retail sprites and `policy_v46.bin` are staged in `Pufferlib/build/brotato_web_assets/`, `web_build.sh` packs them automatically:

```sh
cd Pufferlib
./ocean/brotato_fast/web_build.sh
python3 -m http.server 8080 -d build/web/brotato_fast
```

### 4. Bit-Exact Oracle & Test Suite (`ocean/brotato`)

```sh
cd Pufferlib
./build.sh brotato --cu
BROTATO_TEST_NO_CUDA=1 tests/run_brotato_tests.sh
```
