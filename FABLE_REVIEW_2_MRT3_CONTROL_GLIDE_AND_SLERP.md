# Fable Review Dossier 2 of 3 — MRT3 Live Control Surface, Dual-LFO Modulation, Smooth Switch & 768-d MusicCoCa SLERP

**Date:** 2026-12-30  
**Target Scope:** Real-time Hello A2A steering architecture across `mrt3-goose/clients/java/mrt-core` (`MrtDriver`, `GlideEngine`, `KnobGlideEngine`, `MrtProfiles`, `MrtConsoleSnapshot`), `mrt-ui` (`MrtConsolePanel`), and `src/mrt3_goose/prompts/server.py` (Prompt Roulette live 768-d MusicCoCa SLERP morphing).  
**Companion Dossiers:**
- [FABLE_REVIEW_1_REAL_LOOPS_AND_HARMONIC_DSP.md](FABLE_REVIEW_1_REAL_LOOPS_AND_HARMONIC_DSP.md) (Real Loops Pipeline, Beat-1 DSP, Live Time-Stretch & Section Audio Prompts)
- [FABLE_REVIEW_3_PRACTICE_STUDIO_ARCHITECTURE_AND_UX.md](FABLE_REVIEW_3_PRACTICE_STUDIO_ARCHITECTURE_AND_UX.md) (Practice Studio v2 Architecture, Live Chords/Embellishment Deck, Studio Profiles & Phase 2 Roadmap)

**How to Review This Document:** Please critique like a real-time generative-audio scientist and concurrent-systems engineer. Focus on (1) MRT3/SpectroStream sampling & KV-cache dynamics under `Groove Lock`, `Creativity Glide`, and `Auto` role hysteresis, (2) discrete `k=4` RVQ quantization geometry during 6–25s MusicCoCa SLERP morphs, and (3) multi-writer concurrency/ordering bugs across Java LFOs, `MrtConsolePanel` preset dip/bloom, Python SLERP worker threads, and `MrtConsoleSnapshot` restore over Hello A2A's `:62422` HTTP bridge.

---

## 1. System Context & Hardware Envelope

- **Target Inference Engine:** Prebuilt `MRT3 - Hello A2A.app` running 8-bit quantized MLX adapters (`mrt3_goose_cotter26_r64_drop0_s0400_b8`, `mrt3_spafford26_depth_r64_drop0_s0400_b8`, `s2400_b8`, etc.) on an Apple Silicon **MacBook Pro M5 Pro (24 GB)**.
- **GPU Budget:** At `batch = 1` (**Improved Mirror** strictly OFF), 8-bit MLX sustains **`~30.4 ms busy / 40.0 ms`** frame budget (`0` resyncs over 30s). Enabling `batch = 2` (`MIRROR_MODE=1`) blows the 40 ms deadline.
- **Control Surface Contract (`HelloA2aController.mm` via `:62422` loopback bridge):**
  - All musical sampling/CFG/gain knobs (`Temperature`, `Top-K`, `Coherence`/`dad_alpha`, `Input Strength`, `Input Gain dB`, `Style Strength`, `Style Depth k`, `Role Strength`, `Target Role`) are **lock-free atomics** applied on the next 40 ms frame with zero KV-cache reset and `0 ms` extra GPU cost.
  - `selectPreset(id)` reads `a2a_presets/<id>.json` fresh from disk on every call (`HelloA2aController.mm:1575`), allowing dynamic rewriting of hidden stepping-stone preset slots (`glide_roulette_morph_a/b` → `roulette_live`).
- **Test Coverage:** `mvn -f clients/java/pom.xml test install` — **31/31 passing** (`27` `mrt-core` + `4` `mrt-ui`); `uv run pytest tests/test_prompt_sampler.py tests/test_train_loop.py` — **17/17 passing**.

---

## 2. Realtime Knob Profiles, `Groove Lock`, & Dual-LFO Architecture

### 2.1 Six `batch=1` Realtime Profiles & `Groove Lock` (`MrtProfiles.java`, `365` lines)

| Profile | Temp | Top-K | Coherence (`dad_alpha`) | Input Str | Input Gain | Style Str | Style `k` | Role Str | Roles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`Tight Pocket`** | `0.92` | `20` | `1.00` | `1.20` | `0 dB` | `1.40` | `4` | `3.60` | `B+D+K` |
| **`Live Default`** | `1.00` | `30` | `1.00` | `1.20` | `0 dB` | `1.40` | `4` | `3.60` | `B+D+K` |
| **`Dynamic Jam`** | `1.06` | `45` | `0.97` | `1.10` | `0 dB` | `1.20` | `4` | `1.50` | `Auto (-1)` |
| **`Type-II Space`** | `1.18` | `70` | `0.92` | `0.90` | `-3 dB` | `0.90` | `2` | `1.20` | `Auto (-1)` |
| **`Band Leads`** | `1.12` | `55` | `0.95` | `0.70` | `-4 dB` | `1.50` | `4` | `2.00` | `Auto (-1)` |
| **`Peak / Shred`** | `1.04` | `35` | `1.00` | `1.30` | `+4 dB` | `1.80` | `6` | `3.60` | `B+D+K` |
| **`Groove Lock` overlay (`L`)** | **`0.68`** | **`10`** | **`1.00`** | *(unchanged)* | *(unchanged)* | *(unchanged)* | **`6`** | **`3.60`** | Pins `B+D+K` if `Auto` |

### 2.2 Dual Polymetric LFO Engines (`GlideEngine.java` `912` lines + `KnobGlideEngine.java` `1,205` lines)
1. **Prompt Ladder LFO (`GlideEngine`):**
   - Walks pre-exported MusicCoCa SLERP ladder stones (`Quiet → Groove → Build → Peak`, typically 15 stones over a `120 s` cycle) with continuous phase accumulation (changing `periodSec` mid-glide bends rate with zero position jump), `HYSTERESIS = 0.03`, `MANUAL_HOLD_SEC = 20.0`, `MANUAL_EASE_SEC = 8.0`, and `LatestOnly` coalescing.
2. **Creativity / Knob Glide LFO (`KnobGlideEngine`):**
   - Runs polymetrically against Prompt Glide (default `75 s` period vs. `120 s`, interpolating `Tight Pocket ↔ Type-II Space` across the 7 continuous knobs in `INTERPOLATED_KNOBS`).
   - Quantizes every knob to its native `MrtKnob.step()` grid and dispatches **diffs only** at `minUpdateSec` (`~3 Hz` max) via `LatestOnly` with diff-merging (`mergeDispatches`).
   - Applies `[0.35, 0.65]` hysteresis to discrete switches (`STYLE_RESOLUTION` `k` and optional `B+D+K ↔ Auto` role switching).
   - Holds manual slider edits for `MANUAL_HOLD_SEC = 15.0 s`, then eases back over `MANUAL_EASE_SEC = 6.0 s`.
   - Implements `TriggerTarget` (`SET_ENERGY` 0..1) so future Fractal expression pedals or MIDI footswitches can drive knob interpolation directly.
3. **`Groove Lock` (`MrtConsolePanel.setGrooveLock`):**
   - Saves current live knob values for the 5 overlay keys, current roles, and whether each LFO was running/unheld; pauses (`setHolding(true)`) both LFOs; glides smoothly (`Smooth switch`) into `GROOVE_LOCK_KNOBS` (`Temp 0.68 / Top-K 10 / Coh 1.00 / k=6 / Role 3.6`, pinning `B+D+K` if in `Auto`).
   - On release, smoothly glides back to the saved knobs/roles and invokes an `onComplete` callback that un-holds whichever LFOs were active prior to locking.

---

## 3. Smooth Switch Morphing & Live 768-d MusicCoCa SLERP (`server.py`, `2,053` lines)

User playtesting flagged that abrupt discrete jumps (switching LFO mode/bounds, toggling profiles, or firing a new Prompt Roulette selection) caused jarring musical jolts, and specifically noted that **`~25 seconds` feels like a genuine jam-band transition** (currently left at `6.0 s` default pending more live playtesting).

### 3.1 Three Smooth Transition Mechanisms
1. **LFO & Knob Morphing (`Smooth switch`, ON by default, `6.0 s` cosine ease-in-out):**
   - Changing LFO shape/bounds, swapping `From`/`To` profiles, clicking any of the 6 `REALTIME KNOB PROFILES`, clicking `★ Live Defaults`, or toggling `Groove Lock` engages a cosine-eased `targetMorph` / `lfoMorph` interpolation inside `KnobGlideEngine` and `GlideEngine` (walking intermediate `glide_*` ladder stones on rung clicks).
2. **Arbitrary Saved Preset Dip→Swap→Bloom (`MrtConsolePanel.onPresetSelected`):**
   - When switching to a standalone saved preset that has no cached 768-d embedding, dips `STYLE_STRENGTH` down to `PRESET_DIP_STYLE_FLOOR = 0.35` over `35%` of `transitionSec`, dispatches `selectPreset`, then blooms `STYLE_STRENGTH` back to its prior value over `65%` of `transitionSec` (guarded by `presetTransitionGen` cancellation counter).
3. **Live 768-d MusicCoCa SLERP Prompt Morphing (`PromptRouletteApp.send_to_a2a`, `server.py:1342–1577`):**
   - Renders the exact 10.0 s un-normalized float accompaniment mix (`soxr VHQ` 16 kHz matching training shards), computes both the unit-normalized 768-d MusicCoCa embedding (`target_emb`) and its 12 RVQ tokens (`tokens`).
   - If a previous live embedding (`_last_live_embedding`) is cached and `smooth_morph=True`, computes up to `morph_steps` (`DEFAULT_MORPH_STEPS = 6`, clamped `2..12`) **unique `k=4` SLERP stepping stones** via `_build_slerp_morph_plan` along the great-circle arc `slerp_unit(prev_emb, target_emb, alpha)` (deduplicating consecutive steps whose first 4 RVQ tokens `[:4]` are identical!).
   - Pushes stone 1 synchronously into hidden `glide_roulette_morph_a.json` (verified applied via `:62422/api/status`), then spawns a daemon worker thread (`mrt-prompt-slerp-morph`, guarded by `_morph_gen` + `threading.Event` cancellation) that alternates `glide_roulette_morph_b` / `glide_roulette_morph_a` every `morph_sec / total_steps` seconds before landing on the final `roulette_live` (or named) preset!
   - Also supports **`Near BPM`** filtering (added in `practice-studio` commit `154fc22`) so both manual table browsing and `✦ Random` (`R`) can stay within `±10 BPM` of the active harmonic engine.

---

## 4. State Persistence & Ordered Startup Restore (`MrtConsoleSnapshot.java`, `228` lines)

- Immutable JSON record persisted both standalone (`~/.mrt3-console/last_session.json`) and embedded inside Practice Studio's `StudioProfileSnapshot`.
- Captures: `modelName`, `ladderId`, `presetId`, `textPrompt`, `pinRoles`, `promptGlide` (`GlideConfig`), `knobGlideFromId`/`ToId`, `knobGlide` (`KnobGlideConfig`), `knobs`, `roles`, and drawer expansion flags.
- **Hard Guardrail:** `isPersistableKnob(k)` strictly excludes `MrtKnob.IO_OFFSET_FRAMES` (hardware audio-interface calibration) and write-only `MrtKnob.MIRROR`.
- **Ordered Restore (`MrtConsolePanel.restoreSnapshot(snap, switchModel)`):**
  1. Immediately stops both LFOs, clears Groove Lock / dip states, and restores local UI/LFO configs (never auto-starts transport or LFOs).
  2. Stores `PendingBridgeRestore`; as soon as `onDriverReply` sees `connected && !loading`, optionally dispatches `selectModel` and waits up to `15 s` for Hello A2A to report the target model loaded.
  3. Submits ONE sequential driver task applying: `selectPreset` (or `prompt`) → `knobs` → `roles`.

---

## 5. Specific Questions for Fable to Critique

### Q1. Generative-Audio & KV-Cache Dynamics of `Groove Lock` and Creativity LFO
1. **`Groove Lock` (`Temp 0.68 / Top-K 10 / Coh 1.00 / k=6 / Role 3.6`):** Lowering temperature/top-k at full `dad_alpha = 1.0` makes the 6-layer Depthformer cling tightly to its 40 s self-history KV cache. Over 30–120 s of jamming (especially if the player drops into a sparse solo over a quiet Real Loop), how high is the risk of **greedy repetition loops / SpectroStream metallic timbre collapse / rhythmic freezing**? Would `Temp 0.78–0.82 / Top-K 16` (or modulating `Temp` down *only* on coarse RVQ levels if ever exposed, vs. raising `Input Strength` slightly during Groove Lock) be safer than `0.68 / 10`?
2. **`Type-II Space` Ceiling (`Temp 1.18 / Top-K 70 / Coh 0.92 / Input 0.90 / Input Gain -3 dB / Style 0.90 / k=2 / Role 1.20 / Auto`):** Given our earlier finding that `dad_alpha < 1.0` (e.g., `0.92`) plus quieter guitar (`-3 dB` gain) plus lower `Input Strength` (`0.90`) all weaken guitar anchoring simultaneously, does `Type-II Space` stack *too many* destabilizing levers at once (risking free-running drift/drones when paired with a sparse guitar solo)? Which 2–3 knobs actually produce the cleanest musical "Type-II exploration" without losing harmonic lock?
3. **`Auto` Role (`target_role = -1`) Hysteresis:** When `KnobGlideEngine` flips `B+D+K ↔ Auto` across `[0.35, 0.65]`, does flipping `target_role` mid-groove cause an abrupt dropout of a stem on the next 40 ms frame, or does the 40 s KV cache carry existing stems smoothly?

### Q2. 768-d MusicCoCa SLERP Geometry & Stepping-Stone Quantization (`6 s` vs. `25 s`)
1. Right now `_build_slerp_morph_plan` samples `max_steps = 6` points along the 768-d geodesic and deduplicates consecutive points that share identical `k=4` prefix tokens (`tokens[:4]`). If the user increases `morph_sec` to **`25 s`** (which they already preferred by ear!), is `max_steps = 6` (one discrete RVQ jump every ~4–5 s) optimal, or should we sample densely (e.g., `32` points along the geodesic), deduplicate unique `k=4` token paths, and space the unique transitions **by equal geodesic arc-angle** rather than uniform wall-clock index?
2. **Stale `_last_live_embedding` Cache Hazard:** Notice `server.py` caches `_last_live_embedding` strictly from its own `send_to_a2a()` calls! If the user switches prompts via `MrtConsolePanel`'s **Ladder Rung / GlideEngine / Saved Preset** (which bypasses `server.py` and hits `:62422` directly!), then the next `✦ Random` click in Prompt Roulette will SLERP starting from a **stale previous Roulette embedding** instead of what Hello A2A is actually playing — causing an initial *jump* backward to the old Roulette vibe on stone 1 before morphing to the new target! How should we fix this cleanly (e.g., read live `mulanTokens` from `:62422/api/status`, decode their RVQ centroid back into 768-d space as `prev_emb`, OR disable SLERP when `status["prompt_id"] != self._last_pushed_preset_id`)?
3. **Dip→Swap→Bloom vs. SLERP:** For standalone presets without a cached embedding (`MrtConsolePanel.onPresetSelected`), does dipping `Style Strength` (`1.4 → 0.35 → 1.4`) work musically, or does dropping Style Strength to `0.35` on a fine-tuned adapter simply let the unconditioned band prior take over for 2 seconds?

### Q3. Multi-Writer Concurrency & Race Conditions Over `:62422`
Right now **four independent async writers** can push commands to Hello A2A (`:62422`):
1. `GlideEngine` (`mrt-glide-engine` scheduled thread)
2. `KnobGlideEngine` (`mrt-knob-glide-engine` scheduled thread)
3. `MrtConsolePanel` (`MrtDriver` executor — manual sliders, preset dip/bloom, `PendingBridgeRestore`)
4. `PromptRouletteServer` (`mrt-prompt-slerp-morph` Python daemon thread in a separate OS process!)

Please audit the exact failure/race scenarios:
- What happens if a **Python SLERP morph** (`25 s` background thread) is mid-flight when the user starts **`GlideEngine`**, clicks a **Ladder Rung**, or loads a **`StudioProfileSnapshot`**? Right now `MrtConsolePanel` has *no HTTP call* to cancel `server.py`'s active `_morph_thread` (`POST /api/cancel_morph` doesn't exist yet!), so the orphaned Python thread will overwrite the newly loaded profile/ladder preset `4 s` later!
- What happens if `MrtConsolePanel.onPresetSelected` is halfway through its `dipSec` ramp (`STYLE_STRENGTH -> 0.35`) when the user drags the `Style` slider manually or toggles `Groove Lock`? Does `presetDipRestoreStyle` or `KnobGlideEngine.notifyManualKnobEdit` cancel cleanly in every ordering?
- In `MrtConsolePanel.applyRestoredRemoteStateOnEdt`, `selectPreset` is dispatched synchronously *inside* one `driver.submit` lambda immediately followed by `api.knobs(...)` and `api.roles(...)` — does Hello A2A apply all three atomically, or can `selectPreset`'s internal preset-role loading race with the immediately following `api.roles(...)` call?

### Q4. Maintainability & Decomposition (`KnobGlideEngine` `1,205` LoC, `GlideEngine` `912` LoC, `server.py` `2,053` LoC)
- Both `GlideEngine` and `KnobGlideEngine` duplicate substantial LFO wave math, phase accumulation, preview-curve sampling, manual-hold/ease-back state machines, and smooth-transition cosine ramping. Should we extract a shared pure-math `LfoModulator` / `SmoothTransitionEnvelope` kernel into `mrt-core` before adding MIDI/expression-pedal bindings, or keep them decoupled?
- In `server.py` (`2,053` lines — mixing embedded HTML/JS SPA + HTTP handler + MusicCoCa SLERP state machine), what is the cleanest split before adding a `POST /api/cancel_morph` endpoint, configurable `25 s` morph duration, and optional Real Loops `accomp_prompt_10s.wav` live encoding?
