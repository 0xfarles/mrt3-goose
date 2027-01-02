# Fable Review 2 Response: MRT3 live control surface, glide engines, smooth switch and SLERP morph

**Date:** 2026-12-30
**Answers:** `FABLE_REVIEW_2_MRT3_CONTROL_GLIDE_AND_SLERP.md` (called "the dossier" below), section 5, questions Q1 to Q4.
**Code reviewed:** `mrt3-goose` at `c716086`, `practice-studio` at `e6c4fd8`, upstream `third_party/magenta-realtime` at `2adbefa`.
**Scope of this file:** review only. No code, config or tracking file was changed. A separate session implements.

## How to read this

**Evidence tags.** Every finding carries one of three tags.

- **VERIFIED**: I read the code and cite `path:line`, or I measured the number myself (method in Appendix A). For a race I give the thread interleaving.
- **INFERRED**: reasoned from the code, not demonstrated by a run.
- **HYPOTHESIS**: depends on how the model sounds. Each one comes with the cheapest experiment that would settle it and the result that would change the recommendation.

**What was run.**

- `mvn -q -o -f clients/java/pom.xml -DargLine=-Djava.awt.headless=true test` : 31 of 31 pass (27 `mrt-core`, 4 `mrt-ui`). `install` was not run.
- `.venv/bin/python -B -m pytest tests/test_prompt_sampler.py -q -p no:cacheprovider` : 7 of 7 pass. `tests/test_train_loop.py` has 10 tests (so the dossier's count of 17 is right) but I did not execute it; it is unrelated to this review.
- CPU-only measurements on 184 real Prompt Roulette windows (Appendix A). Nothing loaded the MRT3 model or used the GPU, nothing was sent to ports 62422 or 8766, and nothing was written to the preset directory.

**Terms.**

- **Bridge**: `MrtBridgeServer` (`clients/java/mrt-core/.../bridge/MrtBridgeServer.java`), the project's own Java HTTP server on `127.0.0.1:62422`. Hello A2A's web view loads its UI from it and long-polls it for commands. It is not part of Hello A2A.
- **Driver thread**: the single worker thread `mrt-core-driver` inside `MrtDriver`, through which every Java command reaches the bridge.
- **Stone**: an intermediate prompt pushed during a morph. **Slot**: one of the two hidden preset files `glide_roulette_morph_a.json` and `glide_roulette_morph_b.json` that the Python morph rewrites for its stones.
- **`q_k`**: the sum of the first `k` RVQ codeword vectors of a prompt's MusicCoCa tokens. Section Q1 shows this is exactly the style vector the model receives at style depth `k`.
- **Cell**: a maximal stretch of a SLERP path on which the first `k` tokens do not change. A morph can only ever make as many audible changes as the path has cells.
- **Jump**: the Euclidean distance between the `q_4` vectors of two consecutive prompts. For scale, the median jump between two unrelated real prompts is 0.81.

Paths without a repository prefix are in `mrt3-goose`. Java paths are shortened: `mrt-core/...` means `clients/java/mrt-core/src/main/java/com/mrt3/control/...`, `mrt-ui/...` means `clients/java/mrt-ui/src/main/java/com/mrt3/control/ui/...`. Upstream paths are under `third_party/magenta-realtime/`.

---

## 1. Top findings, ranked by severity times return on effort

1. **A running roulette morph replaces every prompt chosen afterwards, and nothing can stop it. [VERIFIED]** The Python worker pushes its stones on its own clock and `cancel_active_morph()` has a single caller, `send_to_a2a` itself (`src/mrt3_goose/prompts/server.py:1392`), so a ladder rung, preset click, ladder LFO stone or profile restore is overwritten by the next stone (1 s later at the default, about 4 s later at 25 s), and each stone also re-applies the roles read when the morph began. Fix: let the bridge arbitrate with a prompt epoch (Q3, fix F1) and add `POST /api/cancel_morph` for promptness (F3).
2. **The Style Strength dip around a preset click can leave Style Strength low for good, and can leave a profile or Groove Lock half applied. [VERIFIED]** A second preset click during the bloom makes the mid-bloom value the new resting value, a rung click during the dip leaves Style at the floor, and a Groove Lock toggle or any knob or pedal move during the dip silently drops the preset swap (Q3, race R6). The root cause is that `KnobGlideEngine` has one ramp slot and discards the completion callback of whatever ramp it replaces. Fix: one object owns the restore value until a bloom completes, and `KnobGlideEngine.transitionTo` always reports completion or cancellation (F4).
3. **After any prompt change that did not go through `send_to_a2a`, the roulette morph starts from the wrong place, which is worse than a hard switch. [VERIFIED]** Measured on real prompts, the first step is then as large as a switch between unrelated prompts (median jump 0.81 against 0.31 from the true start), followed by a tour of cells near the previous roulette prompt. Fix: choose the start from live bridge status on every send (Q2.2).
4. **In Practice Studio, Random (`R`) does not stop the ladder LFO or a dip in progress. [VERIFIED]** The ladder LFO's next stone replaces the roulette prompt and each roulette stone replaces the ladder stone, and when the two land within the 120 ms state debounce `GlideEngine` re-sends its stone as soon as the failed attempt returns, each attempt holding the driver thread for 2.5 s (R3). Fix: route the host random action through a console takeover hook, and make `GlideEngine` pause instead of retrying (F4).
5. **Style, Input and Role Strength are binned inside the exported model at 0.2, 0.1 and 0.2, but the console treats them as 0.01-step knobs. [VERIFIED]** "Smooth" ramps of these knobs are staircases of 2 to 6 levels, Type-II Space's Style 0.90 runs as 1.0, the dip floor 0.35 runs as 0.4, and Band Leads Style 1.50 and Dynamic Jam Role 1.50 sit exactly on a bin boundary. Fix: set those three `MrtKnob` steps to the model's bins and move profile values to bin centres (Q1, mechanic M5).
6. **`stop()` on either glide engine leaves one coalesced command waiting, and it is sent after whatever the caller does next. [VERIFIED]** A stale ladder stone can replace the preset the player just clicked, and stale LFO knob values can overwrite a restored profile (R4). Fix: `dropWaiting()` inside `stop()` in both engines, two lines each.
7. **Roles are decided by clients before the bridge orders the commands. [VERIFIED]** Every roulette stone file says bass, drums and other, `selectPreset` always applies the file's roles, the override sent with each stone is the role set from the start of the morph, and `GlideEngine`'s pinned roles come from a UI field that lags status and races `KnobGlideEngine`'s own role switch (R2, R5). Fix: `roles=keep`, resolved by the bridge at the moment it queues the command (F2).
8. **More stones cannot make the morph smoother than about half a hard switch, and equal-angle timing would bunch the changes. [VERIFIED by measurement]** A typical path crosses only about 11 distinct `k=4` cells, and the current 6-push plan has the same largest step as the best possible 3-push plan. Fix: scan densely, pick stones by a min-max rule, space them evenly in time at 3 s or more, dedupe at the live style depth, and make `morph_sec` and `morph_steps` reachable, since today every shipped caller gets 6 s and 6 stones (Q2.1).
9. **Several premises in Q1 do not match the model code, which changes what to test. [VERIFIED]** Temperature and Top-K apply identically at all 12 RVQ levels, the 6-layer depth decoder keeps no memory between frames, the self-history window is 50 frames (2.0 s) per layer rather than 40 s, and lowering Coherence down-weights the model's own past rather than the guitar. Test Groove Lock at 0.80 / 16 first with a third arm at 0.70 / 30, and hold Coherence at 1.0 in Type-II Space until a listening test says otherwise (Q1.1, Q1.2).
10. **Failures are silent. [VERIFIED]** A stone push that times out (client 4.0 s, bridge worst case 5.5 s) abandons the morph on an intermediate stone with only a log line, and a Groove Lock release interrupted by a manual edit or a preset click never un-holds the LFOs (R8, R11). Fix: 6.5 s timeout, fall back to the final target, expose morph state in `/api/a2a/status`, and un-hold from the completion callback whether or not the ramp completed.

**Suggested order of work.** (a) The two-line and table fixes: findings 6, 5, and the timeout in 10. (b) The dip state machine, finding 2. (c) Python start-point and status guard, finding 3 and fix F5. (d) Bridge epoch and `roles=keep`, findings 1, 4, 7. (e) Morph planner and parameters, finding 8. (f) Listening experiments E1 to E4. (g) Decomposition, Q4.

---

## 2. Answers

### Q1. What the knobs mechanically do

The three Q1 questions rest on a picture of the model that the upstream source does not support in several places, so the mechanics come first. Everything in this table is VERIFIED unless marked.

| # | Mechanic | Source |
|---|---|---|
| M1 | Every knob is an atomic read once per 40 ms frame. No knob, role or preset change resets model state. | `examples/hello_a2a/HelloA2aProcessor.mm:1669-1700` (role, conditioning, `run_step` arguments), state carried at `:1741` |
| M2 | Temperature and Top-K are one scalar each per frame, applied identically at each of the 12 RVQ levels. The sampler keeps the top `k` of that level's 1024 codes, then adds Gumbel noise times temperature and takes the argmax, which is sampling from `softmax(logits / T)` over the top `k`. There is no per-level temperature in the batch-1 export. | `magenta_rt/mlx/depthformer.py:897-928` (loop, `:927-928`), sampler `:244-473` (`:453`) |
| M3 | The 6-layer depth decoder is re-initialised every frame and has no memory across frames. Memory across frames lives in the 10-layer encoder and the 10-layer temporal decoder, each with a per-layer attention cache of 50 frames, which is 2.0 s. Each layer attends directly to those 2.0 s only. Cached entries were themselves computed with attention to earlier frames, so indirect influence can reach further back through the stack; I did not measure how quickly it fades. Nothing holds 40 s. | `depthformer.py:848-852`; `magenta_rt/mlx/model.py:542-544`; deployed state files hold a `(1, 50, 24, 128)` cache |
| M4 | Coherence is `dad_alpha`. It multiplies the temporal decoder's self-attention weights, after the softmax and without renormalising, by `keep(d) = 1 - max(0, 0.999 - alpha^d)`, where `d` is the distance in frames. At 1.0 nothing is attenuated. It touches only the temporal decoder's attention to its own past output. | `magenta_rt/mlx/transformer.py:54-168` (`:63`, `:86-87`, `:160-165`); `model.py:552-555`, `:712-713` |
| M5 | Style, Input and Role Strength are turned into one token each inside the exported function: `round((value - min) / step)`. Style and Role: step 0.2 from -1.0. Input: step 0.1 from 0.0. The app clamps but does not snap, and the console's step for all three is 0.01. | `magenta_rt/mlx/export.py:137-164`, `:464-469`; `magenta_rt/config.py:359-361`, `:372-374`, `:385-387`; `HelloA2aController.mm:1095-1194`; `mrt-core/.../model/MrtKnob.java` |
| M6 | Upstream's guidance formula is `conditional + scale * (conditional - negative)`, and token 0 of the Style and Role scales means -1.0. So 0 is the plain conditional model, -1 removes that input, and positive values extrapolate. INFERRED: the distilled scale token reproduces this formula; the distillation code is not in the repo, but AGENTS.md section 5's "plain conditional knobs (0.0, 0.0, 0.0)" agrees. | `magenta_rt/jax/depthformer.py:227`; `config.py:196` |
| M7 | Style depth `k` masks tokens `k` to 11. The encoder embeds style as the sum of one table row per level followed by a bias-free linear layer. That table equals the MusicCoCa RVQ codebook row for row, with all-zero rows for masked tokens (measured, Appendix A). So the style input at depth `k` is exactly `q_k` passed through a linear map. | `HelloA2aProcessor.mm:163-179`, `:1109-1135`; `model.py:630-668` (embedding `mulan_dequantizer`, sum over levels, `Dense` with `use_bias=False`) |
| M8 | Auto (`target_role = -1`) leaves the role slot holding the mask token. A role change alters only the new frame's conditioning. Frames embedded with the old role stay in the 50-frame encoder and cross-attention windows for 2.0 s. | `HelloA2aProcessor.mm:164` (every slot starts as the mask token), `:174-176` (role written only when it is not -1); `config.py:348` (role dropout 0.2 in base training) |
| M9 | Input gain is applied to the guitar before SpectroStream encoding with a hard clamp at plus or minus 1.0. Peak / Shred's +4 dB therefore clips any input peak above -4 dBFS before the model hears it. | `HelloA2aProcessor.mm:1525-1528` |
| M10 | The deployed exports are single-pass: three float scales, no negative-prompt inputs, runtime `dad_alpha`. | header metadata of `_state.safetensors` for `mrt3_base` and three fine-tunes: `signature_num_float_scales=3`, `signature_num_negative_inputs=0`, `signature_has_dad_alpha=true` |

**Coherence weights (M4), computed from the formula.**

| `dad_alpha` | 1 frame | 5 frames | 10 frames (0.4 s) | 25 frames (1 s) | 50 frames (2 s) | mean over the window |
|---|---|---|---|---|---|---|
| 1.00 (Live Default) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 0.97 (Dynamic Jam) | 0.971 | 0.860 | 0.738 | 0.468 | 0.219 | 0.507 |
| 0.95 (Band Leads) | 0.951 | 0.775 | 0.600 | 0.278 | 0.078 | 0.352 |
| 0.92 (Type-II Space) | 0.921 | 0.660 | 0.435 | 0.125 | 0.016 | 0.227 |
| 0.90 (upstream training config) | 0.901 | 0.591 | 0.350 | 0.073 | 0.006 | 0.180 |

Upstream describes the purpose of this attenuation as blurring the model's view of its own past output "to encourage Audio-to-Audio models to rely more on the encoder-side input signal" (`model.py:548-551`). Lower Coherence therefore weakens self-continuity, not guitar anchoring.

**Effective guidance values (M5).** What the model receives for each profile value:

| Knob | Profile values | What the model gets |
|---|---|---|
| Style Strength | 1.40, 1.20, 1.80 | unchanged |
| Style Strength | 0.90 (Type-II Space) | 1.0 |
| Style Strength | 1.50 (Band Leads) | exactly on the 1.4 / 1.6 boundary |
| Style Strength | 0.35 (dip floor) | 0.4 |
| Role Strength | 3.60, 1.20, 2.00 | unchanged |
| Role Strength | 1.50 (Dynamic Jam) | exactly on the 1.4 / 1.6 boundary |
| Input Strength | 1.20, 1.10, 0.90, 0.70, 1.30 | unchanged (bins are 0.1) |

For the two boundary values the result depends on how MLX rounds an exact half, which I did not verify; upstream's own docstring warns that float32 and float64 can disagree by one bin there (`magenta_rt/mlx/system.py:57-63`). A Creativity LFO sweep from Tight Pocket to Type-II Space takes Style Strength through only three values (1.4, 1.2, 1.0) and Input Strength through four, while sending up to one update every 0.35 s.

**Recommended change for M5.** In `MrtKnob.java` set the step of `STYLE_STRENGTH` and `ROLE_STRENGTH` to 0.2 and of `INPUT_STRENGTH` to 0.1, so that `atStep` and `toStep` quantise to what the model can represent and the diff logic stops sending no-ops. In `MrtProfiles.java` change Type-II Space Style to 1.0, Band Leads Style to 1.4 or 1.6, Dynamic Jam Role to 1.4 or 1.6, and `PRESET_DIP_STYLE_FLOOR` in `MrtConsolePanel.java:651` to 0.4. Add a test that every profile value for these three knobs is a bin centre.

**Harness for the Q1 and Q2 experiments.** The project already has a deterministic offline renderer with real seeding and per-frame style tokens: `FrontierMlxRunner.render_batch1` in `src/mrt3_goose/export/mlx_bench_core.py:287`, used for the prompt-switch test A5 in `scripts/bench_frontier_bets.py:782-844`. Three small additions make it cover every experiment below:

1. Add `temperature` and `top_k` parameters and pass them at `mlx_bench_core.py:339`, which hardcodes `1.0, 30`.
2. Accept a per-frame role schedule, where an Auto frame omits `ROLE.key` from `conditioning` (upstream then fills the mask token, `magenta_rt/mlx/system.py:658-661`), and a per-frame `cfg_scales` schedule.
3. Save all 12 output tokens per frame instead of only the first (`:343-344`), after checking their numeric range per level.

These runs load MRT3 on the GPU, so I did not run them. A 60 s render is 1,500 frames, roughly 45 s of compute at the 30 ms per frame the dossier reports for live 8-bit inference (not re-measured). Pass `cfg_scales={"musiccoca": 1.4, "audio": 1.2, "role": 3.6}` so the renders match the console's Live Default; the bench's own system default has `audio` (Input Strength) at 0.6 (`mlx_bench_core.py:244`).

#### Q1.1 Groove Lock

*Question: at Temp 0.68, Top-K 10, Coherence 1.00, `k=6`, Role 3.6, how likely are repetition loops, metallic timbre collapse or rhythmic freezing over 30 to 120 s, and would Temp 0.78 to 0.82 with Top-K 16, coarse-level-only temperature, or more Input Strength be safer?*

What Groove Lock does mechanically (VERIFIED, `mrt-core/.../model/MrtProfiles.java:43-49`, `mrt-ui/MrtConsolePanel.java:490-552`):

- It adds no memory. Coherence 1.00 and the 2.0 s window are already what Live Default and Tight Pocket use. The premise that it makes "the 6-layer Depthformer cling to its 40 s self-history KV cache" is wrong on three counts (M3): the depth decoder has no cache across frames, the cache is in the temporal decoder, and it spans 2.0 s. The same sentence is in the code comment at `MrtProfiles.java:36-41`.
- It reduces randomness at all 12 RVQ levels equally (M2). Top-K 10 caps each level at `log2(10) = 3.3` bits per frame whatever the temperature. Temperature matters where a level's distribution is peaked and hardly matters where it is flat. INFERRED: coarse levels, which carry pitch and rhythm, are the peaked ones and fine levels, which carry texture, are the flat ones, so Temperature mostly governs coarse choices and Top-K mostly governs fine ones. The per-level entropies in experiment E1 will confirm or refute this.
- It changes the style input. Going from `k=4` to `k=6` adds two codewords, a jump of 0.26 (measured median), the same size as one stone of a SLERP morph. A control meant to hold the groove perturbs the prompt when it engages.
- It is not instant. With the knob panel's Smooth switch on, which is the default, it ramps over `KnobGlideConfig.transitionSec` (6 s by default) and sends the role pin only at the halfway point (`mrt-core/.../glide/KnobGlideEngine.java:911`).

"Coarse-level-only temperature" is not available: the only per-level control in the export is the batch-2 logit guidance used by Improved Mirror (`depthformer.py:207-240`), which the dossier rules out on frame budget.

Predictions (all HYPOTHESIS):

- H1, repetition: lower temperature with full self-attention makes the output more deterministic given its own last 2 s. While the guitar plays, the encoder input keeps perturbing it. The risk case is the guitar resting, because nothing in the app gates on input silence.
- H2, timbre: Top-K 10 on the fine levels removes most of the noise-like detail those levels encode, which could sound dull or metallic. AGENTS.md section 5 records over-sharpened entropy producing squeals, but that was a training-time ablation, not an inference setting.
- H3, freezing: a consequence of H1 at the coarse levels.

**Experiment E1 (about 15 minutes of GPU).** Arms: A = 0.68 / 10 (current), B = 0.80 / 16 (the dossier's proposal), C = 0.70 / 30 (lowers temperature only, which isolates Top-K), D = 1.00 / 30 with `k=4` (Live Default reference). All with Coherence 1.0, roles bass+drums+other, Style 1.4, Input 1.2, Role 3.6; A to C with `k=6`. Inputs: two held-out guitar clips of 60 s, one of which has the guitar resting for at least 10 s (if none exists, mute 10 s of an evaluation clip; this is an evaluation input only and never enters the dataset). Two seeds. That is 16 renders.

Measures, per arm against D: (1) entropy of each of the 12 token levels; (2) loop score, the largest fraction of frames in any 10 s window whose first-level token equals the token `L` frames earlier, over `L` from 1 to 50; (3) energy above 8 kHz relative to the full band; (4) onset rate. Then listen, as AGENTS.md Gate 4 requires.

Which setting to test first: B against A on the clip with the rest. It is the only one of the dossier's three proposals that exists today and changes one thing. Add C because it costs four renders and tells you which knob is responsible. Raising Input Strength by one bin (1.2 to 1.3) is the second test, and only matters while the guitar is playing.

What changes the recommendation: if A stays within 3 dB of D on high-band energy, keeps its loop score under 0.5 during the rest and sounds fine, keep 0.68 / 10. If A fails and C passes, Top-K is the problem and Groove Lock should become roughly 0.70 with Top-K 24 to 30. If A and C fail and B passes, temperature is the problem and 0.80 / 16 is right. If all three fail, repeat A with `k=4` before concluding anything, because the depth change is the other thing the overlay does.

Independent of the experiment: remove `STYLE_RESOLUTION` from `GROOVE_LOCK_KNOBS` unless a listening test shows the `k=6` change helps, because it moves the prompt at the moment the player asks for stability (INFERRED from M7 and the measured jump).

#### Q1.2 Type-II Space

*Question: does Type-II Space stack too many destabilising levers, and which two or three give clean exploration without losing harmonic lock?*

The question assumes that `dad_alpha` below 1.0 weakens guitar anchoring. The code says the opposite (M4): it attenuates only the temporal decoder's attention to its own past, which shifts relative weight toward the guitar and style inputs. AGENTS.md section 5's drone finding is about training at a `dad_alpha` that differs from inference, not about lowering the knob on a model trained at 1.0. The project's own earlier measurement found no effect of 0.96 on onset lock (`RESEARCH_POSSIBILITIES.md:140`; that file is a brainstorm board and I did not re-verify it). 0.92 is lower than anything measured there.

What Type-II Space changes against Live Default (VERIFIED from `MrtProfiles.java:107-110` and the mechanics above):

| Change | Effect |
|---|---|
| Temp 1.00 to 1.18, Top-K 30 to 70 | more randomness at all 12 levels, texture levels included |
| Coherence 1.00 to 0.92 | own past weighted 0.44 at 0.4 s and 0.13 at 1 s; less self-continuity, relatively more input |
| Input Strength 1.2 to 0.9, Input Gain -3 dB | three bins less guitar guidance, quieter guitar into the encoder |
| Style Strength 1.4 to "0.9" | really 1.0, two bins less |
| `k` 4 to 2 | style vector changes by 0.33 and shrinks from norm 0.70 to 0.54 |
| Roles to Auto, Role Strength 3.6 to 1.2 | role slot masked. INFERRED from M6: with the role masked, the conditional and the role-negative are the same thing, so Role Strength should do nothing in Auto |

So the profile moves nine settings at once, and only two of them reduce guitar anchoring: Input Strength and Input Gain. Coherence works in the other direction. The fine-tune's depth decoder was trained on temporal-decoder activations at `dad_alpha = 1.0` (AGENTS.md section 5), so 0.92 is outside what the adapter saw, and that, rather than anchoring, is the reason to be careful with it (HYPOTHESIS).

Recommendation (HYPOTHESIS, to be confirmed by E2): get exploration from the three levers that do not touch the guitar path, which are Temperature with Top-K (the profile's 1.18 / 70), style depth `k=2`, and roles Auto. Leave Input Strength at 1.2, Input Gain at 0 dB and Coherence at 1.0. This is arm P1 below.

**Experiment E2 (16 renders).** Four arms, named P0 to P3. P0 = Type-II Space as shipped. P1 = Live Default plus Temp 1.18, Top-K 70, `k=2`, roles Auto (Style Strength stays at 1.4). P2 = P1 plus Coherence 0.92. P3 = P1 plus Input Strength 0.9 and Input Gain -3 dB. Two clips, one sparse, two seeds, 60 s. Measures: onset lock and chroma lock from `score_following_lock_detailed` in `src/mrt3_goose/export/following_metrics.py`, which `scripts/bench_frontier_bets.py` already calls (that module treats onset lock as its validated score and chroma lock as a diagnostic, so read the chroma numbers as relative between arms); first-level token entropy as a novelty score; and the loop score from E1. If P2 keeps harmonic lock as well as P1, Coherence is safe to use as a colour. If P3 is the arm that drifts, the input knobs are the destabilisers and should stay out of the profile.

Two smaller points:

- VERIFIED: in the Creativity LFO, style depth and roles flip at the same thresholds, 0.35 and 0.65 (`MrtProfiles.java:219-231`, `:315-325`), so two discrete changes always land on the same tick. Stagger them, for example roles at 0.40 / 0.60 and depth at 0.30 / 0.70.
- To check the Role Strength inference, render the same 2 s (50 frames) from one seed and one starting state with roles Auto at Role Strength -1.0, 1.2 and 3.6. If at least 90 percent of first-level tokens agree across the three, the knob is inert in Auto and the Auto profiles' Role values are decoration.

#### Q1.3 Auto role hysteresis

*Question: when the LFO flips between bass+drums+other and Auto, does a stem drop out on the next frame or does the cache carry it?*

Mechanics (VERIFIED, M1, M3, M8): the flip changes the role token of the next frame only. No state is reset. For the following 2.0 s the encoder and the cross-attention window still hold frames embedded with the old role, and the temporal decoder still attends to its own last 2.0 s of output, which contains the old arrangement. There is no 40 s cache.

What Auto means: the role slot is masked, a condition the base model saw 20 percent of the time in training and the fine-tune 10 percent of the time (AGENTS.md section 5). INFERRED: the masked condition reproduces the training mixture of role subsets, which includes solos and duos, so in Auto the model may choose to drop a stem, and its own recent output then biases it to stay with that choice.

Whether the change is heard as an abrupt dropout or a fade is HYPOTHESIS.

**Experiment E3 (8 renders).** 60 s with roles bass+drums+other for 20 s, Auto for 20 s, bass+drums+other for 20 s. Two clips, four seeds, Live Default knobs. Measure three band energies in 0.5 s windows around each flip: below 150 Hz for bass, 6 to 12 kHz transient rate for drums, 300 Hz to 3 kHz tonal energy for keys. Call a dropout abrupt if a band falls more than 12 dB within 0.5 s of the flip, and gradual if the fall takes 2 s or more. If abrupt dropouts occur in more than a quarter of renders, do not let an LFO flip roles; make it a deliberate control. The hysteresis already limits flips to one per half cycle (`MrtProfiles.java:296-326`).

---

### Q2.1 Stepping-stone count and spacing at 25 s

*Question: is `max_steps = 6` right at 25 s, or should the plan sample densely, dedupe unique `k=4` paths and space them by equal arc angle?*

**What the code does now (VERIFIED, `server.py:1112-1148`).** It tokenises 28 interior points of the arc (`probe_count = max(21, 5 * max_steps)` is 30 for 6 steps), keeps a point whenever its first four tokens differ from the previously kept point and from the target, and if more than `max_steps - 1` were kept, picks that many by evenly spaced list index. The arc positions of the kept points are discarded. Pushes happen every `morph_sec / total_steps` seconds, the first at time 0 (`:1547`), so a "25 s" morph of 6 stones lands its final prompt at 20.8 s. The route accepts optional `smooth_morph`, `morph_sec` and `morph_steps` in the POST body (`:1951-1959`), but `PromptRouletteServer` passes no defaults (`:1730-1739`) and neither the web page (`:828-837`) nor Practice Studio (`practice-studio/studio-roulette/.../HttpMusicCoCaSidecar.java:147-163`) sends those fields, so every shipped caller gets 6 s and 6 steps. A 25 s morph is reachable today only through a hand-made request or by editing `DEFAULT_MORPH_SEC` (`:56`). Because the planner discards where on the arc each stone was found, the worst-placed stone of a plan sits a median of 0.23 of the arc away from where an even schedule would be at that moment.

**Geometry, measured on 300 random pairs of 184 real roulette windows (Appendix A).**

| Quantity | Value |
|---|---|
| Angle between two prompts | median 74 degrees (5th to 95th percentile 51 to 89); pairs from the same song are barely closer (median cosine 0.37 against 0.28 overall) |
| Cells crossed by a path at `k=4` | median 11, 5th to 95th percentile 6 to 17 |
| Cells at `k=2`, at `k=6` | median 5, median 20 |
| Length of a `k=4` cell as a share of the path | typical 6.8 percent; shortest on a path, median 0.8 percent; longest, median 24 percent and 39 percent at the 95th percentile |
| Jump when the first changed token is level 1, 2, 3, 4 | 0.41, 0.37, 0.31, 0.26 |
| Jump of a hard switch between the two prompts | 0.81 |
| Length of the full quantised path, relative to the hard switch | 4.2 times; 11 percent of steps move away from the target |
| What the 30-point scan sees | median 8 of the 10 intermediate cells; 5 percent of the path (14 percent at the 95th percentile) lies in cells too short for it to notice |

The reason for the zigzag is that `q_4` of a prompt sits 35 degrees from the prompt's own embedding (cosine 0.82), about the same as half the arc between two prompts. The quantisation cells are as large as the journey.

**Largest single jump in a morph, as a share of the hard switch (median).**

| Plan | Largest jump |
|---|---|
| Hard switch | 1.00 |
| Current planner, 6 pushes | 0.585 |
| Six pushes at uniform arc positions | 0.58 |
| Twenty-four pushes at uniform arc positions | 0.55 |
| Every cell on the path | 0.545 |
| Best possible choice of 2 pushes from the dense cell list | 0.68 |
| Best possible 3 pushes | 0.58 |
| Best possible 4 pushes | 0.53 |
| Best possible 6, 8 or 12 pushes | 0.50 |

**Answers.**

- More stones do not help. No plan gets the largest step below about half of a hard switch, the floor is reached with about six well-chosen stones, and pushing every cell is worse than choosing. The current six pushes are no better on this measure than the best three. VERIFIED by measurement.
- Do not space by equal arc angle. Cells are so uneven that at 25 s the longest plateau would last a median of 6 s (10 s at the 95th percentile) while the shortest cell would last 0.2 s, so changes would come in bursts with silences between. Pushing at each cell boundary is the same schedule. Even spacing in time is the right default. VERIFIED by measurement for the unevenness; that even spacing sounds better is HYPOTHESIS.
- Six pushes at 25 s is about the right number. Six pushes at 6 s is too many: one change per second is faster than the model's 2.0 s context (M3) and much faster than the response lag the project measured for a prompt switch, 4.4 to 17.7 s to reach 80 percent of the new level (`RESEARCH_POSSIBILITIES.md:28-29`, brainstorm board, not re-verified).
- Dedupe at the live style depth, not at a fixed 4. At `k=2` roughly half of the stones chosen at `k=4` change nothing the model can see; at `k=6` the path has twice as many cells as the plan considers.

**Recommended planner.** Replace `_build_slerp_morph_plan` with a pure function and a separate schedule:

```python
def build_morph_plan(emb_from, tok_live, emb_to, tok_to, *, k, n_pushes, rvq, probes=257):
    """Return [(embedding, tokens), ...], ending with the target.
    k is the live style depth from bridge status (state.knobs.style_resolution), clamped to 1..12.
    n_pushes counts the final target, so there are at most n_pushes - 1 intermediate stones."""
    if list(tok_live[:k]) == list(tok_to[:k]):
        return [(emb_to, tok_to)]
    alphas = np.linspace(0.0, 1.0, probes)[1:-1]
    embs = [slerp_unit(emb_from, emb_to, a) for a in alphas]
    toks = rvq.tokenize_batch(embs)
    cells, last = [], list(tok_live[:k])
    for e, t in zip(embs, toks):             # one entry per run of equal first-k tokens
        if t[:k] != last:
            cells.append((e, t)); last = t[:k]
    ends = (list(tok_live[:k]), list(tok_to[:k]))
    cells = [c for c in cells if c[1][:k] not in ends]
    path = [q(tok_live, k)] + [q(t, k) for _, t in cells] + [q(tok_to, k)]
    keep = minmax_subset(path, n_inter=min(n_pushes - 1, len(cells)))   # indices into cells
    return [cells[i] for i in keep] + [(emb_to, tok_to)]

def push_times(n_pushes, morph_sec):         # first push at 0, final prompt at morph_sec
    return [i * morph_sec / max(1, n_pushes - 1) for i in range(n_pushes)]

n_pushes = clamp(round(morph_sec / 3.5) + 1, 2, 8)   # 6 s gives 3 pushes, 25 s gives 8
```

`q(tokens, k)` is the sum of the first `k` codewords. `minmax_subset` is a small dynamic program over at most a few dozen cells that picks the ordered subset minimising the largest distance between neighbours, ties broken by shorter total length; it drops backward steps and tiny cells without special cases. If the plan comes back shorter than `n_pushes`, compute the push times from its actual length. `rvq` is a numpy residual quantiser over the codebook described in Q2.2, which reproduced the TFLite tokeniser on 184 of 184 real embeddings and costs well under a millisecond per point; if the codebook artifact is not available yet, call the existing tokeniser on 129 points instead. Then pass `--morph-sec` and `--morph-steps` through `scripts/prompt_roulette.py serve` into `PromptRouletteServer`, and add both fields to `HttpMusicCoCaSidecar.sendToA2a`.

**What still needs ears (HYPOTHESIS).** Whether six half-size steps through unrelated cells sound smoother than one full-size step, given the model's own lag, is not something geometry can answer. Experiment E4 under Q2.3 covers it and also tests an alternative that needs no stones at all.

### Q2.2 Stale `_last_live_embedding`

*Question: after a prompt change that bypasses `server.py`, the next roulette send morphs from the old roulette embedding. Fix by decoding live tokens back to 768-d, or by disabling SLERP when the live preset id is not the one last pushed?*

**The hazard is real. [VERIFIED]** `_last_live_embedding` is written in three places, all inside `send_to_a2a` (`server.py:1540`, `:1590`, `:1614`), read at `:1495`, and never invalidated. Any ladder rung, ladder LFO stone, preset click, profile restore, text prompt or click in Hello A2A's own window leaves it describing a prompt that is no longer live.

**It is worse than the dossier says.** The plan's stones are cells along the arc from the stale prompt to the target. Measured with a stale start, the first push is a jump of 0.81, the same as a hard switch to an unrelated prompt, against 0.31 from the true start, and the rest of the morph then walks through the neighbourhood of the old roulette prompt for the full morph time. A hard switch would be better.

**What the bridge really exposes. [VERIFIED]** `bridge_status()` (`server.py:1302-1326`) returns `prompt_id`, `prompt`, `roles` and `mulan_tokens`, and does not yet parse the knobs. The state summary that the bridge's page reports (built in `buildBridgeJs`, `MrtBridgeServer.java:833-975`) carries the prompt id, name and kind, the roles, the tokens and the knobs, and no embedding. `mulanTokens` holds only the tokens in use, the first `k`, with -1 after them, and includes the app's variant offsets. Token index 3 and above drift by one every second if the app's auto-increment is on (app default on, `HelloA2aController.mm:293-294`; the console's profiles and Live Defaults switch it off, `MrtProfiles.java:57-70`), so comparisons must use at most the first three tokens.

**Evaluation of the two proposals.**

- Disabling SLERP on an id mismatch works with what status exposes and is about ten lines. The attribute `_last_pushed_preset_id` does not exist yet. An id match alone is not enough, because `roulette_live` and the two slots are reused; compare the first three live tokens as well.
- Decoding live tokens also works, even though only `k` tokens are visible. Starting the arc from the normalised sum of the first four live codewords gives a first jump of 0.29, as good as the true embedding's 0.31, because only the first `k` tokens are audible anyway. It needs the RVQ codebook in Python, which is not shipped today but is cheap to obtain (below).

**Ship both, in this order, as one function.** The guard goes in first because it has no dependencies; the decode follows when the codebook artifact exists.

```python
def _resolve_morph_start(self, status):
    live = status["mulan_tokens"] or []
    k_live = next((i for i, t in enumerate(live) if t < 0), len(live))
    if k_live == 0:
        return None                                   # nothing live, or a text prompt still encoding
    n = min(3, k_live)
    with self._morph_lock:
        emb, toks, pid = self._last_live_embedding, self._last_live_tokens, self._last_live_preset_id
    if emb is not None and pid == status["prompt_id"] and toks[:n] == live[:n]:
        return emb, toks                              # tier 1: the cache provably describes what is live
    if self._codebook is not None:                    # tier 2: decode what is live
        disk = self._read_preset_tokens(status["prompt_id"])       # 12 tokens if the file exists
        use = disk if disk and disk[:n] == live[:n] else live[:k_live]
        emb = l2_normalize(sum(self._codebook[i][use[i]] for i in range(len(use))))
        return emb, list(use)
    return None                                       # tier 3: no morph, push the target directly
```

`send_to_a2a` calls this after its status read at `:1473` and builds a plan only if it returns a start. `_last_live_preset_id` is set wherever `_last_live_embedding` is set. The planner uses the start tokens only for its first prefix comparison, so a short token list is fine.

**Codebook artifact.** Read the single tensor `params/depthformer/encoder/body/layers_1/branched_mulan_embedder/mulan_embedder/mulan_dequantizer/embedding`, shape `[12372, 768]`, from `~/Documents/Magenta/magenta-rt-v3/checkpoints/mrt3_base.safetensors` with `safetensors.safe_open(...).get_tensor(...)`, which reads that tensor alone on the CPU. Reshape to `[12, 1031, 768]` and keep rows 7 to 1030 of each level. I verified these rows equal the codebook inside `pretrained_vector_quantizer.tflite` to within 2e-4. Cache the result as an `.npy` beside the MusicCoCa resources, and make the build step assert that a numpy residual quantiser over it reproduces `LiveMusicCoCaEncoder.tokenize` on at least 100 real embeddings.

### Q2.3 The dip, swap and bloom sequence against SLERP

*Question: does dipping Style Strength from 1.4 to 0.35 and back work musically, or does 0.35 let the unconditioned band prior take over for two seconds?*

Corrections first, all VERIFIED:

- The dip does not depend on anything about the preset. `onPresetSelected` (`mrt-ui/MrtConsolePanel.java:653-706`) dips on every preset click from the console when Smooth switch is on, the bridge is connected and Style Strength is above 0.45.
- The model never sees 0.35. It sees 0.4, reached through 1.2, 1.0, 0.8 and 0.6 (M5).
- 0.4 is not unconditioned. By M6, 0 is the plain conditional model and -1 is the model without style. At 0.4 the style prompt is fully present with a little extra guidance. The dip reduces guidance sharpening; it does not hand over to a prior.
- The swap at the bottom is still a full-size change of tokens. Nothing interpolates.
- At the default 6 s the dip lasts 2.1 s and the bloom 3.9 s; at 25 s they last 8.75 s and 16.25 s. The project's measured response lag to a prompt switch is 4.4 to 17.7 s (same caveat as above), so a 2.1 s dip is short against the model's own inertia.

So I expect the dip to do little at 6 s (HYPOTHESIS). Whether it helps at 25 s is a listening question. It also carries the state-machine defects in race R6, and when the Creativity LFO is running the LFO can resume between dip and bloom and push Style Strength back up around the swap (R6e), which cancels the effect.

**An alternative worth testing: dip the style depth instead of the strength. [HYPOTHESIS]** Because the style input is the nested sum `q_k` (M7), lowering `k` from 4 to 1, swapping the preset, and raising `k` back to 4 walks only through prefixes of the old prompt and prefixes of the new one. Measured on 2,000 pairs: seven changes, largest jump 0.52 of a hard switch (best SLERP subset 0.50, current planner 0.585), total path 2.2 times the hard switch (SLERP 4.2), and no visit to any third prompt's cell. It needs no hidden slots, no Python thread and one `selectPreset`, so it removes the second writer entirely. The unknown is how the model responds to the style vector shrinking from norm 0.70 to 0.41 at `k=1`; Type-II Space already runs at `k=2`.

**Experiment E4 (transition shapes, about 45 minutes of GPU).** Extend test A5 in `scripts/bench_frontier_bets.py` (45 s render, prompt switch at 20 s; lengthen to 60 s for the 25 s arms). Arms: (1) hard switch; (2) current planner, 6 stones over 6 s; (3) min-max 3 pushes over 6 s; (4) min-max 8 pushes over 25 s; (5) Style Strength 1.4 to 0.4 to 1.4 around a hard switch, 6 s; (6) the same over 25 s; (7) depth dip, 1 s per step; (8) depth dip, 3.5 s per step. Two prompt pairs, two guitar clips, two seeds: 64 renders. Measures: the existing time-to-80-percent and final gap; the largest one-second rise in spectral flux in the transition window against the pre-switch baseline; then listening.

What changes the recommendation: if arm 1 is not rougher than the others by metric or ear, delete the morph and dip machinery and the concurrency problems that come with it. If arm 5 is indistinguishable from arm 1, remove the dip. If arms 7 and 8 match arms 3 and 4, prefer the depth dip.

Until E4 is run: fix the dip's state machine (F4) or switch the dip off by default. Leaving it on unfixed is the one option I would not take.

---

### Q3. Multi-writer audit

#### Q3.a Who writes, on which thread, through what [VERIFIED]

| Writer | Where the decision is made | Path to the bridge | Coalescing and cancellation |
|---|---|---|---|
| `GlideEngine`: ladder LFO, rung clicks, rung walks, energy pedal | 10 Hz thread `mrt-glide-engine`, or the caller's thread | `presetCoalescer` (`LatestOnly`), then `MrtDriver.submit`, then `GET /api/preset` (`mrt-core/.../glide/GlideEngine.java:777-804`) | newest wins while one is in flight; `stop()` does not drop the waiting one; no generation |
| `KnobGlideEngine`: Creativity LFO, profile, Groove Lock and dip ramps, pedal | 10 Hz thread `mrt-knob-glide-engine`, or the caller's thread | `coalescer` with `mergeDispatches`, then driver, then `/api/knobs` and `/api/roles` (`KnobGlideEngine.java:1082-1119`) | same |
| `RoleAndKnobDeck`: sliders and role buttons | Swing event thread | its own `knobSends` and `roleSends` coalescers, then driver (`mrt-ui/RoleAndKnobDeck.java:299-358`) | same |
| `MrtConsolePanel`: preset click, dip swap, restore, text prompt, transport | Swing event thread | `driver.submit` directly | `presetTransitionGen`, for the dip only |
| Status poll | the driver thread itself, every 250 ms standalone and 350 ms in Practice Studio | `/api/status` | |
| Python `PromptRouletteApp` | HTTP handler thread for stone 1, then daemon thread `mrt-prompt-slerp-morph` | its own HTTP client, `GET /api/preset` | `_morph_gen` and a `threading.Event`, reachable only from `send_to_a2a` |
| Hello A2A's own window | the app's main thread | does not pass through the bridge | none |

Two corrections to the dossier's "four independent async writers" follow from this. First, the three Java writers are not independent at the transport: `MrtDriver` has one worker thread (`mrt-core/.../api/MrtDriver.java:51-55`) and every Java command, status polls included, runs on it in submission order. The only true concurrency at the bridge is Python against Java, or a second Python process. Second, Practice Studio adds initiators that the dossier does not list: `MrtLadderConductor.applySectionRung` calls `glideEngine.jumpToRung` on section changes (`practice-studio/studio-app/.../MrtLadderConductor.java:87-94`), and the roulette panel drives the Python sidecar.

The Java side does have an ordering weakness of its own: four separate coalescers and several direct `submit` calls feed the one queue, and a coalescer's waiting item is submitted only when its previous reply is delivered on the event thread, which can be after a later command from another source (race R4).

#### Q3.b Does the bridge serialise requests [VERIFIED]

Yes, into one total order. Requests are handled on a thread pool (`MrtBridgeServer.java:152`), but each request appends all of its commands to one queue inside one critical section (`:582-598`), so one request's commands are always adjacent. The page takes the whole queue as one batch (`:389-390`) and posts the commands in order (`:965`). The app handles each on its main thread in the order received (`examples/common/objc/MagentaWebHostController.mm:143-152`).

What it does not give:

- Atomicity against the model. The inference thread reads knobs once per 40 ms frame (M1), so two adjacent commands can fall on either side of a frame.
- Any notion of who owns the prompt. A stone from a morph that should have ended is as valid as a fresh click.
- A reliable "applied". For a preset the bridge waits up to 2.5 s for `state.promptId` to equal the requested id (`:623-632`). If that id was already live the check passes at once on stale state (`:625`). If another writer's preset lands before the page's 120 ms debounced state report (`:913`), the id is never seen and the caller gets `applied:false` after 2.5 s.

Timing that matters for the driver thread: a knob or role call holds it until the next state report, up to 350 ms (`:633-639`); a preset call that never applies holds it 2.5 s; delivery itself can take up to 3.0 s (`:86-87`).

#### Q3.c What `selectPreset` loads [VERIFIED]

`selectPresetWithId:` (`examples/hello_a2a/HelloA2aController.mm:1584-1595`) does five things: reads the preset, from disk on every call for user presets (`:1571-1580`, so the dossier's citation of `:1575` is right); hands the tokens to the processor, which adopts them on its next frame; resets the three style-variant offsets (`:1591`); sets `target_role` from the file's `roles` field, always (`:1592-1593`); and records the current prompt. A file with no `roles` field means all three roles and an empty list means Auto (`:127-160`). It touches no other knob. If the file is missing or has no tokens it returns silently (`:1587`).

So a following knobs call never races with anything `selectPreset` loads, and a following roles call always overrides the file's roles, in a guaranteed order. The only exposure is the one-frame window in Q3.b: with the two commands posted back to back, I estimate about one stone in a hundred plays a single 40 ms frame with the file's roles (INFERRED).

#### Q3.d Can a slot file be overwritten between its write and the `selectPreset` that reads it

- Not as a torn file. `atomic_write_json` writes a temporary file and renames it (`src/mrt3_goose/export/a2a_presets.py:297-303`). VERIFIED.
- Not within one morph. The worker writes a slot, then blocks in the HTTP call until the bridge has delivered the command and waited for the apply, and reuses that slot two stones later. VERIFIED from `server.py:1549-1591`; that the app reads the file within milliseconds of delivery is INFERRED.
- Yes, when two pushers overlap. One case is two overlapping `send_to_a2a` calls (race R7). The other is two Python servers at once: the standalone `prompt_roulette.py serve` defaults to port 8765 and Practice Studio's sidecar to 8766, so they are designed to coexist, and they share the preset directory and the slot names with no shared generation. VERIFIED by reading; not reproduced.
- One more case of the same kind: `send_to_a2a` rewrites the final file, usually `roulette_live.json`, at the start of every send (`server.py:1471`), up to 25 s before selecting it. Anything that selects `roulette_live` in between, such as a restore of a snapshot that saved that id, gets the new target early. VERIFIED.

#### Q3.e Race catalogue

Each entry gives the interleaving, the musical consequence, and why nothing prevents it. All are VERIFIED by reading the cited code unless a step is marked INFERRED. None was reproduced against a live app, because sending requests to the bridge was out of bounds.

**R1. A running roulette morph replaces a prompt chosen elsewhere.** This is the dossier's first bullet. Default morph: 6 s, 6 stones, one push per second.

1. 0.0 s: `send_to_a2a` pushes stone 1 to `glide_roulette_morph_a` and starts the worker (`server.py:1525-1600`).
2. 0.4 s: the player clicks a ladder rung, or a section change fires `applySectionRung`, or a profile restore runs. The driver thread sends its `selectPreset` and that prompt is live.
3. 1.0 s: the worker wakes, finds `_morph_gen` unchanged because nothing called `cancel_active_morph()`, writes slot B and sends `selectPreset(glide_roulette_morph_b)` together with the roles it read at 0.0 s (`:1551-1578`).
4. 2.0 to 5.0 s: stones 3 to 5, then `roulette_live`.

Consequence: the rung or restored preset plays for 0.6 s and is gone; the band ends on the roulette target with the roles from before the click. `GlideEngine` still believes its rung is active, because it never compares against the reported prompt, and `LadderPanel` treats any id starting with `glide_` as a ladder stone and keeps showing the last rung label as active (`mrt-ui/LadderPanel.java:265-268`, `:385-390`), so the screen hides what happened. The dossier's "4 s later" holds only for a 25 s morph; at the default it is at most 1 s.
Why nothing prevents it: `cancel_active_morph()` has one caller (`server.py:1392`), no route exposes it (`:1811-2017`), and `mrt-ui` has no reference to the sidecar.

**R2. Stones re-apply roles from the start of the morph.** With Pin Roles on, `roles_param` is computed once from status (`server.py:1499-1502`) and sent with every stone (`:1576`). If the player engages Groove Lock while roles are Auto, the lock pins bass+drums+other, and the next stone sets Auto again; the Groove Lock button stays lit. With Pin Roles off no roles are sent, and since every stone file is written with all three roles (`:1166`) and `selectPreset` applies the file's roles (Q3.c), an unpinned roulette send forces bass+drums+other on every stone, overriding an Auto profile. Nothing prevents either.

**R3. Ladder LFO against roulette in Practice Studio.** Practice Studio replaces the console's Random action with the roulette panel's (`practice-studio/studio-app/.../StudioApp.java:379-381`). With a host action installed, `LadderPanel.triggerRandomPrompt` runs it and returns (`LadderPanel.java:343-351`); it never reaches `onPresetSelected`, so nothing calls `glideEngine.stop()` or cancels a dip.

1. The ladder LFO is running. The player presses `R`. Roulette stones start arriving.
2. Whenever the LFO crosses to a new stone it sends `selectPreset(S)`; the next roulette stone replaces `S`; after the morph lands, the LFO's next step replaces `roulette_live`.
3. If a roulette stone is handled within 120 ms after `S`, the page's debounced report shows the roulette slot, the bridge never sees `promptId == S`, and returns `applied:false` after 2.5 s. `handlePresetReply` clears `activePresetId` (`GlideEngine.java:806-818`), and on the next 100 ms tick the condition at `:761` re-sends `S`. The dwell check at `:756` does not apply to that branch.

Consequence: the prompt flips between two unrelated styles for the length of the morph, the Random pick does not survive the LFO's next step, and every failed apply stalls all Java commands for 2.5 s. I estimate step 3 at about one in eight ladder dispatches during a default morph (INFERRED from the 120 ms debounce and the 1 s cadence).

**R4. A stale coalesced command is sent after `stop()`.** `LatestOnly` keeps one waiting value while a request is in flight and submits it when the reply is delivered on the event thread (`mrt-core/.../api/LatestOnly.java:35-55`). `GlideEngine.stop()` (`:261-273`) and `KnobGlideEngine.stop()` (`:316-329`) do not call `dropWaiting()`; only `close()` does.

1. A rung walk is in progress; stone `S1` is in flight and `S2` is waiting.
2. With Smooth switch off, the player clicks a saved preset `X`. `onPresetSelected` calls `glideEngine.stop()` and submits `selectPreset(X)` (`MrtConsolePanel.java:654`, `:709`). The driver queue is now `S1` (running), `X`.
3. `S1`'s reply arrives on the event thread; the coalescer submits `S2`. The queue is `X`, `S2`.

Consequence: `X` is live for a few hundred milliseconds and is then replaced by ladder stone `S2`, permanently, because the engine is stopped. With Smooth switch on, the swap is sent after the dip and lands last, so the click survives. The ordering matters most for `restoreSnapshot`, which stops both engines and submits its restore task in the same event (`:330-363`): a waiting ladder stone replaces the restored preset, and a waiting LFO knob dispatch overwrites some of the restored knobs. It needs a waiting item at the moment of the click, which is likely during rung walks and while the Creativity LFO is moving.

**R5. `GlideEngine`'s pinned roles against `KnobGlideEngine`'s role switch.** Defaults: `pinRoles = true` and `switchRoles = true`. `GlideEngine` reads the roles to pin from `RoleAndKnobDeck.shownRoles` at send time (`GlideEngine.java:787-794`), a field refreshed from status reports (`RoleAndKnobDeck.java:391-395`).

1. The Creativity LFO crosses 0.65 and sends roles Auto.
2. Before the next status report reaches the deck (120 ms debounce plus up to one poll period), the ladder LFO dispatches a stone. It reads the old value, bass+drums+other, and sends it with the stone.
3. Roles are bass+drums+other. `KnobGlideEngine` recorded Auto as sent and does not re-send until it crosses the hysteresis band again.

Consequence: the Type-II half of the creativity sweep runs with pinned roles, or the Tight Pocket half runs in Auto, for up to half an LFO period. I estimate a few percent per crossing when both LFOs run (INFERRED). The field is also read from the tick thread without synchronisation.

The smooth preset click has the same flaw with a much wider window: `onPresetSelected` samples the roles to pin at click time (`MrtConsolePanel.java:655`) and sends them with the swap after the dip, 2.1 s later at the default and 8.75 s later at 25 s. Any role change in between, by the player or by the Creativity LFO, is undone by the swap.

**R6. The dip, swap and bloom sequence.** This is the dossier's second bullet. The state is two fields on the event thread, `presetTransitionGen` and `presetDipRestoreStyle`, plus a completion callback held inside `KnobGlideEngine`. That engine has one ramp slot: every `transitionTo` begins with `clearTargetMorphLocked()` (`KnobGlideEngine.java:485`), which drops the ramp in progress, even one over different knobs, and discards its callback without running it (`:786-793`). The same method is called from `notifyManualKnobEdit`, `setDirectPosition`, `nudge`, `start`, `stop` and `resetHome`.

- **R6a, second preset click during the bloom.** The restore value is nulled when the bloom starts (`MrtConsolePanel.java:693-694`). A click during the bloom therefore takes `liveStyle` from the status-reported, mid-bloom value (`:660-664`), dips from there, and blooms back to that lower value. Each click that lands mid-bloom lowers the resting Style Strength again, down to a floor of about 0.45, below which the smooth path is skipped (`:666`). Consequence: auditioning presets quickly drains Style Strength, so prompts lose their grip, with only the slider position as a clue. The bloom lasts 3.9 s at the default and 16 s at 25 s, so this is easy to hit.
- **R6b, rung click, ladder change or anything else that calls `cancelPresetDipState()` during the dip or while the swap request is in flight.** That method only bumps the generation and nulls the restore value (`:624-629`). The dip ramp inside `KnobGlideEngine` keeps running to the floor, and the callback then sees a stale generation and returns (`:686-688`, `:690-692`). Consequence: Style Strength stays at 0.4 under the new rung. Profile clicks, Live Defaults and profile restores are unaffected, because they set Style Strength themselves.
- **R6c, the player moves any knob or the pedal during the dip.** `notifyManualKnobEdit` cancels the ramp whichever knob was moved, and with it the callback (`KnobGlideEngine.java:580-581`); a pedal bound to the engine does the same through `setDirectPosition` (`:715`). Consequence: the preset is never selected, no message is shown, and Style Strength stays wherever the dip had reached, unless Style was the knob being moved.
- **R6d, Groove Lock toggled during the dip.** `setGrooveLock` cancels the dip state and starts its own ramp (`MrtConsolePanel.java:499-532`), which discards the dip's callback. The Groove Lock overlay does not contain Style Strength and the saved-knob set covers only the overlay's keys (`:505-515`). Consequence: the preset is never selected, and Style Strength is stuck at its mid-dip value both during the lock and after release.
- **R6e, Creativity LFO running.** The LFO is paused while a ramp is active (`KnobGlideEngine.java:633`) and resumes when the dip ends. Its rate limit lets it send again 0.35 s after the dip's last update (`:989-996`). The bloom cannot start until the dip's final knob call and the preset call have both returned, which I estimate at 0.3 to 0.5 s (INFERRED from the bridge's waits). Consequence: in a good share of swaps the LFO pushes Style Strength back to its own value in one step just as the preset changes, and the bloom then has nothing to do.
- **R6f, preset click while another ramp is running.** The dip replaces a profile ramp, a Groove Lock engage ramp or a Groove Lock release ramp that is still in progress (each lasts `KnobGlideConfig.transitionSec`, 6 s by default). Consequence: a profile clicked less than 6 s before the preset stays half applied, with every knob frozen part-way and its role change unsent if the ramp had not reached its midpoint (`:911`); a Groove Lock engaged less than 6 s before stays half engaged with its button lit; and an interrupted release is race R11.
- **What does work:** a second click during the dip. The new dip restarts from the current value and keeps the original restore value.

So the answer to "does it cancel cleanly in every ordering" is no. Of the orderings examined, only a repeated click during the dip is handled.

**R7. Two overlapping `send_to_a2a` calls.** `cancel_active_morph()` runs before `_send_lock` is taken (`server.py:1392-1393`).

1. Request 1 holds the lock and is encoding.
2. Request 2 arrives on another handler thread (the server is a `ThreadingHTTPServer`, `:1711`), cancels a morph that does not exist yet, and waits for the lock.
3. Request 1 starts its worker and releases the lock.
4. Request 2 takes the direct-push path, for example because Smooth is off or the plan has one element. That path does not bump `_morph_gen` (`:1601-1615`), so request 1's worker carries on and finishes on request 1's target.

Consequence: the earlier pick wins. It needs two clients, since the roulette panel's `busy` flag prevents it from one panel (`practice-studio/studio-roulette/.../PromptRoulettePanel.java:797`, `:868`). Low probability.

**R8. Client timeout shorter than the bridge's worst case.** The push uses a 4.0 s timeout (`server.py:1177`); the bridge can take 3.0 s to deliver plus 2.5 s to wait. On timeout the worker logs a warning and returns (`:1579-1586`). Consequence: the live prompt is left on an intermediate stone, neither old nor new, while the UI still says it is gliding.

**R9. Restore.** See bullet 3 in Q3.g.

**R10. A manual knob edit against a stale LFO dispatch.** Same mechanism as R4 across two coalescers. The deck submits the player's value; an LFO dispatch computed earlier is waiting in the engine's coalescer and is submitted afterwards. `notifyManualKnobEdit` has already recorded the player's value as sent (`KnobGlideEngine.java:572`), so the engine does not correct it. Consequence: the slider snaps back to a stale LFO value until the 15 s manual hold and the ease have passed.

**R11. Groove Lock release interrupted.** Release starts a ramp whose completion callback un-holds the LFOs (`MrtConsolePanel.java:538-548`). A manual knob edit, pedal move, nudge, smooth preset click or profile click during the ramp discards the callback (R6, one ramp slot). Consequence: the LFOs that the lock had held stay held with no indication, and after a knob edit or preset click the knobs also stop part-way between lock values and saved values.

**R12. Sidecar restart during a morph.** `HttpMusicCoCaSidecar.setIndexDbPath` terminates the Python process when the index database changes (`HttpMusicCoCaSidecar.java:116-125`, `:340-357`). Consequence: the live prompt is left on an intermediate stone.

**Already safe, with what prevents the problem [VERIFIED].**

- Java commands cannot interleave at the transport: one driver thread.
- One roulette send after another is safe: the cancel at entry plus the generation check stop the old worker.
- Torn preset files cannot be read: atomic rename.
- No knob, role or preset change resets model state, as the dossier says.
- `selectPreset` followed by roles is applied in order.
- A text prompt that has finished encoding cannot resurface after a preset: `set_style_tokens` masks the engine's tokens (`HelloA2aProcessor.mm:1014-1023`). An encode still in flight is the exception (section 3, item 11).

#### Q3.f The fix

**Recommendation: arbitrate at the bridge with a prompt epoch (F1), resolve roles at the bridge (F2), add the cancel endpoint for promptness and UI (F3), and make the local Java repairs in F4.** A cancel endpoint alone is not enough, and a single-writer rewrite is not needed yet. The reasoning is at the end of this section.

**F1. Prompt epoch in `MrtBridgeServer`.** Definitions: a **takeover** is a prompt change that should win over whatever is in progress, such as a click, a restore, or stone 1 of a morph. A **continuation** is a follow-up that should apply only if nobody has taken over since: stones 2 to N, LFO stones, rung-walk steps. The **prompt epoch** is an integer the bridge increments on every takeover.

```
GET /api/preset?id=<id>[&roles=<csv>|auto|keep][&owner=<label>][&if_epoch=<n>]
GET /api/prompt?text=<text>[&owner=<label>]
GET /api/claim?owner=<label>
```

- Without `if_epoch` the request is a takeover: inside the existing critical section, just before the commands are added to the queue (`MrtBridgeServer.java:592`), do `promptEpoch++` and `promptOwner = owner` (default `"anon"`), then queue as today.
- With `if_epoch=n` it is a continuation: at the same point, if `promptEpoch != n`, queue nothing and reply HTTP 412 with `{"ok":false,"superseded":true,"prompt_epoch":<current>,"prompt_owner":"<current>"}`. Otherwise queue without changing the epoch. Use 412 and not 409, because the bridge already answers 409 for "not connected" and "loading a model" (`:584-590`).
- `/api/claim` is a takeover that queues nothing. It lets a writer take ownership before it has a prompt to send (the dip, below), and it is also a way to stop every morph from any process without knowing who is running one.
- Every reply and `/api/status` gain top-level `"prompt_epoch"` and `"prompt_owner"`.
- A new page session (`:366-372`) increments the epoch.
- Requests without the new parameters behave exactly as today, so old clients keep working.
- Suggested owner labels: `roulette`, `console-preset`, `ladder` (rung clicks and LFO start), `conductor` (Practice Studio section changes), `restore`, `text`.

Because the comparison happens in the same critical section that fixes the command order, a stale stone cannot be delivered after a newer takeover, in any process, with no extra round trip. Name the field `promptEpoch`; the server already has an unrelated `pollEpoch`. Clients must read their stored epoch at the moment a request is actually sent, not when it is computed: in `GlideEngine` that is inside `sendCoalescedPreset`, after the previous reply has been handled.

A later refinement, not needed for the races above: treat a prompt change made in Hello A2A's own window as a takeover. In the `/__bridge/state` handler (`:279-288`), if the reported `promptId` differs from the last id the bridge commanded and no prompt command was delivered in the last second, increment the epoch with owner `"app-ui"`.

**F2. `roles=keep`.** The bridge records the roles of the last `setRoles` command it queued, from either `/api/roles` or `/api/preset`, and when. For `roles=keep` it appends a `setRoles` carrying those roles if such a command was queued in the last second, otherwise the roles in the latest state report, otherwise nothing. Clients stop sampling roles themselves: `GlideEngine.sendCoalescedPreset` and `MrtConsolePanel.dispatchPresetNow` send `keep` instead of calling the supplier, and Python sends `keep` on every stone when Pin Roles is on. This closes R2 and R5 and removes the cross-thread read. An older bridge answers 400 to `roles=keep` (`:470-475`), so Python should use it only when `/api/status` shows `prompt_epoch`.

**F3. Python.**

- Stone 1 is a takeover with `owner=roulette`; keep the epoch from its reply. Stones 2 to N and the final push carry `if_epoch`. On a 412 with `superseded`, the worker exits, records state `superseded`, and touches nothing.
- Add one `_push_lock` held around the generation check, the file write and the HTTP call, for every push. This closes R7's file overlap.
- Call `cancel_active_morph()` again immediately after acquiring `_send_lock`, and bump `_morph_gen` on the direct-push path too. This closes R7.
- Raise the push timeout to 6.5 s. If any push, stone 1 included, fails or is left unverified for a reason other than supersession, make one direct push of the final target, so the prompt never rests on a stone, and record state `failed` with the error. Today an unverified stone 1 ends the send with the stone possibly live (`server.py:1535`).
- Verify with the first three tokens, not four, and use `tokens_matched`: today it is computed (`:1339`) and ignored by `sent_live` (`:1617`).
- New route:

```
POST /api/cancel_morph        body: {"mode": "stop" | "finish", "reason": "<text>"}     (mode defaults to "stop")
200: {"ok": true, "was_active": <bool>, "mode": "stop", "stopped_at_step": <i>, "total_steps": <n>,
      "live_preset_id": "<last id this process pushed, or empty>", "target_preset_id": "<final id>"}
```

  Contract: when the response is sent, no further bridge request will be made for the cancelled morph. Implementation: bump the generation and set the event under `_morph_lock`, then acquire and release `_push_lock`, which waits out a push already in flight. `"finish"` additionally pushes the final target as a takeover and verifies it. The call is idempotent, and with no morph running returns `was_active: false`.
- Extend the existing `GET /api/a2a/status` (`:1829`) with `"morph": {"state": "idle|running|done|superseded|failed|cancelled", "step": i, "total": n, "target_preset_id": "...", "error": "..."}`.

Who calls `cancel_morph`, and when: (1) `HttpMusicCoCaSidecar`, with `mode: "finish"` and a 3 s bound, before it terminates the process in `stopManagedProcessLocked`; this closes R12. (2) Practice Studio, fire-and-forget with `mode: "stop"`, when a status reply shows `prompt_owner` has changed away from `roulette` while it believes a morph is running; this only frees the thread sooner, since the epoch already blocks the stones. (3) A "stop morph" control, if one is added. `GlideEngine` and the rest of `mrt-core` never call it, so the core library stays unaware of the sidecar.

**F4. Java local repairs.**

1. `stop()` in both engines: `synchronized (dispatchLock) { coalescer.dropWaiting(); }`. Closes R4. For R10, `KnobGlideEngine.notifyManualKnobEdit` does the same. One caution for the knob engine: it records values as sent when it computes the dispatch, before the coalescer has sent anything (`lastSentKnobs.putAll` in `emitKnobDiffLocked`, `KnobGlideEngine.java:1044`), so after dropping a waiting dispatch it must forget those values, for example by removing the dropped knobs from `lastSentKnobs`, or it will believe they were delivered.
2. Change `KnobGlideEngine.transitionTo`'s `Runnable onComplete` to a callback invoked exactly once with `true` when the target is reached and `false` when the ramp is superseded or cancelled. `clearTargetMorphLocked()` returns the pending callback so the caller can run it outside the lock with `false`. The structural version of this repair, which also closes R6f, is to keep one ramp per knob instead of one ramp slot: `transitionTo` replaces ramps only for the knobs it names, `notifyManualKnobEdit(knob)` cancels only that knob's ramp, and a transition reports `true` when all of its knobs arrive and `false` as soon as another ramp or a manual edit takes one of them. With that, a dip over Style Strength no longer interrupts a profile or Groove Lock ramp over other knobs, and moving an unrelated slider no longer cancels the dip.
3. Replace the two dip fields in `MrtConsolePanel` with one `PresetSwap` record holding `presetId`, `restoreStyle` and `phase` (dip, swap or bloom), with these rules for every way a swap can end other than a completed bloom:
   - **Carried over.** A new preset click while a swap exists inherits its `restoreStyle` in every phase, and `restoreStyle` is cleared only when a bloom reports `true` (closes R6a).
   - **Abandoned**, when another prompt gesture replaces the swap (rung click, ladder change, restore, external takeover): the preset is not dispatched, and Style Strength ramps back to `restoreStyle` over about 1 s unless the caller sets Style Strength itself (closes R6b).
   - **Interrupted**, when the dip reports `false` because something other than a prompt gesture took the ramp (knob edit, pedal, Groove Lock, profile click): dispatch the preset at once, then restore Style Strength unless the interrupting action set it (closes R6c and R6d). While the engine still has a single ramp slot, a caller that starts its own ramp straight afterwards, as Groove Lock does, has to add `STYLE_STRENGTH -> restoreStyle` to its own target map, because a separate restore ramp would be replaced; with per-knob ramps the restore simply runs alongside.
   - While a swap is in the dip or swap phase the Creativity LFO leaves Style Strength alone (closes R6e). The Groove Lock release un-holds the LFOs on `true` or `false` (closes R11). Roles are sent as `keep` (F2), not sampled at click time.
4. `GlideEngine`: user gestures (`start`, `jumpToRung`, `stepRung`, `nudge`, pedal and trigger events) send takeovers and store the epoch from the reply; tick-driven dispatches send `if_epoch`. On a superseded reply, set `holding = true`, keep `activePresetId`, and put the new owner in the snapshot so the UI can show "paused, prompt taken over by roulette". On `applied:false` without supersession, do not clear `activePresetId` straight away; retry at most once per `minDwellSec`. Closes R3.
5. `MrtConsolePanel.onPresetSelected`, smooth path: call `/api/claim` at click time so a running roulette morph stops at once rather than after the dip, then send the swap with `if_epoch`.
6. Add `MrtConsolePanel.beginExternalPromptTakeover()`, which cancels the dip with restore and stops `GlideEngine`, and have Practice Studio call it from the random action wrapper before the roulette send.

**One decision for the user.** With last-takeover-wins, an automatic section change through `MrtLadderConductor` ends a roulette morph the player chose a moment earlier. If manual picks should outrank automation, have the conductor skip its jump while `prompt_owner` is `roulette` or `console-preset` and the takeover is younger than `GlideEngine.MANUAL_HOLD_SEC` (20 s). I would default to that.

**F5. A stopgap that needs no bridge change.** Before each stone from the second onwards, the worker reads status and continues only if `prompt_id` is the slot it last pushed and the first three tokens match. This is about eight lines. It stops the morph in most orderings of R1 but not when the other writer's command arrived less than about 0.2 s before the stone, because the status the worker reads is the page's last report, which lags by the 120 ms debounce plus delivery. That leaves a miss rate of roughly one in five at a 1 s cadence and one in twenty at 4 s, and more if the app's page is slowed in the background (INFERRED). Ship it while F1 is being built, then keep it as a second check.

**Why this design.**

- A cancel endpoint alone is a point fix with three holes. Cancellation crosses a process boundary, so unless every Java prompt path calls the endpoint and waits for it before sending its own command, a stone already past its generation check still lands afterwards. There are at least seven such paths, and the standalone console does not know the sidecar's address. And it does nothing about a second Python process or the future MIDI and pedal writers.
- The bridge is the one place every writer in every process already passes through, and it already holds a lock at the moment the order is fixed. One integer compared there makes a stale stone impossible instead of unlikely, and it costs about 40 lines in the bridge plus one parameter in each client.
- A single-writer design, in which Python only encodes and plans and a Java prompt director writes the stone files and sequences every `selectPreset`, is the cleaner end state: one owner, one cancellation path, progress in the UI. It is practical, because a stone is a JSON file and a command, and planning could move to Java with the codebook as a 38 MB resource. But it is a larger change that also touches the web UI's send path, and the epoch remains useful afterwards for changes made in Hello A2A's own window. Treat it as the Phase 2 direction, not a precondition.
- If experiment E4 favours the depth dip or the hard switch, the Python morph disappears and with it R1, R2, R7, R8 and R12. Run E4 before investing in the planner rewrite, though not before F1, which also protects the ladder paths.

#### Q3.g The three bullets, answered

1. *A Python morph is mid-flight when the user starts `GlideEngine`, clicks a rung, or loads a `StudioProfileSnapshot`.* Confirmed, R1, with two corrections: the overwrite comes within 1 s at the default cadence, and roles are overwritten too (R2). For a profile load, `restoreSnapshot` stops both Java engines but has no handle on the Python morph; the restored preset is replaced by the next stone and the restored roles by that stone's stale roles. One accidental exception: if the profile also switches the roulette database, `applyFilterState` kills the sidecar (R12) and the morph ends there. Fix: F1, F2, F3.
2. *The dip is halfway down when the user drags the Style slider or toggles Groove Lock.* It does not cancel cleanly. Dragging any slider cancels the ramp and silently drops the preset swap (R6c); toggling Groove Lock drops the swap and leaves Style Strength at its mid-dip value through and after the lock (R6d). Four further orderings are broken: R6a, R6b, R6e, R6f. Fix: F4 items 2 and 3.
3. *Does Hello A2A apply `selectPreset`, `knobs` and `roles` from `applyRestoredRemoteStateOnEdt` atomically?* No. As the dossier says, they run one after another inside one driver task (`MrtConsolePanel.java:426-446`); each is its own blocking HTTP request to the bridge, and from the bridge's waits I estimate the task at 0.4 to 1 s in all. They are ordered, and no other Java command can come between them because the driver has one thread. They are not atomic against the model, which may run frames between them, and not against Python, whose stone can land between any two. `selectPreset` does load roles from the preset file (Q3.c), but the first call already carries the target roles, which the bridge queues as an adjacent `setRoles`, and the third call repeats them, so there is no race between the preset's roles and `api.roles`. The third call is redundant against Java but usefully re-asserts roles if a Python stone slipped in. The real gaps are the waiting LFO dispatch that can land after the restore (R4) and the Python morph (R1).

---

### Q4. Maintainability and decomposition

#### Q4.1 Extract a shared LFO and transition kernel before MIDI bindings?

Yes, a small one, before MIDI; do not merge the two engines.

Why before MIDI: three defects exist in both engines because the code is duplicated (VERIFIED): `stop()` leaving a waiting dispatch (R4), manual-hold timers that use wall-clock time and keep running while the engine is held (`GlideEngine.java:617-623`, `KnobGlideEngine.java:769-775`), and completion or reply handling with no notion of being superseded. MIDI and pedal bindings will drive exactly these paths, `onTrigger` and `setDirectPosition` from another thread at controller rates, and every new entry point multiplies the orderings in R6 and R11.

Why not merge: the outputs differ in kind. One engine picks a discrete stone index with dwell and hysteresis; the other emits a map of quantised continuous knobs with per-knob diffs. A merged class would be a larger version of the same problem.

Extract into `mrt-core/.../glide/`, all pure, with no threads and no I/O:

| Class | Replaces | Notes |
|---|---|---|
| `LfoPhase` | phase, elapsed time, cycle count, random walk and preview sampling, duplicated at `GlideEngine.java:480-502` and `KnobGlideEngine.java:627-648` | `advance(dt, period, shape)`, `position(shape)`, `preview(shape, n)` |
| `ManualHold` | hold-then-ease logic at `GlideEngine.java:721-732` and `KnobGlideEngine.java:949-960` | runs on engine time that does not advance while held |
| `CosineEase` | `0.5 - 0.5 * cos(pi * u)` at six sites | `blend(u)` |
| `GatedDispatcher<T>` | `LatestOnly` plus the dispatch lock in each engine | adds `invalidate()`, which drops the waiting value and marks the in-flight reply stale; `stop()` calls it. For knobs it should hold the wanted state and compute the difference against what was last delivered at the moment it sends, so a dropped dispatch cannot leave the engine believing a value was sent (today `lastSentKnobs` is updated when the dispatch is computed, `KnobGlideEngine.java:1044`) |
| `Transition` handle | the bare completion `Runnable` | reports completed or cancelled exactly once (F4 item 2) |

Each engine remains a thin state machine over these. I estimate the kernel at roughly 250 lines, and its tests need no scheduler or driver. In the same change, take knob quantisation from one table that records the model's bins (M5).

One consequence of the wall-clock hold timers is worth a test of its own (INFERRED): if the player moves a knob and the engine is then held for longer than the hold plus the ease, for example by Groove Lock, the manual override has expired by the time the hold ends, so the ease-back is skipped and the position steps to the LFO's at once. The step is small unless the LFO had travelled far between the edit and the hold.

#### Q4.2 The cleanest split of `server.py`

The file has four separable parts (VERIFIED by line range): constants and helpers (1 to about 200), the embedded HTML and JavaScript page (about 200 to 1036), `PromptRouletteApp` (1039 to 1710), and the server class with the route handler (1711 to 2053). `send_to_a2a` alone is 285 lines (1370 to 1655) and mixes source resolution, encoding, file writing, planning, thread management and message formatting.

| Step | New module | Contents | Why here |
|---|---|---|---|
| 1 | `prompts/static/roulette.html` | the embedded page, loaded with `importlib.resources` | pure move, removes about 835 lines, no behaviour change |
| 2 | `prompts/bridge_client.py` | `BridgeClient`: `status()` returning a typed record including `knobs.style_resolution`, `prompt_epoch` and `prompt_owner`; `select_preset(id, roles, owner, if_epoch)`; the timeout; the push lock | every bridge assumption in one place; F3 lands here |
| 3 | `prompts/morph.py` | pure `build_morph_plan` and `push_times` (Q2.1); `resolve_morph_start` (Q2.2); `MorphController` owning the generation, cancel event, worker thread, last-live record and state, with `start`, `cancel(mode)` and `status()`, and an injectable sleep and clock | planner testable without threads; controller testable without HTTP |
| 4 | `prompts/style_source.py` | "what is being encoded": roulette window, saved WAV, and later a Real Loops `accomp_prompt_10s.wav`, each returning audio, title, provenance and preset id | the two inline branches at `:1395-1458` become three without growing `send_to_a2a` |
| 5 | `prompts/app.py`, `prompts/http_handler.py`, thin `server.py` | use cases; routes, including `POST /api/cancel_morph`; server class taking `--morph-sec` and `--morph-steps` | `send_to_a2a` becomes about 60 lines of composition |

Do steps 1 to 3 before adding the cancel endpoint, since the endpoint is three lines once `MorphController` exists and awkward before. For the Real Loops source, give it its own allow-listed root directory; do not loosen `resolve_saved_path` (`:1189-1195`), which confines saved files to the save directory. The 25 s morph needs no structural change, only the parameter plumbing in Q2.1; `morph_sec` is already clamped to 30 and `morph_steps` to 12 (`:1072-1073`).

---

## 3. Silent failure modes and missing tests the dossier did not ask about

### Silent failure modes

All VERIFIED by reading unless marked.

1. **A missing ladder stone file saturates the driver thread.** `selectPreset` of a missing file is a silent no-op in the app, the bridge returns `applied:false` after 2.5 s, `GlideEngine` clears `activePresetId` and re-sends on its next tick (`GlideEngine.java:761`, `:806-818`). While the LFO rests on that stone the driver thread spends nearly all its time in 2.5 s calls, so knob edits and status polls lag by up to 2.5 s. Fix: F4 item 4.
2. **"Applied" can be confirmed from stale state.** Re-selecting an id that is already live passes the bridge check at once (`MrtBridgeServer.java:625`), and Python's verification compares only the id. Repeated direct pushes to `roulette_live` are therefore never really verified. Fix: give every push a unique title (stones already have one) and have `_verify_preset_applied` compare the reported `prompt` title and the first three tokens as well as the id.
3. **The console mislabels a roulette morph as a ladder stone**, and a snapshot taken during a morph saves no preset at all (`MrtConsolePanel.java:282`). A snapshot taken afterwards saves `roulette_live`, a file that every later roulette send overwrites, so restoring that profile selects whatever was auditioned last. Fix: distinguish morph slots from ladder stones in `PresetStore`, and when saving a profile whose prompt is `roulette_live`, copy the file to a named preset and store that id.
4. **A snapshot stores live knob values while Groove Lock is engaged or a dip is in progress** (`MrtConsolePanel.java:292-294`). A profile or last-session file saved then restores Temp 0.68, Top-K 10 and `k=6`, or a mid-dip Style Strength, with no lock state. Fix: capture the pre-lock or pre-dip values.
5. **Peak / Shred hard-clips the guitar going into the model** if input peaks exceed -4 dBFS (M9). Check the input meter at that profile; if it clips, lower the profile's gain to +2 dB.
6. **Unpinned roulette forces bass+drums+other** (R2). The checkbox reads as "leave roles alone" but behaves as "use the preset's roles", which for roulette files is always all three.
7. **Practice Studio publishes `PromptSelectedEvent` with the final preset id when stone 1 lands** (`PromptRoulettePanel.java:879-882`), up to 25 s before that prompt is live, and nothing corrects it if the morph is superseded or fails.
8. **The morph test does not test cancellation.** `test_send_to_a2a_live_slerp_morph_and_cancellation` (`tests/test_prompt_sampler.py:516-625`) waits for the morph to finish and then sends with smoothing off.
9. **Stone files are valid for any reader at any time.** Nothing marks `glide_roulette_morph_a.json` as transient, so Hello A2A's own preset list can show them between morphs (INFERRED: they are in the user preset directory, which the app lists).
10. **`setIndexDbPath` can block the Swing event thread for up to 4 s** when called from `applyFilterState` during a profile load (`HttpMusicCoCaSidecar.java:340-357`). This belongs to review 3; noted here because it is the R12 path.
11. **A preset selected while a text prompt is still encoding is replaced by the text prompt when the encode finishes. [INFERRED]** `set_style_tokens` masks the engine's tokens and clears its pending texts (`core/src/mlx_engine.cpp:1792-1804`), but an encode already running on the engine's own thread still writes its tokens when it completes (`:2347`), and the processor adopts any successful engine tokens that differ from the current ones (`HelloA2aProcessor.mm:1078-1088`). This is upstream behaviour and only matters if a text prompt and a preset are sent within the encode time of each other; the restore path sends one or the other, never both.
12. **Hello A2A starts with auto-increment on, which moves the style input every second.** The app's default increments the sub-sub-variant once per second (`HelloA2aController.mm:293-294`), which shifts tokens 3 to 11 (`HelloA2aProcessor.mm:1109-1135`). At `k=4` that is a new fourth codeword every second, a measured median jump of 0.28, as large as a morph stone. The console's profiles and Live Defaults set the three auto-increment knobs to 0 (`MrtProfiles.java:57-70`), but a session in which neither has been applied runs with it on. VERIFIED for the default and the token arithmetic; that it is audible is HYPOTHESIS. Confirm the knobs read 0 before judging any morph by ear.

### Missing tests

| # | Where | Test | Asserts |
|---|---|---|---|
| T1 | `tests/test_prompt_sampler.py` | cancel during a morph with a 0.2 s step | no push after `cancel_active_morph()` returns; `wait_for_morph` is true |
| T2 | same | fake status reports another `promptId` after stone 2 | the worker stops and pushes nothing more (after F5) |
| T3 | same | push A, then status shows a different prompt and tokens, then send B | the first pushed stone is not on the arc from A (after Q2.2) |
| T4 | same | two threads call `send_to_a2a`; the second takes the direct path | the first worker pushes nothing after the second returns (R7) |
| T5 | same | `http_get` raises on stone 3 | exactly one more push, of the final target; state `failed` (R8) |
| T6 | new `tests/test_morph_plan.py` | planner with the real codebook | consecutive stones differ in the first `k` tokens; neither end's prefix appears; largest jump is no more than the direct jump |
| T7 | `MrtBridgeServerContractTest` | prompt epoch and `roles=keep` | takeover increments; stale `if_epoch` returns 412 and queues nothing; `keep` resolves to the last commanded roles |
| T8 | `MrtConsolePanelTest` | the R6 orderings (a to f) and R11 | Style Strength ends at its original value; the preset is selected unless a prompt gesture replaced it; a profile or Groove Lock ramp interrupted by a preset click still reaches its targets; LFOs are un-held |
| T9 | `GlideEngineTest`, `KnobGlideEngineTest` | `stop()` with a waiting dispatch, then deliver the reply | nothing further is submitted (R4) |
| T10 | `GlideEngineTest` | `applied:false`, and a superseded reply | no re-send on the next tick; superseded sets holding (R3) |
| T11 | `MrtKnobTableTest` | guidance knob steps and profile values | steps equal the model's bins; every profile value is a bin centre (M5) |
| T12 | `KnobGlideEngineTest` | Creativity LFO running across a dip | no Style Strength dispatch between dip end and bloom start (R6e) |

---

## 4. Dossier inaccuracies

Each item is VERIFIED against the code cited above.

1. **The bridge is not Hello A2A's.** Port 62422 is served by the project's `MrtBridgeServer`; Hello A2A is its client. This matters because the arbitration fix can live in project code.
2. **"Four independent async writers."** The three Java writers share one driver thread and are serialised. Only Python is concurrent at the transport. Practice Studio's `MrtLadderConductor` and the roulette panel are additional initiators.
3. **Q1.1, "the 6-layer Depthformer cling tightly to its 40 s self-history KV cache."** The 6-layer depth decoder has no state across frames; the cache is 50 frames (2.0 s) per layer in the 10-layer temporal decoder and encoder. 40 s is the training window. The code comment at `MrtProfiles.java:36-41` repeats the claim.
4. **Q1.1, lowering temperature only on coarse RVQ levels "if ever exposed".** It is not exposed in the batch-1 export.
5. **Q1.2, "`dad_alpha < 1.0` ... weaken guitar anchoring".** Lower `dad_alpha` attenuates the model's attention to its own past, which upstream describes as increasing reliance on the input. AGENTS.md's finding concerns training.
6. **Omission: knobs are "applied on the next 40 ms frame".** The timing is right, but Style, Input and Role Strength are binned at 0.2, 0.1 and 0.2 inside the model, so they are not continuous controls.
7. **Q2.3, Style Strength 0.35 lets "the unconditioned band prior take over".** The model receives 0.4, which is above the plain conditional setting of 0; the style-free setting is -1.
8. **The dip is described as the path for presets "without a cached 768-d embedding".** That is the design reason, not a condition in the code: `onPresetSelected` dips on every console preset click when Smooth switch is on. A clarification more than an error.
9. **Q2.1, the planner "samples `max_steps = 6` points".** It tokenises 28 interior points, keeps prefix changes, then subsamples by list index.
10. **"`send_to_a2a`, `server.py:1342-1577`".** It is at 1370 to 1655.
11. **Stone 1 is "verified applied via `:62422/api/status`".** Verification compares only `promptId`; the token comparison is computed and unused.
12. **Q3, "will overwrite ... 4 s later".** Right for the 25 s morph the bullet assumes. At the shipped default of 6 s it is at most 1 s, and no shipped client sends `morph_sec`.
13. **Slots are "hidden".** They are hidden from the console's preset dropdown, but the ladder panel shows them as the last active rung.

Confirmed as stated: the profile table in section 2.1 matches `MrtProfiles.java:92-120`; no knob change resets the cache; `selectPreset` reads user presets from disk on every call at `HelloA2aController.mm:1575`; the restore runs as one sequential driver task; the test counts 31 and 17; dip and bloom take 35 and 65 percent of the transition time; `isPersistableKnob` excludes the I/O offset.

---

## Appendix A. How the measurements were made

Everything ran on the CPU at low priority. The scripts lived in a temporary directory outside both repositories and are not kept, so the method is given in enough detail to repeat.

1. **Codebook.** The MusicCoCa quantiser `~/Documents/Magenta/magenta-rt-v3/resources/musiccoca/pretrained_vector_quantizer.tflite` takes a 768-vector and returns 12 tokens. Its 12 codebooks of 1024 by 768 were read from the graph's constants. A numpy residual quantiser over them reproduced the TFLite tokens on 300 of 300 synthetic vectors and 184 of 184 real embeddings. Mean codeword norm by level: 0.43, 0.27, 0.24, 0.20, 0.18, 0.16, 0.15, 0.14, 0.12, 0.11, 0.11, 0.10.
2. **Model table.** The tensor named in Q2.2 was read from `mrt3_base.safetensors` by header offset. For every level, rows 7 to 1030 match the codebook (largest absolute difference 2e-4), and rows 0 to 6, the reserved and mask tokens, are exactly zero.
3. **Prompts.** 184 windows from the roulette index of demixed accompaniment (opened read-only) were rendered and embedded with the same functions `send_to_a2a` uses.
4. **Paths.** For 300 random pairs with different first-four tokens, the arc was sampled at 2,049 points with the same SLERP as `slerp_unit` and each point quantised. Cell counts were identical at 16,385 points on a 30-pair check. The current planner was emulated line for line. "Best possible" subsets come from a dynamic program over the dense cell list that minimises the largest neighbour distance.
5. **Depth dip.** 2,000 random pairs; jumps computed between `q_4`, `q_3`, `q_2`, `q_1` of the old prompt, the two `q_1` vectors, and back up the new prompt.

Limits: one index database and random pairs, so the player's typical transitions may differ; every distance is in `q_k` space, which reaches the model through a linear layer whose stretch in different directions I did not measure; and none of it says how a jump of a given size sounds.

## Appendix B. Not verified

- How any of this sounds. H1 to H3 and experiments E1 to E4 are unrun, because they need the model on the GPU.
- MLX's rounding of an exact half, which decides the two boundary profile values.
- That the distilled guidance tokens reproduce the upstream formula (M6), and that Role Strength is inert in Auto.
- How far influence reaches beyond 2.0 s through the stacked layers.
- The probabilities and durations quoted for R3, R5, R6e, the one-frame role window, the restore task and the F5 miss rate; they are estimates from timings in the code.
- Any race against a live Hello A2A, including WebKit's treatment of the page's 120 ms timer when the window is hidden.
- The text-prompt case in section 3, item 11, beyond reading the three code sites cited there, and the behaviour of the live-input style mixer.
- How Hello A2A's auto-increment interacts with a preset in practice (section 3, item 12); I read the default and the token arithmetic, not a running app.
- `tests/test_train_loop.py` was counted, not executed.
- The response-lag figures quoted from `RESEARCH_POSSIBILITIES.md`.
