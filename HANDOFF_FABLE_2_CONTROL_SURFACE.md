# Handoff 2 of 3 — MRT3 control surface: glide engines, prompt arbitration, roulette morph

**For:** the implementing session. **Written:** 2026-12-30 by the review session.
**Source for every item:** `FABLE_REVIEW_2_RESPONSE.md` in this repo root. Labels below (R4, F1, M5, T7, "Q2.2") refer to that file, which has the mechanism, contracts and pseudocode. WP5 also takes four items from `FABLE_REVIEW_3_RESPONSE.md`, because they edit the same class.
**Repo touched:** `mrt3-goose` (`clients/java/mrt-core`, `clients/java/mrt-ui`, `src/mrt3_goose/prompts/server.py`, tests). WP6 rebuilds what `practice-studio` consumes.
**Run order:** second of three. Handoff 3 Part B depends on the bridge and console changes made here.

## One fact to hold on to

Port 62422 is served by this project's own `MrtBridgeServer` (`clients/java/mrt-core/.../bridge/`). Hello A2A is its client. So the arbitration fix lives in project code, and the three Java writers already share one driver thread. The only writer that is truly concurrent is the Python roulette server.

## Ground rules

- Follow `AGENTS.md`.
- Line numbers in the review are for `c716086`. Find sites by name if the code has moved.
- Reproduce before fixing. VERIFIED items: failing test first. INFERRED items: try to reproduce; if you cannot, leave the code alone and report it.
- One commit per work package, tests green first (`mvn -q -f clients/java/pom.xml test` and `uv run pytest tests/test_prompt_sampler.py`).
- No GPU and no model needed. Do not send test traffic to a live bridge while the user is playing.
- Do not start anything listed under "Deferred".

## WP1 — Small fixes

| # | What to do | Review ref | Test |
| --- | --- | --- | --- |
| 1.1 | `stop()` in `GlideEngine` and `KnobGlideEngine` drops the waiting coalesced dispatch. `notifyManualKnobEdit` does the same. After dropping, remove the dropped knobs from `lastSentKnobs` so the engine does not believe they were delivered. | R4, R10, F4 item 1 | T9 |
| 1.2 | Match the model's bins. In `MrtKnob`, step 0.2 for `STYLE_STRENGTH` and `ROLE_STRENGTH`, 0.1 for `INPUT_STRENGTH`. In `MrtProfiles`: Type-II Space Style 0.90 to 1.0, Band Leads Style 1.50 to 1.6, Dynamic Jam Role 1.50 to 1.4. `PRESET_DIP_STYLE_FLOOR` 0.35 to 0.4. | M5 | T11 |
| 1.3 | Python push robustness: timeout 6.5 s; if any push fails for a reason other than being superseded, push the final target once and record the state as failed; verify with the first three tokens and actually use `tokens_matched`; give every push a unique title. | R8, silent failure 2, F3 | T5 |
| 1.4 | Stagger the Creativity LFO's two discrete switches so they do not land on the same tick: roles at 0.40 / 0.60, style depth at 0.30 / 0.70. | Q1.2, "two smaller points" | Unit test on the thresholds |
| 1.5 | Correct the comment at `MrtProfiles.java:36-41`. There is no 40 s cache; the windows are 2.0 s per layer and the depth decoder keeps no state between frames. | M3 | None |

The two bin-centre choices for the boundary values (1.6 and 1.4) are the review session's defaults, chosen to keep each profile's intent. The user may change them.

## WP2 — Ramp completion and the preset-click dip

Review refs: R6 (a to f), R11, F4 items 2 and 3.

1. **`KnobGlideEngine.transitionTo` reports its outcome exactly once**: `true` when the target is reached, `false` when the ramp is superseded or cancelled. `clearTargetMorphLocked()` returns the pending callback so the caller runs it outside the lock with `false`.
2. **Groove Lock release un-holds the LFOs on `true` or `false`** (R11).
3. **Turn the Style Strength dip off by default.** Add a setting that defaults to off, with no new UI; when off, a preset click with Smooth switch on dispatches the preset directly. Reason: the dip is broken in six orderings and can leave Style Strength stuck low, the reviewer expects little audible benefit at 6 s, and listening experiment E4 may remove it altogether. The full `PresetSwap` state machine is deferred until E4 decides whether the dip stays.

Tests: the R11 ordering from T8, and a test that a superseded ramp's callback receives `false`.

## WP3 — Roulette morph start point and stopgap guard

Review refs: Q2.2, F5, R7. All in the Python prompt server.

1. **`_resolve_morph_start`**, tiers 1 and 3: use the cached embedding only if the live prompt id and the first three live tokens match it; otherwise send the target directly with no morph. Parse `knobs.style_resolution` in `bridge_status()`. Set `_last_live_preset_id` wherever the embedding is cached.
2. **Tier 2, decode the live tokens.** Add a build step that reads the single codebook tensor from `mrt3_base.safetensors` on the CPU, caches it as `.npy`, and asserts a numpy residual quantiser reproduces `LiveMusicCoCaEncoder.tokenize` on at least 100 real embeddings. Take the checkpoint path from configuration, not a hard-coded path.
3. **Stopgap guard (F5).** Before each stone from the second onward, read status and continue only if the live prompt id is the slot last pushed and the first three tokens match.
4. **Overlapping sends (R7).** Call `cancel_active_morph()` again after acquiring `_send_lock`, bump `_morph_gen` on the direct-push path, and hold one `_push_lock` around the generation check, the file write and the HTTP call.

Tests: T1 to T4. Replace the existing cancellation test, which does not test cancellation (silent failure 8).

## WP4 — Bridge arbitration

Review refs: F1, F2, F3, F4 items 4 to 6, Q4.2.

1. **Split `server.py` first**, steps 1 to 3 of Q4.2 only: move the embedded page to a static file, add `bridge_client.py`, add `morph.py` with the planner moved as is plus a `MorphController`. Pure moves, no behaviour change, tests green before going on.
2. **Prompt epoch in `MrtBridgeServer` (F1).** `owner` and `if_epoch` on `/api/preset`, `owner` on `/api/prompt`, new `/api/claim`. A stale `if_epoch` gets HTTP 412 with `superseded` and queues nothing. Status and every reply carry `prompt_epoch` and `prompt_owner`. Old clients behave exactly as before. Test T7.
3. **`roles=keep` (F2)**, resolved by the bridge at the moment it queues the command. `GlideEngine`, `MrtConsolePanel` and Python stop sampling roles themselves.
4. **`GlideEngine` (F4 item 4).** User gestures are takeovers; tick-driven dispatches carry `if_epoch`. On a superseded reply, set holding and expose the new owner in the snapshot. On `applied:false` without supersession, keep `activePresetId` and retry at most once per `minDwellSec`. This also fixes the missing-stone-file stall (silent failure 1). Test T10.
5. **Python (F3).** Stone 1 is a takeover with `owner=roulette`; later stones and the final push carry `if_epoch`; on 412 the worker exits and records `superseded`. Add `POST /api/cancel_morph` with the contract in F3, and morph state in `GET /api/a2a/status`.
6. **`MrtConsolePanel.beginExternalPromptTakeover()` (F4 item 6)**: stops `GlideEngine` and cancels any dip. A console preset click is a takeover with owner `console-preset`.
7. **Labels.** Stop the ladder panel showing a roulette morph slot as the active ladder rung (first half of silent failure 3).

## WP5 — Console restore and snapshot hardening (`MrtConsolePanel`)

These come from both reviews and are grouped here because they edit one class.

| # | What to do | Source |
| --- | --- | --- |
| 5.1 | `captureSnapshot()` takes model, preset, knobs and roles from the pending restore when one exists, not from `lastConnectedState`. | Review 3, R3 |
| 5.2 | A pending restore expires after 60 s offline with a visible status message, and is cleared by any user preset, prompt, knob or role action and by a ladder rung push. | Review 3, R4 |
| 5.3 | The restore batch keeps the first failing reply, so a missing preset is reported. | Review 3, section 3 |
| 5.4 | A snapshot taken while Groove Lock is engaged stores the pre-lock values. | Review 2, silent failure 4 |
| 5.5 | Add a `GlideEngine` method that marks a preset as active without dispatching it. Handoff 3 needs it. | Review 3, Q2.2 invariant 2 |
| 5.6 | The restore batch is a takeover with owner `restore`. | Review 2, F1 |

If 5.2 is hard to test inside a Swing panel, extract the restore state machine into a headless `mrt-core` class with an injected clock, as review 3 suggests under Q1.1.

## WP6 — Rebuild and check downstream

Run `/Users/farles/git/practice-studio/scripts/install-upstreams.sh`, then `mvn -q test` in `practice-studio`. Fix compile breaks caused by changed signatures only. Behaviour changes in `practice-studio` belong to handoff 3.

## Deferred — do not start

- **Morph planner rewrite and the `morph_sec` / `morph_steps` plumbing** (Q2.1). The review says to run listening experiment E4 first, since it may show a hard switch or a depth dip is as good.
- **`PresetSwap` state machine and per-knob ramps.** Only if E4 keeps the dip.
- **Shared LFO kernel** (Q4.1). Do it at the start of the MIDI and pedal work.
- **`server.py` split steps 4 and 5**, and the single-writer prompt director.
- **Changes to Groove Lock or Type-II Space values.** They wait for experiments E1 and E2.
- **Saving `roulette_live` as a named preset when a profile is saved** (second half of silent failure 3).

## Add to `USER_TODO.md`

- **Listening experiments E1 to E4** (Groove Lock settings, Type-II levers, role flips, transition shapes). They need three small additions to the offline renderer, listed under "Harness for the Q1 and Q2 experiments" in the review, and about 15 to 45 minutes of GPU each.
- Before judging any morph by ear, confirm the three auto-increment knobs read 0 (silent failure 12).
- Check the input meter on the Peak / Shred profile; +4 dB clips any guitar peak above -4 dBFS before the model hears it (M9).
- Confirm or change the review session's defaults: dip off, the two bin-centre values, and manual prompt picks outranking automatic section pushes for 20 s (applied in handoff 3).

## Report back

Per work package: what changed, which tests were added, any INFERRED item that did not reproduce, and anything in the review that turned out to be wrong.
