# Handoff 1 of 3 — Real Loops engine, monitor bus, stretcher, Beat-1

**For:** the implementing session. **Written:** 2026-12-30 by the review session.
**Source for every item:** `FABLE_REVIEW_1_RESPONSE.md` in this repo root. Section names below ("Q3.2", "section 3") refer to that file. It has the mechanism, the fix code and the test for each item, so this handoff only says what to do, in what order, and what to leave alone.
**Repos touched:** `practice-studio` (mostly `studio-harmonic/.../realloops/`) and `mrt3-goose` (`scripts/build_real_loops_batch.py`).
**Run order:** first of three. Handoff 3 edits some of the same files and assumes this one has landed.

## Ground rules

- Follow `AGENTS.md`.
- The review's line numbers are for `practice-studio` at `e6c4fd8` and `mrt3-goose` at `c716086`. If the code has moved, find the site by function name.
- Reproduce before fixing. Items tagged VERIFIED in the review: write the failing test first. Items tagged INFERRED: try to reproduce; if you cannot, leave the code alone and say so in your report.
- One commit per work package, with tests green first (`mvn -q test` in `practice-studio`, `uv run pytest` in `mrt3-goose`).
- Nothing here needs the GPU, the model or a demix run.
- Do not start anything listed under "Deferred".
- The reviewer's reproduction harnesses may still be at `/private/tmp/claude-501/s/349640029890/scratchpad/` (folders `r1_java`, `q1` to `q4`). Use them if they exist; nothing depends on them.

## WP1 — Engine correctness (`WavSectionLooperEngine`)

Review section Q3.2. These are the bugs the player will notice.

| ID | What to do | Test |
| --- | --- | --- |
| B1, B4 | In `play()`, before `sink.start()`: flush, set `writtenLineFrames = sink.audibleFramePosition()`, clear the epochs. Remove the zeroing in `loadPreDecodedTrack`. | Load track A, play 51,200 frames, load track B, play 5,120 frames; the playhead is at beat 0.213 (fixture with 24,000 frames per beat). |
| B2, B3 | Install the pending tempo swap before clearing it, at both sites (the queued-switch branch and `switchSectionNow`). Snippet in the review. | Stage a swap for A, queue B, pump through the wrap, queue A, pump through the wrap: A plays at the new tempo. Same with `switchSectionNow(A)`. |
| B5 | Check the return value of `sink.writePcm16`. On a short write while playing, sleep 5 ms; after about 200 ms with no progress, stop transport with an "audio output lost" status. | Fake sink that returns 0: the pump does not spin and transport stops. |
| B6 | Publish the transport event outside `stateLock` in the device-open failure path of `play()`. | Existing tests stay green. |
| B7 | The pump never calls `bus.publish`. It enqueues to one ordered relay thread that publishes. Make the relay injectable so tests can run it inline. Review 3 calls this an "event outbox"; this package owns it. | A SYNC subscriber of a pump-published event never runs on the pump thread. |
| B8 | Read `sink.audibleFramePosition()` once per `pollPlayheadTick` and pass it to both the epoch lookup and the frame calculation. | Existing tests stay green. |
| B10 | Tie a tempo request to a request number (or hold one lock across setting the target and issuing the stretch) so two threads cannot leave the target unreachable. INFERRED: reproduce with two threads first. | Two interleaved `requestTargetBpm` calls: the engine reaches the last requested tempo. |
| Section 3, item 13 | Make `RealLoopsTempoConductor.closed` volatile. | None needed. |

Leave B9, B11, B12 and B13 for the extraction work under "Deferred".

## WP2 — Fail loudly on audio devices (`JavaSoundPcmSink`)

Review section 3, items 9 and 10.

- If the configured output device is not found, enter an error state and do not play. Remove the silent fallback to the system default: on this machine the default is a Multi-Output device, so a missing device would send the loop to the speakers at full level.
- On open, compare the device's sample rate with 48,000 Hz and warn if it differs.

## WP3 — Monitor bus guard rails (`MonitorBusPumper`)

Review section Q3.1, and section 3 item 14. Build the guard rails and the measurement now. The fractional resampler is deferred until the user has measured the real drift.

- **Counters and logging.** Count dropped frames, underruns and resynchronisations. Log ring fill and monitor-line free space once per second at DEBUG so a ten-minute log gives the drift direction and rate. Log each resynchronisation at WARN with the running counts.
- **Prefill.** Open the monitor line at 1,024 frames. On open and after every flush, write zeros until the line is full and do not consume from the ring until it holds 768 frames.
- **No silent jumps.** Replace the 64 ms hard drop with a resynchronisation to the 768-frame target under a 10 ms crossfade. Resynchronise the same way if the ring stays empty for more than 200 ms after warm-up.
- **Flushes.** On nudge and sync, replace the bare `flushRing()` with a 10 ms fade-out, flush, prefill.
- **Test.** Two fake sinks whose consumption rates differ by +100 ppm and by -100 ppm for ten simulated minutes. Every discontinuity is crossfaded and counted, there are no uncounted drops, and the fill returns to the target after each resynchronisation.

## WP4 — Stretch both stems in one call (`PaddedWrapStretcher` and backends)

Review sections Q2.1 and Q2.2.

- Build one padded 4-channel buffer (guitar L/R, other L/R), stretch it in a single backend call, then split. This gives both stems the same time map and halves the process launches.
- At the wrap, align the fade-out operand by cross-correlation over plus or minus 480 frames, computed on the mono sum of all four channels. Use linear weights when the best correlation is 0.5 or higher, equal-power otherwise. Pseudocode in Q2.2.
- Show the backend name in the tempo status line when the `ffmpeg atempo` fallback is active.
- Keep the existing exact-length and guitar-equals-other assertions (`AGENTS.md` section 3, invariant 3).
- Add an integration test, skipped when the binaries are absent, that runs the real backends on a synthetic chord pad plus click loop and asserts output length, click position within 2 ms, and level change across the wrap within 1.5 dB.

## WP5 — Beat-1 lock and builder hygiene (`scripts/build_real_loops_batch.py`)

Review section Q1.1, and section 3 items 1 to 6.

1. **Stage A fix.** Smooth the comb signal with a 3 ms Hann window and search phase on a 0.25 ms grid (snippet in the review). Change Stage A only; the reviewer did not test smoothing the Stage B ratios.
2. **Diagnostics.** Add `BEAT1_FAR` (more than 150 ms from the scrape estimate) and `BEAT1_MARGIN` (best phase scores less than 1.15 times the best phase at least one sixteenth away).
3. **`--only <id,id,...>`** for `--stage finalize`, so one track can be rebuilt.
4. **`--media-root` becomes required.** Remove the machine-specific default path (`AGENTS.md` section 1).
5. **Default stem mix from both stems' levels**, not the keys level alone. Write both RMS values into `track.json` only after confirming the Java manifest codec ignores unknown fields; otherwise fix the rule and skip the new fields.
6. **Click-overlay reel.** A script that renders, per track, two bars of `drums + guitar + other` with a click on every beat and a louder click on Beat 1, once at the old Beat-1 and once at the new. Tracks: `W0qArI8BVA0`, `0ScKDTjylT8`, `-BiKRGyiENY` (moved by the fix), `Z3h89xZANAM`, `54oFo8UYcsw`, `7L16k6EGZUs` (unconfirmed), and `GzGuA7v11bw`, `KP7jgpVczTI`, `z6_AjDIAsoo`, `OsZxLCmA5wM` (still far from the scrape estimate). Write it under `data/eval/`.
7. **Test.** A synthetic 48 kHz stereo fixture whose true beat phase falls between 1 ms grid points: Stage A recovers it within 0.5 ms, and a louder off-beat transient does not win.

**Stop point.** Do not overwrite anything in `data/real_loops/`. Rebuild the three moved tracks into a staging directory and wait for the user's listen on the reel. The corrections come from onset measurements, not from listening.

## Deferred — do not start

- **Fractional resampler** in `MonitorBusPumper` (design in Q3.1). Build it only if the user's drift log shows more than one resynchronisation per 30 minutes of play, or an offset above about 20 ppm.
- **Engine extractions:** `PlayheadClock`, `SectionBufferBank`, `LoopChunkRenderer`, and bugs B9, B11, B12, B13 that go with them.
- **Loop-period measurement** for drifting tracks, the chord-set decoder, and compound meters.
- **Style-prompt level convention, the `accompPrompt` manifest field, and a per-track trim on the model send.** These wait for the section-prompt experiment.
- **Aggregate device mode.**

## Add to `USER_TODO.md`

- Listen to the click-overlay reel (10 tracks) and say which Beat-1 is right for each; then the confirmed tracks get rebuilt.
- Play Real Loops for ten minutes with the room monitor on, then share the monitor log so the drift direction and rate can be read.
- After WP1, load three tracks in one session and confirm the chord display stays in time on the second and third.

## Report back

Per work package: what changed, which tests were added, any INFERRED item that did not reproduce, and anything in the review that turned out to be wrong.
