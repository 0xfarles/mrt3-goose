# Fable Review 1 — Response: Real Loops Pipeline, Beat-1 DSP, Live Time-Stretch, Section Audio Prompts

**Date:** 2026-12-30
**Answers:** `FABLE_REVIEW_1_REAL_LOOPS_AND_HARMONIC_DSP.md` (section 5, questions Q1.1 to Q4.3)
**Code reviewed:** `mrt3-goose` at `c716086`, `practice-studio` at `e6c4fd8`, upstream `third_party/magenta-realtime` at `2adbefa`. All line numbers refer to those commits.
**Scope note:** this is a review only. Nothing in either repo was changed. A separate session implements.

## How to read this document

Every finding carries one of three tags.

- **VERIFIED** — I read the code (path and line given) or ran a measurement and report the number. For a race, the exact thread interleaving is given.
- **INFERRED** — reasoned from the code or from measurements, but not demonstrated end to end.
- **HYPOTHESIS** — depends on how the model, the audio or the hardware behaves. I give the cheapest experiment that settles it and which result changes the recommendation.

Nothing in this document is a listening result. I did not listen to any audio, did not load the MRT3 model, and did not use the GPU. Where I say something "is early by one 16th" that is a measurement of onset positions, not a judgement by ear.

What I ran (CPU only):

- A deterministic Java harness against the compiled `practice-studio` classes with `FakePcmAudioSink` and `FakeLoopTimeStretcher` (three engine bugs reproduced).
- The shipped `snap_beat1_joint` logic re-run on the pre-slice stems of all 81 batch tracks (`data/eval/elevated_poc/batch25` and `batch50`), with variants.
- The real `rubberband-r3` (CLI 4.0.0) and `ffmpeg atempo` (ffmpeg 9.1) binaries through a Python port of `PaddedWrapStretcher.stretchSingleStem`, on corpus loops.
- The MusicCoCa style encoder (TFLite, CPU) on the ten `*_accomp_prompt_10s.wav` files, compared with the style tokens stored in the training shards.

The scripts live in `/private/tmp/claude-501/s/349640029890/scratchpad/` (`q1/`, `q2/`, `q3/`, `q4/`, `r1_java/`). That directory can be cleared by a reboot, so every fix below is written out in full here and does not depend on those files.

---

## 1. Top findings, ranked by severity times return on effort

1. **Playhead and chord display are wrong for every track after the first one loaded in a session. VERIFIED, reproduced.** `WavSectionLooperEngine.loadPreDecodedTrack` sets `writtenLineFrames = 0L` (line 607) while the audio line stays open and its frame counter keeps running, so the display is offset by however many frames were played before the load. Fix: rebase `writtenLineFrames` to `sink.audibleFramePosition()` after a flush, in `play()` just before `sink.start()` (details in Q3.2, bug B1).

2. **A finished tempo change is silently thrown away when a section switch happens first. VERIFIED, reproduced.** The queued-switch branch (lines 1228 to 1230) and `switchSectionNow` (line 988) set `pendingActiveSwap = null` without installing the stretched audio, so the section you left snaps back to the old tempo when you return, with the UI still showing the new target. Fix: install the pending audio into `activeSections[...]` before clearing it (Q3.2, bug B2).

3. **Beat-1 Stage A is under-sampled, and three shipped tracks sit on the wrong 16th note because of it. VERIFIED (measurement); which phase is musically right is INFERRED.** The Stage A objective has a peak about 0.5 ms wide but is searched on a 1 ms grid at one sample per beat. Smoothing the onset envelope with a 3 ms Hann window before the comb (three lines) moves exactly three of 81 tracks by more than 40 ms (`W0qArI8BVA0`, `0ScKDTjylT8`, `-BiKRGyiENY`), raises their chroma score, and leaves 75 of 81 within 5 ms. Do not invert the stage order: the proposed chroma-first variant would move 16 of 81 tracks (Q1.1).

4. **The monitor bus has two failure directions, and only one was known. INFERRED from the code constants; the real clock offset is a HYPOTHESIS.** If the monitor device runs slower than the primary, the ring drops 64 ms with no crossfade. If it runs faster, there is no cushion at all and the monitor line underruns (a dropout of up to one device buffer) more often than the drop would occur. The skew between what the room hears and what Hello A2A hears can sit anywhere from about -43 ms to +96 ms. Fix: prefill plus a PI-controlled fractional resampler in `MonitorBusPumper` (Q3.1).

5. **Guitar and keys stems are stretched by two separate backend runs, and `ffmpeg atempo` does not keep an exact time map. VERIFIED (code and measurement).** `PaddedWrapStretcher.stretchSection` (lines 98 to 103) stretches each stem alone. With `atempo` the output length is off by up to 16 ms and the loop is rotated by about 4 to 14 ms against the engine's bar grid. Fix: stretch one 4-channel buffer (guitar L/R plus other L/R) in a single call, and align the tail-wrap crossfade by cross-correlation (Q2.1, Q2.2).

6. **The audio pump thread ignores write failures and runs subscriber code. VERIFIED (code).** `sink.writePcm16`'s return value is ignored (line 1370), so a dead or closed line makes the pump spin at CPU speed, racing through the loop and firing events. SYNC bus subscribers (`RealLoopsTempoConductor`, `StudioProfileManager`) run on the pump thread; they are cheap on that path today, so this part is a latent risk. One `publishIfActive` call sits inside `synchronized (stateLock)` (line 750). Fix: check the return value and back off; hand events to a relay thread (Q3.2).

7. **MusicCoCa style tokens depend strongly on the level of the prompt audio, and the ten section prompts span 11 dB. VERIFIED (measurement); the effect on the model is a HYPOTHESIS.** Turning a prompt down 6 dB changes its first four tokens in 6 of 10 files. The prompts range from -13.8 to -25.1 dBFS RMS; the training accompaniment sat at -15.4 to -18.7 dBFS (Cotter, 5th to 95th percentile). Fix: adopt one level convention for prompts that matches training (Q4.1, Q4.3).

8. **Section B can enter at the old tempo, and two concurrent tempo requests can cancel each other. INFERRED from the code.** A section is installed at the new tempo only when its own stretch lands, so a queued switch that fires first produces new tempo, old tempo, new tempo. Two threads calling `requestTargetBpm` can leave the engine's target and the stretch manager's request mismatched so that no result is ever accepted. Fix: commit a tempo change for all needed sections at once, keyed by a request number (Q3.2, component 2).

9. **Compound meters should be stored as dotted-quarter beats, not as `beatsPerBar: 6` or `12`. INFERRED from the code; model behaviour is a HYPOTHESIS.** The Java manifest codec and engine already accept any `beatsPerBar` from 1 to 12; the Python builder hard-codes 4. Encoding 12/8 as four dotted-quarter beats keeps every existing beat, backbeat and BPM rule valid (Q1.2).

10. **No test covers any of the above. VERIFIED.** There is no test that loads a second track, none for a tempo change combined with a section switch, no drift test for the monitor bus, no test of the stretcher seam with a real backend, and the Beat-1 audit reel cannot reveal a phase error because a loop that starts on the wrong 16th is still seamless (section 3).

---

## 2. Answers to the dossier's questions

### Q1.1 — Should the Beat-1 lock be inverted (chroma first, then a narrow drum refinement)? How to handle tempo drift?

**Short answer.** No. Keep drums first. The `W0qArI8BVA0` failure is not caused by a loud off-beat snare; it is caused by a sampling defect in Stage A. Fix the sampling. A chroma-first lock with a ±120 ms refinement would damage more tracks than it repairs.

#### What the code does

`scripts/build_real_loops_batch.py`, `snap_beat1_joint` (lines 501 to 627):

- The onset envelope `oenv` is the positive sample-to-sample difference of a 192-sample RMS (lines 522 to 524). That signal is made of spikes a few samples wide.
- Stage A (lines 541 to 554) evaluates `ok_n + osn_n + 0.10 * ob_n` at one sample index per beat, for phases on an `np.linspace` grid with a step of about 1 ms.
- Stage B (lines 556 to 612) then picks among `k` in -2..+2 whole beats using the 50 Hz chroma template score plus small drum terms.

#### Finding 1: the Stage A objective is narrower than its search grid. VERIFIED (measurement on 10 tracks).

I scanned the same objective at every sample around the grid optimum.

| Quantity | Result over 10 tracks |
| --- | --- |
| Full width at half maximum of the objective around the grid optimum | median 0.55 ms (range 0.33 to 4.02 ms) |
| True maximum (1-sample scan) divided by the maximum the 1 ms grid finds | median 1.49 (range 1.06 to 2.26) |
| Tracks where the true best phase is more than 20 ms from the grid's best phase | 4 of 10: `W0qArI8BVA0` (-214.5 ms), `-BiKRGyiENY` (+361.2 ms), `0ScKDTjylT8` (+195.6 ms), `54oFo8UYcsw` (+53.8 ms) |

The grid misses most of each spike, so which phase wins depends on where the grid points happen to fall. On slow tracks with syncopated drums the wrong 16th can win.

#### Finding 2: a three-line fix moves exactly the three suspicious tracks. VERIFIED (all 81 batch tracks).

I re-ran the shipped algorithm on all 81 tracks in `batch25` and `batch50` with one change: the Stage A comb signal is smoothed with a 3 ms Hann window and the phase is searched on a 0.25 ms grid. Stage B and all weights were left exactly as shipped. My re-run of the unmodified algorithm reproduces the shipped shifts (`W0qArI8BVA0` -594.6 ms, `0ScKDTjylT8` -203.6 ms).

| Outcome against the shipped Beat-1 | Tracks |
| --- | --- |
| Within 5 ms | 75 |
| Moved 5 to 40 ms | 3 (`c2Zc_SM8mmI` +21.6 ms, `54oFo8UYcsw` +18.0 ms, `AKGnkhuimRQ` -8.0 ms) |
| Moved more than 40 ms | 3 (table below) |

| Track | BPM | Shipped shift from the scrape estimate | Shift after the fix | Change | Chroma score `cc50` before, after |
| --- | --- | --- | --- | --- | --- |
| `W0qArI8BVA0` | 70 | -594.6 ms | +47.7 ms | +642.3 ms (three 16ths, i.e. a dotted eighth) | 0.697, 0.707 |
| `-BiKRGyiENY` | 83 | -371.4 ms | -10.2 ms | +361.2 ms (two 16ths) | 0.689, 0.697 |
| `0ScKDTjylT8` | 76 | -203.6 ms | -8.2 ms | +195.4 ms (one 16th) | 0.773, 0.784 |

An exhaustive 1-sample scan (no smoothing) gives the same three large moves and agrees with the smoothed variant within 5 ms on 73 of 81 tracks. The smoothed variant is the more conservative of the two.

#### Finding 3: independent indicators agree with the new phase on those three tracks. INFERRED (no ground truth exists).

These checks do not use the Stage A objective.

- `W0qArI8BVA0`: a kick-on-1, snare-on-2-and-4 template scores 24 at shipped + 3/16, against 13 at the shipped phase and 19 at shipped + 6/16.
- `0ScKDTjylT8`: relative to the shipped downbeat, 122 hi-hat onset peaks fall on odd 16th slots and 60 on even slots. An eighth-note hat pattern should sit on even slots, so the shipped downbeat is one 16th off.
- `-BiKRGyiENY`: an estimator that scores every 16th-lattice candidate jointly (chroma plus drum pattern plus distance from the scrape estimate) picks shipped + 2/16.
- All three land within 50 ms of the scrape-derived estimate after the fix, instead of 200 to 600 ms away, and `cc50` goes up for all three.

The dossier lists `0ScKDTjylT8` as an example that was fixed by re-weighting Stage A. By these measurements it is still one 16th early. Three other tracks are flagged by the lattice estimator but not moved by the fix, so they are unconfirmed: `Z3h89xZANAM`, `54oFo8UYcsw`, `7L16k6EGZUs`. They need the ear check below.

#### Finding 4: chroma-first with a ±120 ms window would regress the corpus. VERIFIED (measurement), with the regressions INFERRED.

Across the 81 tracks, the shipped (drum-locked) Beat-1 minus the continuous 50 Hz chroma peak has a median of +39.1 ms and an interquartile range of -2.8 to +81.4 ms. The chroma peak is more than 120 ms from the drum grid on 16 tracks and more than 60 ms on 35.

Simulating the proposed order (chroma peak, then drum refinement within ±120 ms):

- 60 tracks agree with the shipped result within 5 ms, 5 move by 5 to 40 ms, and 16 move by more than 40 ms.
- Of those 16, about 10 to 12 have a drum pattern that clearly supports the shipped phase (for example `bHA2Jpm_dZw`, `UlzoKrPKqnk`, `KP7jgpVczTI`, `Mbkqf_-Ah50`, `BA_Whr8yAXc`, where 56 to 73 percent of kick and snare peak mass lies on the shipped 16th class).
- On `W0qArI8BVA0` itself the inverted order lands at shipped + 214 ms, which is still two 16ths from the phase the corrected Stage A finds.

Why the chroma peak is not precise enough: `chroma_cqt` with `fmin = C2` uses filters about 0.8 s long at the bottom octave (36 bins per octave, 65.4 Hz), centred in time, so low-register energy is smeared by several hundred milliseconds. Pushed chord changes and OCR timing noise (the parser accepts `max_snap_err` up to 0.52 beats, line 290) move the template itself. Chroma is the right tool for choosing which beat is Beat 1. It is the wrong tool for choosing a position within the beat.

#### Recommended change

In `snap_beat1_joint`, after `ok_n`, `osn_n`, `ob_n` are computed:

```python
sig = ok_n + osn_n + 0.10 * ob_n
w = np.hanning(145)            # 3 ms at 48 kHz
sig = np.convolve(sig, w / w.sum(), mode="same")
phs = np.arange(approx_t0 - 0.5 * beat_s, approx_t0 + 0.5 * beat_s, 0.00025)   # 0.25 ms grid
```

Then evaluate the comb on `sig` exactly as now. Apply the same smoothing to the envelopes Stage B samples for `backbeat_ratio` and `kick_ratio` (they are read at single samples too, so those ratios are mostly noise today). I tested smoothing in Stage A only.

Add two diagnostics so this class of error is visible in future builds:

- `BEAT1_FAR` when `abs(t0 - approx_t0)` exceeds 150 ms. After the fix six tracks remain above that: `GzGuA7v11bw` (+213 ms), `KP7jgpVczTI` (+387 ms), `z6_AjDIAsoo` (-246 ms), `OsZxLCmA5wM` (+223 ms), `7L16k6EGZUs` (+221 ms), `Z3h89xZANAM` (-247 ms). The scrape estimate has only 0.1 s resolution, so this is a review flag, not proof of an error.
- `BEAT1_MARGIN`: the Stage A score of the best phase divided by the best score at any phase at least one 16th away. On `W0qArI8BVA0` that ratio is 1.02 with the shipped envelope. Flag anything under about 1.15.

Rebuild scope: only the three tracks in the table need re-slicing, and all three are in `batch50`. No demixing is needed because `--stage finalize` re-slices from the stems already on disk. Finalize currently rewrites every track in the plan, so add an `--only <videoId,...>` option first; then the command is `uv run python scripts/build_real_loops_batch.py --stage finalize --work-dir data/eval/elevated_poc/batch50 --only W0qArI8BVA0,0ScKDTjylT8,-BiKRGyiENY`.

Ear check before shipping the three: the current seam reel cannot show a Beat-1 phase error, because a loop that starts a 16th early is still seamless. Build a click-overlay reel instead: for each track, two bars of `drums + guitar + other` from the work directory with a short click on every beat and a louder one on Beat 1, once for the old `t0` and once for the new. Include the three unconfirmed tracks and the six `BEAT1_FAR` tracks.

#### Tempo drift

VERIFIED (measurement). I estimated tempo from the drum onset envelope two ways: autocorrelation at a 4-bar lag, and the 16th-comb phase in the first third against the last third of each demixed slice.

- The 81 Elevated tracks are on an exact grid: 80 of 81 show no tempo error by autocorrelation; the phase drift from the first to the last third has a median of 0.5 ms and exceeds 5 ms on 8 tracks (5.5 to 13.5 ms, plus `54oFo8UYcsw` at 32 ms, whose measurement is unreliable: its drum-envelope autocorrelation at the nominal lag is near zero, so there is little periodic drum energy to measure).
- The hit-list tracks drift less than the dossier assumes. *Elizabeth Reed* main groove: 24 ms across a 28 s slice (0.13 percent). The vamp: 12.5 ms across 30 s (0.06 percent). *Meditation* (`cw_ab`): 26 ms across 56 s (0.07 percent). *Slow Dancing*: 3 ms. *Wicked Game*: none.

So the real figure is 0.06 to 0.13 percent, not 0.2 to 0.5 percent. Over one 8-bar loop at 115 BPM (16.7 s) that is about 10 to 22 ms. The builder forces every loop to `round(bars * 4 * 60 / bpm * 48000)` samples, so a drifting track is cut that many milliseconds short or long of its true length, and each wrap hides a jump of that size under the 20 ms crossfade.

Recommendation, in order of preference:

1. Measure the true loop period instead of trusting the nominal BPM. Search loop lengths within ±0.5 percent of nominal for the one that maximises the correlation of the drum onset envelope between the loop and the audio that follows it. If the best length differs from nominal, cut at the measured length and write the implied (non-integer) BPM into `track.json`. The engine uses a `double` BPM and the invariant `abs(frames - round(bars * 4 * 60 / bpm * 48000)) <= 1` holds by construction. No resampling or stretching is involved.
2. For a drifting track, fit phase and tempo together in Stage A (tempo within ±0.3 percent in 0.01 percent steps) with a wider smoothing window (about 10 ms). A fixed-tempo comb loses coherence once the last beats are more than a few milliseconds off the grid.
3. Do not warp beats to a grid. `AGENTS.md` invariant 4 forbids per-stem timing edits, and warping all stems together still bakes stretch artefacts into audio the model hears. If uneven beats ever matter for the chord display, store a per-beat frame table in the manifest and look beats up in it.

### Q1.2 — A beat-synchronous HMM for charts without timestamps, and the 6/8 and 12/8 question

`scripts/fetch_jam_track.py` (408 lines) stops at media, a 48 kHz WAV, deduplicated slide frames and a contact sheet. Nothing after that is automated; the five hit-list loops were built by hand. Below is one design that covers both cases the dossier names. It is a design, not something I ran.

#### Inputs

- Demixed stems (`drums`, `bass`, `guitar`, `other`), and a tempo. Get the tempo and the 16th grid from the drums with the corrected Stage A.
- A chord vocabulary `V` for the song: either an ordered chart (a sequence of chords, possibly with bar lines) or an unordered set.

#### Time base

Work on a half-beat (eighth-note) grid so that pushed changes can be represented. Let `B` be beats per bar and `P = 2 * B` positions per bar.

#### State

`(chord c in V ∪ {N}, position p in 0..P-1)`. `N` is a no-chord state for drum fills and breaks. The position advances deterministically, `p -> (p + 1) mod P`, so the bar line is part of the state rather than an external constraint. The initial distribution is uniform over `p`, which makes the decoder find the bar phase jointly with the chords.

For 6 chords in 4/4 this is 7 x 8 = 56 states. A 64-bar slice has 512 steps. Decoding is instant.

#### Emissions, per half-beat `t`

- Bass root likelihood `b_t` (12 values). Constant-Q transform of `bass.wav` from E1 (41 Hz) up three octaves. For each pitch class, sum the fundamental and harmonics 2 to 4 with weights 1, 0.5, 0.33, 0.25, using only the first 60 percent of the half-beat after its onset so slides into the next note are ignored. Normalise to sum to 1.
- Harmony chroma `h_t` (12 values, unit length) from `guitar + other`, with the tuning offset estimated once per track and passed to the chroma function.
- Chord template `T_c`: root 1.0, third 0.9, fifth 0.6, seventh 0.6, extensions 0.3, unit length. A slash chord uses its bass note for the bass term.
- `log p(obs_t | c, p) = w_b(p) * log(b_t[bass(c)] + 0.02) + dot(h_t, T_c) / 0.1 + d(p)`.
  - `w_b(p)` is 1.0 on beats 1 and 3 and 0.3 elsewhere, because the bass plays roots on strong beats and passing notes elsewhere.
  - `d(p)` is a drum term that depends only on the position: the log of the smoothed snare-band onset energy on beats 2 and 4 and the kick-band energy on beat 1, each relative to its track mean. This is how the drums vote on the bar phase.
  - The `N` state has a constant emission, set so it wins only when no chord explains the frame (start at the 20th percentile of the best chord's log-likelihood over the track).

The bass term is what separates chords that share three of four notes (Am7 against C6, Am9 against Am7). That matches the dossier's observation that the isolated bass was more reliable than full-mix chroma.

#### Transitions

Let `rho(p')` be the probability that the chord changes on arrival at position `p'`:

| Arriving at | `rho` |
| --- | --- |
| Beat 1 | 0.50 |
| Beat 3 | 0.15 |
| Beats 2 and 4 | 0.04 |
| The eighth before beat 1 or beat 3 (a push) | 0.08 |
| Any other off-beat eighth | 0.01 |

On a change, the next chord is uniform over the other vocabulary chords when the set is unordered. When an ordered chart exists, put 0.9 on the chart's next chord and spread 0.1 over the rest. A change that happens on a push position suppresses a second change on the following strong beat (carry one extra bit in the state, or simply forbid two changes within two positions).

#### Using repetition

Backing tracks repeat. For each candidate cycle length `L` in {2, 4, 8, 12, 16} bars, average the emission log-likelihoods over all repetitions of each cycle position and decode one cycle with a wrap-around constraint. Choose `L` by the total log-likelihood minus a penalty of `0.5 * (number of chord changes in the cycle) * log(number of observed half-beats)`. Averaging removes demix artefacts and one-off fills, which is the largest single reduction in failure rate available here. A fill bar such as the one in *Meditation* shows up as a repetition whose likelihood under the folded model is far below the others; exclude it and report it.

#### When the chart is ordered and has bar lines

Then the problem is much smaller and needs no Viterbi pass for the global structure. Enumerate (cycle offset in bars) x (which beat is Beat 1) and score each by the summed emission log-likelihood of the chart laid on the grid. Run the HMM only locally to decide, for each change, whether it is on the beat or pushed by an eighth.

#### Output and confidence

- Chord events with `bar`, `beat`, `beats` on the beat grid, matching the current `track.json` schema. A pushed change is written at the beat it anticipates.
- Per-bar posterior from a forward-backward pass. Flag bars under 0.6.
- The log-likelihood gap between the best and second-best (cycle length, bar phase) pair. A small gap means the bar phase is ambiguous and needs the click-overlay check.

#### Known failure cases to test against

A chart that omits a passing chord (the `N` state should absorb it), a bass that sits on the fifth, sus and add chords over a pedal bass, tracks tuned away from A440, and half-time feels where the drum term must not flip the bar phase.

#### 6/8 and 12/8

What the code does today. VERIFIED.

- `parse_scrape_plan` rejects scrapes when `six_frac > 0.40 and four_frac < 0.40` (line 235) and hard-codes `beatsPerBar: 4` in the manifest (line 928). `snap_beat1_joint` assumes four beats per bar throughout.
- On the Java side, `RealLoopManifestCodec` already accepts `beatsPerBar` from 1 to 12, and `WavSectionLooperEngine` uses `loadedTrack.beatsPerBar()` wherever it needs it (for example `nudgePlayheadBeats`, line 861, and `PaddedWrapStretcher.computeTargetFrames`). So the playback engine needs no change for other meters.

Recommendation. INFERRED. Do not use `beatsPerBar: 6` or `12`. Store compound meters on the felt pulse:

| Meter | `beatsPerBar` | `bpm` field | New optional field |
| --- | --- | --- | --- |
| 12/8 | 4 | dotted-quarter BPM | `beatSubdivision: 3` |
| 6/8 | 2 | dotted-quarter BPM | `beatSubdivision: 3` |
| 3/4 | 3 | quarter BPM | none |

Reasons:

- A slow 12/8 blues has kick on 1 and 3 and snare on 2 and 4 of the dotted-quarter pulse. With that pulse as the beat, the existing backbeat logic in Stage B applies unchanged.
- Counting eighths would put a 60 BPM blues at 180 BPM, outside the builder's 58 to 165 BPM gate, would make the beat display tick twelve times a bar, and would defeat the octave-aware BPM match against Prompt Roulette.
- The only Beat-1 change is the subdivision lattice: three (or six) positions per beat instead of four. Chord durations in a 6-beats-per-bar scrape are divided by three.

Will the fine-tuned models fight triplet meters? HYPOTHESIS. What the code establishes is narrower: a `depth_decoder` adapter does not touch the encoder or the temporal decoder (see Q4.1), and those are the parts that read the input audio and carry timing. So whatever ability the stock model has to follow a 12/8 input is structurally still there. Whether the adapter then renders straight-sixteenth drum figures on top is unknown.

Cheapest test: feed the `guitar + other` stems of one 12/8 backing track through the existing offline probe harness (the one that produced `data/eval/elevated_poc/yFio_dOM1d4/elevated_poc_report.json`) with the drums role, for the stock model and each adapter. Fold the output's drum onsets onto one dotted-quarter beat and measure the share of onset energy within 20 ms of the three triplet positions against the share at the two straight-sixteenth positions that are not triplet positions (1/4 and 3/4 of the beat). If the adapters' triplet share is within about 10 percentage points of the stock model's, add the meters. If the adapters put clearly more energy on straight sixteenths, keep compound-meter tracks for the stock model only.

I did not verify the dossier's count of about 15 skipped tracks.

### Q2.1 — `atempo` against Rubber Band R3 into the SpectroStream encoder, and the clamp

**Which backend is actually running. VERIFIED.** On this machine `/opt/homebrew/bin/rubberband-r3` and `/opt/homebrew/bin/rubberband` are both installed (CLI 4.0.0). `LoopTimeStretcher.autoDetect()` prefers R3, so `atempo` is not in use here. The dossier's "currently use `ffmpeg atempo` as fallback until the user installs `rubberband`" is out of date for this machine.

**Timing accuracy of the two backends. VERIFIED (measurement).** I ran both through a port of `stretchSingleStem` on corpus sections at -15, -7, +7 and +15 percent. Output length was measured on the *Elizabeth Reed* main groove (organ bed only), *Wicked Game* A and *Slow Dancing* verse: 20 stem renders per backend. Onset timing was measured on *Wicked Game* A, *Slow Dancing* verse and *Meditation* groove.

| Measure | Rubber Band R3 | `ffmpeg atempo` |
| --- | --- | --- |
| Output length minus `paddedFrames * timeRatio` | 0 frames in all 20 stem renders | -771 to +714 frames (-16 to +15 ms) over 20 stem renders |
| Onset timing of the extracted loop against an ideal uniform time map, median per render | -6.5 to +4.8 ms over 8 guitar-stem renders, with no consistent relation to the stretch direction | -13.5 to +13.5 ms over the 20 stem renders that had usable windows; early when slowing down and late when speeding up in 19 of the 20 |
| Spread of that timing inside one render (median absolute deviation) | up to 3.6 ms on the guitar stems | mostly 0.5 to 3.6 ms |

The onset-timing rows rest on few usable windows per render (1 to 15), because guitar and keys beds have few sharp onsets. On the keys stems R3 gave only 2 or 3 windows per render and scattered medians up to 17 ms, which I do not trust. The length row and the sign pattern for `atempo` are solid; the R3 timing figures are indicative.

What this means for the engine: `PaddedWrapStretcher` assumes a perfectly uniform time map (`idealStart = round(padFrames * timeRatio)`, line 148, and a fixed `targetFrames`). R3 returns exactly the expected length. `atempo` does not, and the loop it returns is rotated by roughly 4 to 14 ms against the engine's bar grid in a direction that follows the stretch direction, with a content jump of a few milliseconds hidden at the wrap.

What this means for rhythmic lock: the offset under `atempo` is nearly constant within a render, and the spread inside a render is a few milliseconds, against a 40 ms model frame. The measurements give no timing-based reason to expect `atempo` to hurt lock. This is INFERRED; I did not run the model.

**Stems are stretched separately. VERIFIED (code).** `stretchSection` calls `stretchSingleStem` once for guitar and once for other (lines 98 to 103), so each stem gets its own time map. For `atempo` this matters: its alignment search covers ±1024 samples (±21 ms) per window (`af_atempo.c`: `window = sample_rate / 24` rounded up to a power of two, `delta_max = window / 2`) and is content dependent, so two stems stretched apart can shift against each other. The same source shows that one alignment offset is computed from a mono downmix of all channels and applied to every channel, so stretching guitar and other together as one 4-channel buffer gives them an identical time map.

I tried two ways to put a number on the guitar-against-keys shift and trust neither. Comparing onset envelopes gave few usable windows (differences of 0.75 to 11.75 ms over 1 to 4 windows per run). Cross-correlating the waveforms of separately and jointly stretched stems gave medians of 3 to 8 ms for both backends, but its largest values sit at the edge of the ±15 ms search range, which is what phase ambiguity on sustained tonal material produces, so it is not a clean timing measurement. Treat the size as unmeasured. The fix is cheap regardless: build one padded 4-channel buffer, stretch once, split. That also halves the number of process launches. Both `rubberband` and `ffmpeg` accept 4-channel input.

**Effect on tone and on SpectroStream tokens. HYPOTHESIS.** I have no measurement. The dossier's descriptions (splice flamming for `atempo`, phase dispersion for R3) are plausible mechanisms and nothing more until tested.

Cheapest test, using the existing offline probe harness and no live guitar: take three sections with different textures (a strummed guitar bed, a sustained organ bed, a ballad). For each, render the bed at -10 percent and +10 percent with R3, with `atempo`, and with plain resampling (which changes pitch by 1.6 to 1.8 semitones but adds no stretch artefacts, so it is the artefact-free control). Feed each as the input with the same style tokens and seed. Compare the output's onset-lock score and drone count across the three renderings. If R3 and the resampled control agree and `atempo` is lower, restrict `atempo`. If all three agree, the stretcher choice does not matter to the model at this range.

**The clamp. Recommendation.** Do not tune the clamp for `atempo`; treat `atempo` as a degraded mode.

- Leave `MIN_BPM_RATIO` and `MAX_BPM_RATIO` at 0.85 and 1.15 for R3. The automatic modes never go that far anyway: `RealLoopsTempoConductor` uses -5 and +6 percent for Follow Peak (`FOLLOW_PEAK_QUIET_OFFSET_PCT`, `FOLLOW_PEAK_PEAK_OFFSET_PCT`) and ±5 percent for Type-II Wander. Only the manual spinner and Match Prompt can reach ±15 percent.
- When `autoDetect()` falls back to `atempo`, show the backend name in the tempo status line so the degraded mode is visible, and apply the seam alignment from Q2.2. A tighter clamp for `atempo` is justified only if the test above shows a difference.

### Q2.2 — Is a 1.0 s pad enough for slow ballads, and does the 20 ms tail-wrap crossfade comb-filter sustained chords?

**The pad. VERIFIED (measurement).** The pad is not silence. `stretchSingleStem` builds `[last padFrames of the loop | loop | first padFrames of the loop]` (lines 133 to 138), which is a periodic extension, so the stretcher never sees a boundary at any tempo. The longest analysis window involved is far shorter than the pad (`atempo`: 2048 samples, 43 ms).

To test whether 1.0 s is enough for the stretcher's internal state, I rendered the same loop with pads of 0.25 s, 1.0 s and 3.0 s and compared magnitude spectrograms against the 3.0 s render, separately for the first 0.5 s, the middle, and the last 0.5 s of the loop. Twelve runs: *Slow Dancing* verse (68 BPM, both stems) and the *Elizabeth Reed* organ bed, at ±15 percent, both backends.

| Region | Difference of the 1.0 s pad render from the 3.0 s pad render |
| --- | --- |
| First 0.5 s | -12.7 to -20.7 dB |
| Middle | -11.3 to -19.0 dB |
| Last 0.5 s | -8.4 to -28.0 dB |

There is no consistent edge effect. In 10 of 12 runs both edges are within about 2 dB of the middle, or closer to the reference than the middle is. In two runs (the *Slow Dancing* guitar stem through R3) the last half second is 3 to 5 dB further from the reference than the middle with the 1.0 s pad, but the same two runs with the 0.25 s pad show no such excess, so the difference does not track pad length. The difference of roughly -11 to -19 dB everywhere is render-to-render variation caused by where the analysis frames fall, not a boundary effect. So 1.0 s is sufficient, and a longer pad would not improve anything.

The reverb-tail concern belongs to the offline slicer, not to the stretcher. A tail that rings past the loop end is kept only as far as the 20 ms wrap in `slice_seamless_loop` reaches. The loop start, however, already contains the ring-out of whatever preceded it in the source. For a cycle preceded by an identical cycle that is exactly right. For a section B that follows section A in the source, the first few hundred milliseconds of B's loop contain A's last chord ringing out, on every wrap. INFERRED from the slicing logic; a check is listed in section 3.

**The crossfade. VERIFIED (measurement).** Calling it comb filtering is half right. The two signals being crossfaded are not the same waveform, and what happens depends on the backend.

The operands are `stretched[startFrame + targetFrames + i]` (the stretched copy of the loop start that lives in the tail pad) and `out[i]` (the stretched loop start itself), mixed with `cos` and `sin` weights over 960 frames (lines 159 to 167). Both render the same source audio. For a partial with phase difference `phi` between the two renderings, the gain at the middle of an equal-power fade is `sqrt(1 + cos(phi))`: +3 dB when in phase, 0 dB at 90 degrees, a full null at 180 degrees.

| Measure over the test runs | Rubber Band R3 | `ffmpeg atempo` |
| --- | --- | --- |
| Correlation of the two operands at zero lag | -0.62 to +0.71 | -0.60 to +0.79 |
| Best correlation and the lag where it occurs | 0.54 to 0.96, no consistent lag | 0.68 to 1.00 at lags of 0.3 to 7.8 ms |
| Broadband level change in the middle 10 ms of the fade | -3.1 to +1.8 dB | -4.3 to +2.3 dB |

- With `atempo` the operands are the same waveform displaced by up to about 8 ms. Crossfading two copies offset by `tau` is a comb filter for the 20 ms of the fade, with its first notch at `1 / (2 * tau)` (64 Hz for 7.8 ms, 1.7 kHz for 0.3 ms). So yes, literally a comb, lasting 20 ms, once per loop.
- With R3 the operands have matching magnitudes and unrelated phases, because a phase vocoder's phase state at the end of the loop differs from its state at the start. Each partial gets a gain somewhere between a null and +3 dB for 20 ms.

Whether a 20 ms level dip of up to 4 dB on the downbeat is audible on a sustained B3 chord is a HYPOTHESIS. Test: loop a stretched 4-bar organ section eight times and compare, by ear and by the short-term level at the wrap, against the aligned version described next.

**Fix.** Align before fading, and pick the fade law from the result.

```text
after extracting out[0 .. targetFrames) from the 4-channel stretched buffer:
  ref  = mono sum of out[0 .. 960)
  for lag in -480 .. +480:                      # ±10 ms
      cand = mono sum of stretched[start + targetFrames + lag .. + 960)
      r[lag] = normalised correlation(ref, cand)
  best = argmax r
  use stretched[start + targetFrames + best + i] as the fade-out operand for every channel
  if r[best] >= 0.5:  linear weights (1 - u, u)          # coherent operands sum in amplitude
  else:               equal-power weights (cos, sin)      # incoherent operands sum in power
```

For `atempo` the best-lag correlation was 0.85 or higher in 13 of 20 stem renders, whereas the zero-lag correlation the code uses today was negative in 8 of the 20. Where the aligned correlation is high, a linear fade sums the two copies without a level change. For R3 it helps less, because the mismatch is phase rather than delay, but it removes the worst anti-phase cases. Compute the lag on the mono sum of all four channels so guitar and keys get the same splice point.

**The native loop seam uses the right law. VERIFIED (measurement).** For the unstretched loops, `slice_seamless_loop` crossfades the first 20 ms of the loop with the 20 ms that follow the loop end in the source. Across 170 sections of the 81 batch tracks the correlation between those two operands has a median of +0.11 (10th to 90th percentile -0.12 to +0.71). They are mostly uncorrelated, so equal-power is correct on average. The level change in the middle of the fade has a median of +0.3 dB; 14 sections with correlation above 0.8 get a bump of up to +2.7 dB, and the worst dip is -3.8 dB. The same correlation-aware rule would remove both tails, but this is a small effect and low priority.

### Q3.1 — The monitor bus: step-drop, adaptive resampling, or an Aggregate or Multi-Output device?

**Firm recommendation.** Keep two lines and put a prefilled, PI-controlled fractional resampler in `MonitorBusPumper`. Do not use a Multi-Output device. Treat an Aggregate device as an optional later mode, to be considered only after a ten-minute feasibility test passes.

#### What the code does. VERIFIED.

`MonitorBusPumper.java`:

- Constants: `RING_CAPACITY_FRAMES = 8192`, `DRIFT_HIGH_WATER_FRAMES = 4096`, `DRIFT_TARGET_FRAMES = 1024`, `CHUNK_FRAMES = 512` (lines 29 to 33).
- `offerStereo` (lines 251 to 287) is called by the primary pump with each 512-frame chunk before that chunk is written to the primary line. It drops the chunk silently if the monitor sink is not open.
- `pumpOneChunk` (lines 326 to 373): if `bufferedFrames > 4096` it advances the read position to leave 1024 frames, with no crossfade (lines 336 to 340). It then takes `min(512, bufferedFrames)` and writes it. There is no minimum fill before it starts consuming.
- The monitor line is opened with `WavSectionLooperEngine.BUFFER_FRAMES` (2048 frames).

#### The two drift directions. INFERRED (arithmetic from the constants).

At 48 kHz a clock offset of 10 ppm is 0.48 frames per second, 50 ppm is 2.4, and 100 ppm is 4.8.

**Primary faster than monitor.** The monitor line fills to 2048 frames and its writer blocks, then the ring grows. Each time the ring passes 4096 it loses at least 3072 frames (64 ms) in one step.

| Offset | Time between 64 ms drops |
| --- | --- |
| 10 ppm | 107 minutes |
| 50 ppm | 21 minutes |
| 100 ppm | 10.7 minutes |

A drop "every few minutes", as the dossier puts it, would need about 200 to 350 ppm, which is large for crystal-clocked devices. The first drop takes longer still, because the line and the ring both have to fill first.

**Monitor faster than primary.** The dossier does not consider this case. The ring is always empty, the monitor line drains, and the device runs out of data. JavaSound's CoreAudio output callback fills the shortfall with zeros (OpenJDK `PLATFORM_API_MacOSX_PCM.cpp`), so the result is a dropout of up to one device I/O buffer, typically 512 frames (10.7 ms).

| Offset | Time between underruns |
| --- | --- |
| 10 ppm | 17.8 minutes |
| 50 ppm | 3.6 minutes |
| 100 ppm | 1.8 minutes |

This direction glitches six times as often as the other for the same offset, and no code detects it.

**No cushion when the monitor starts late.** If the monitor sink opens after the primary pump has reached steady state (for example the user enables the monitor during playback), the monitor line starts empty and then receives exactly what it consumes. It runs with 0 to 512 frames of cushion indefinitely, even with zero drift, so any scheduling pause on the primary pump thread is an audible gap. If both start together, the primary's initial burst gives the monitor up to about 2048 frames. The cushion therefore depends on start order.

**Skew between the buses.** The primary line holds about 1536 to 2048 frames, so Hello A2A hears a rendered frame 32 to 43 ms after it is rendered. The monitor plays the same frame after 0 to 11 ms in the monitor-faster case, and after 64 to 128 ms (2048 in the line plus 1024 to 4096 in the ring) in the primary-faster case. Monitor minus A2A therefore ranges from about -43 ms to +96 ms, before device latencies. The dossier's 64 ms is only the size of the sawtooth within one direction. `nudgePlayheadBeats` and `syncPlayheadToTop` also call `flushRing()` (lines 850 and 870), which discards monitor audio without a crossfade.

The skew matters more than the tick. MRT3's drums lock to the loop as it arrives at Hello A2A. If the loop in the room is tens of milliseconds away from that, and the distance moves, the room hears MRT3 and the loop flam against each other, and no fixed calibration can remove it. A constant skew can be calibrated; a wandering one cannot.

**What is unknown.** The actual offset between `BlackHole 2ch` and the monitor device, and its sign. HYPOTHESIS. Measure it before anything else: log `bufferedFrames` and the monitor line's free space once per second for ten minutes of playback and fit a slope. That gives ppm and direction and tells you which of the two tables applies.

#### Why not a Multi-Output device. VERIFIED.

A Multi-Output device sends the same stereo signal to every sub-device. This machine already has one configured as the default output, and it reports 2 output channels (`system_profiler SPAudioDataType`). The application cannot give the two destinations different gains, and macOS does not allow volume control on a Multi-Output device (stated in the BlackHole README). The whole point of the monitor bus is a tucked or muted loop in the room with a full-level loop into Hello A2A, so this option fails on function.

#### What Java can and cannot do with an Aggregate device

From the OpenJDK source (`DirectAudioDevice.java`, `PLATFORM_API_MacOSX_PCM.cpp`):

- **Can, by the source: open one line with as many channels as the device has.** `DAUDIO_GetFormats` advertises channel counts `{1, 2, totalChannels}`. An aggregate of `BlackHole 2ch` plus a stereo output has four channels, so a 4-channel `SourceDataLine` should be offered. Frames would be `[A2A L, A2A R, monitor L, monitor R]`. INFERRED, not demonstrated: this machine has no Aggregate device. I listed the local mixers with a small JavaSound program and every device, including the Multi-Output device, reports channels `[1, 2]` and rejects a 4-channel 48 kHz 16-bit format, which is consistent with the source because each has two output channels.
- **Cannot: create or configure the aggregate.** Choosing the clock source and enabling drift correction happen in Audio MIDI Setup. The BlackHole README says to enable drift correction on every device except the clock source, and that built-in speakers or BlackHole 2ch can be the clock device.
- **Cannot: set a channel map.** The channel count is passed straight to the output unit, so application channel `i` goes to device channel `i`. The sub-device order in the aggregate fixes which pair is which.
- **Cannot: see device latency.** `getLongFramePosition()` returns frames written minus frames still in Java's ring, that is, frames the device callback has pulled. It excludes the device's own latency and safety offset.
- **Cannot: detect a sample-rate mismatch.** If the requested rate differs from the device rate by more than 1 Hz, the JDK inserts a converter silently. `JavaSoundPcmSink` does not check the device rate either.
- **Cannot: set the device I/O buffer size.**

An aggregate does give one clock, with the operating system resampling the non-master sub-device. That is the same thing an in-app resampler does. It is not strictly better, for four reasons: it needs manual setup per monitor device; the 4-channel path is unproven on this JDK; an aggregate changes shape when a sub-device (the FM9) is unplugged; and the monitor gain, mute and same-device guard would all have to move into the primary render path.

Feasibility test if you want to pursue it later: create an Aggregate device with BlackHole 2ch and the speakers in Audio MIDI Setup, then enumerate `AudioSystem.getMixerInfo()`, and for each mixer's `getSourceLineInfo()` check whether `DataLine.Info.isFormatSupported` accepts signed 16-bit, 48 kHz, 4 channels, frame size 8. If no mixer accepts it, drop the idea.

#### The resampler design

1. **Line size.** Open the monitor line with 1024 frames instead of 2048.
2. **Prefill.** On open and after every flush, write zeros until the monitor line is full, and do not consume from the ring until it holds `TARGET = 768` frames. From then on the monitor writer is paced by the monitor device (it blocks when the line is full), so the ring fill is the integral of the clock difference and is a usable control signal.
3. **Controller.** Once per chunk, with `fill` the ring fill smoothed by a 2 s exponential average (to hide the 512-frame sawtooth):

```text
e      = fill - TARGET                       # frames
integ  = clamp(integ + e * dt, ±50000)       # frame-seconds
eps    = clamp(2e-7 * e + 2e-9 * integ, ±3e-4)
```

A 500-frame error gives 100 ppm of correction. The clamp of 300 ppm is 0.5 cent of pitch, inaudible on a monitor feed.

4. **Resampling.** Produce 512 output frames per chunk by reading `512 * (1 + eps)` input frames from the ring at a fractional read position with 4-point cubic (Catmull-Rom) interpolation. Keep one frame of history and two of look-ahead.
5. **Guard rails.** If the ring exceeds `3 * TARGET` or stays empty for more than 200 ms after warm-up, resynchronise to `TARGET` with a 10 ms crossfade, increment a counter, and log a warning with the measured ppm. Never drop silently.
6. **Flushes.** Replace the bare `flushRing()` on nudge and sync with a 10 ms fade-out, flush, prefill.

Resulting latency: 512 to 1024 frames in the line plus 768 in the ring, 27 to 37 ms, against 32 to 43 ms on the primary. The skew becomes roughly constant and within about ±16 ms. Add a small fixed delay setting on whichever bus is early if a calibration shows a residual.

Test with fake sinks: two `FakePcmAudioSink`s whose consumption rates differ by +100 ppm and -100 ppm for ten simulated minutes. Assert zero resynchronisations, `abs(fill - TARGET) < 256` after warm-up, and no sample step larger than a sine input allows.

### Q3.2 — `WavSectionLooperEngine` concurrency audit and decomposition

I read all 1,698 lines and every caller. Three bugs are reproduced with a deterministic harness (compiled classes, `FakePcmAudioSink`, `pumpOneChunkForTest`). The rest are traced by reading.

#### Threads that touch the engine

| Thread | Entry points | Notes |
| --- | --- | --- |
| `studio-wav-looper` (the pump) | `pumpLoop`, `pumpOneChunk` (lines 1168 to 1380) | Renders under `stateLock`; writes to the line and publishes events outside it. Because the bus delivers SYNC subscribers on the publishing thread (`StudioEventBus.java`), this thread also runs `RealLoopsTempoConductor.onEngineChanged` and `StudioProfileManager.onHarmonicEngineChanged`. |
| Swing event thread | 16 ms timer in `StudioFrame.java:111` calling `pollPlayheadTick`; every cockpit handler in `PerformanceCockpitPanel` (play, stop, from start, sync, nudge, queue section, stem mix, gain, device, BPM spinner) | `pollPlayheadTick` publishes `BeatTickEvent`, whose SYNC subscriber `RealLoopsTempoConductor.onBeatTick` can call `requestTargetBpm` on this thread. |
| `studio-loop-stretch` | `LoopStretchManager` worker, calling back into `handleStretchedSectionReady` (lines 488 to 545) and `onStretchingChanged` | Cache hits and the native-tempo fast path invoke the callback synchronously on whichever thread made the request. |
| `studio-wav-monitor` | `MonitorBusPumper.pumpLoop` | Touches only `MonitorBusPumper` state. |
| `RealLoopsTabPanel` I/O worker | `coordinator.loadRealLoopTrack`, reaching `loadPreDecodedTrack` (lines 563 to 647) | Track loads run here, not on the Swing thread. |
| Roulette I/O worker (`PromptRoulettePanel`, publishing `PromptSelectedEvent` at lines 850, 879, 899) | SYNC subscriber `RealLoopsTempoConductor.onPromptSelected` (line 102), reaching `requestTargetBpm` | In Match Prompt mode the tempo request runs on this worker. |

`RealLoopsTabPanel` also owns a second, independent `WavSectionLooperEngine` for auditioning, with its own sink and pump. It shares no state with the performance engine.

#### What each lock protects

- `stateLock` guards every mutable engine field: `loadedTrack`, `nativeSections`, `activeSections`, `activeSectionBpms`, `activeSectionIndex`, `queuedSectionIndex`, `sectionFramePos`, `pendingActiveSwap`, `targetBpm`, `activeBpm`, the gain and crossfade state, `epochs`, `writtenLineFrames`, `playing`, `sinkOpen`, `stemMixMode`.
- `playSignal` only wakes the pump. `pumpLoop` reads `playing` and `closed` under `playSignal`, not `stateLock` (lines 1172 to 1185). This is benign: `pumpOneChunk` re-checks both under `stateLock` (line 1202) and the wait times out every 100 ms.
- `JavaSoundPcmSink`'s own monitor guards its `line` reference. Writes happen outside it.
- `LoopStretchManager` uses a generation counter to discard superseded work, and `handleStretchedSectionReady` rejects a result whose tempo differs from `targetBpm` by more than 0.1 (line 505) or whose track is no longer loaded.

Lock order is always `stateLock`, then the sink monitor. The engine never calls `monitorBus` while holding `stateLock`, and `MonitorBusPumper` never calls the engine. I found no cycle and no deadlock.

#### Bug B1 — the epoch base is wrong after any second track load. VERIFIED, reproduced.

`PlayEpoch` maps the line's frame counter to a section position. `audibleSectionFrameLocked` (lines 1453 to 1464) computes `(epoch.sectionFrameStart + (audLine - epoch.lineFrameStart)) mod sectionLength`.

Sequence, single-threaded, no race needed:

1. Track A plays. The line's frame counter reaches `N`.
2. `loadPreDecodedTrack` calls `pauseSinkLocked(true)` (line 574), which stops and flushes the line but leaves it open. Only `setAudioDevice` and `close` ever close it.
3. Line 607 sets `writtenLineFrames = 0L` and line 606 clears the epochs.
4. `play()` records an epoch at line frame 0 (line 760). The real line's counter is still `N`: in OpenJDK's `DirectAudioDevice` the byte position is reset only on open and close, and `flush()` leaves it alone.
5. Every position is now computed with `audLine - 0 = N + (frames since play)`, so the playhead is ahead by `N mod sectionLength`.

Harness output, 24,000 frames per beat:

```text
first load : after 51,200 frames  -> bar 0 beat 2 frac 0.133   (correct)
second load: after  5,120 frames  -> bar 0 beat 2 frac 0.347   (expected bar 0 beat 0 frac 0.213)
second load: after one full loop  -> bar 0 beat 2 frac 0.133   (expected bar 0 beat 0 frac 0.000)
```

The offset is exactly the 51,200 frames played before the load, and it never recovers.

Consequence: the beat counter, the chord display, `ChordChangedEvent` timing, and anything driven by `BeatTickEvent` (including Type-II Wander's bar counting) are offset by an arbitrary fraction of the loop for every track after the first. The audio is unaffected. A stop followed by play repairs it, because `stopInternal` sets `writtenLineFrames = sink.audibleFramePosition()` (line 823), which is why it may have looked intermittent.

Fix, in `play()` inside the `if (!playing)` branch, before `sink.start()`:

```java
sink.flush();                                      // discard anything written after the last stop
writtenLineFrames = sink.audibleFramePosition();   // rebase to the line's running counter
epochs.clear();
```

After a flush the line's position equals the total frames written since open, so this is exact. It also repairs bug B4 below. Remove the `writtenLineFrames = 0L` at line 607, or replace it with the same rebase.

Test to add: load track A, play 51,200 frames, load track B, play 5,120 frames, assert the playhead is at beat 0.213.

#### Bug B2 — a pending tempo swap is discarded by a section switch. VERIFIED, reproduced.

This is the interleaving the dossier asked about.

1. Swing thread: the user sets 132 BPM on a 120 BPM track. `requestTargetBpm` sets `targetBpm = 132` and starts the stretches, active section A first.
2. Swing thread: the user queues section B (`queuedSectionIndex = B`).
3. Stretch thread: A at 132 is ready. A is the active section and playback is running, so `handleStretchedSectionReady` stages `pendingActiveSwap = (A, 132, audio)` (line 534) to be applied at the next bar line.
4. Pump: if step 3 happened during A's last bar, the next bar line is the loop wrap. At the wrap the queued-switch branch runs first (line 1219). It sets `activeSectionIndex = B`, and because the pending swap belongs to A and not to B, lines 1228 to 1230 set `pendingActiveSwap = null`. A's stretched audio is dropped. `activeSections[A]` and `activeSectionBpms[A]` still hold the 120 BPM version.
5. Later the user queues A again. A enters at 120 BPM while `targetBpm` is 132, with nothing pending and nothing stretching.

Harness output:

```text
in section B          : activeBpm=132.0 targetBpm=132.0 stretching=false
back in section A     : activeBpm=120.0 targetBpm=132.0 stretching=false
after 3 more loops    : activeBpm=120.0 targetBpm=132.0
```

Consequence: an audible tempo drop on returning to A, a tempo readout that contradicts itself, and no recovery until some new tempo request arrives. With Type-II Wander or Follow Peak changing tempo every few bars while the player switches sections, this will happen in normal use.

`switchSectionNow` has the same defect at line 988 (bug B3, VERIFIED, reproduced): it clears the pending swap unconditionally, so even restarting the same section loses the tempo change (`activeBpm=120.0 targetBpm=132.0` after three loops).

Fix for both sites, before the pending swap is cleared and before `activeSections[...]` is read for the incoming section:

```java
if (pendingActiveSwap != null) {
    int i = pendingActiveSwap.sectionIndex();
    if (i >= 0 && i < activeSections.length && Math.abs(pendingActiveSwap.bpm() - targetBpm) <= 0.1) {
        activeSections[i] = pendingActiveSwap.audio();
        activeSectionBpms[i] = pendingActiveSwap.bpm();
    }
    pendingActiveSwap = null;
}
```

Tests to add: stage a swap for A, queue B, pump through the wrap, queue A, pump through the wrap, assert A plays at the new tempo; and the same with `switchSectionNow(A)`.

#### Interleavings that are safe, and why

- **Tempo swap and `nudgePlayheadBeats`. PREVENTED.** The nudge runs under `stateLock` (lines 856 to 868): it captures a crossfade tail, moves `sectionFramePos`, and records an epoch at `writtenLineFrames`, which is exactly the line frame the next rendered chunk will occupy because `writtenLineFrames` is advanced inside the lock at the end of each render (line 1359). The pump recomputes `nextBarIdx` and `nextBarFrame` from `sectionFramePos` at the start of every chunk (lines 1208 to 1209), so the pending swap fires at the first bar line after the new position and records its own epoch at `writtenLineFrames + f`. The epoch chain stays consistent. One small edge: `captureDryCrossfadeTailLocked` resets `xfadePos` and `xfadeTotal` (lines 1420 to 1421), so if a nudge lands within 10 ms before a bar line where a swap fires, the first fade is cut off part-way. That needs two events inside 10 ms and costs at most a faint click.
- **Tempo swap and a stem-mix ramp. PREVENTED.** The outgoing tail is rendered with the gains at the instant of capture (lines 1418 to 1419) while the incoming audio keeps ramping. The crossfade blends the two, so there is no step.
- **A stretch result landing at any moment. PREVENTED, apart from B2.** The handler runs entirely under `stateLock`. A result for a non-active section is installed immediately (lines 509 to 513). A result for the active section while stopped is installed immediately; while playing it is staged. A result for a track that is no longer loaded, or for a tempo that is no longer the target, is rejected. If it lands in the same chunk as a wrap it is applied either at that wrap or at the next bar line, and both are consistent.
- **Epoch eviction. PREVENTED.** The deque keeps 24 epochs. Only epochs within the line's 43 ms of latency are ever needed, and epochs are created at most once per boundary.

#### Other defects found by reading

| Id | Tag | Where | What happens | Fix |
| --- | --- | --- | --- | --- |
| B4 | INFERRED | `stopInternal` lines 820 to 825 against the pump's write at line 1370 | The pump can be between releasing `stateLock` and calling `writePcm16` when stop flushes the line. The late write then puts up to 512 frames of old audio into the stopped line. On the next play those frames are heard first (10.7 ms of stale audio) and the display leads by 10.7 ms until the next stop. | The flush and rebase in `play()` from B1. |
| B5 | VERIFIED (code) | Line 1370 | `sink.writePcm16`'s return value is ignored. `JavaSoundPcmSink.writePcm16` returns 0 immediately when the line is null or closed (lines 109 to 111). The pump then loops without blocking: it advances through the loop, records epochs, publishes section events and floods the monitor ring at CPU speed. | If fewer bytes than requested were written while `playing` is true, sleep 5 ms, and after about 200 ms of no progress stop transport with an "audio output lost" status. |
| B6 | VERIFIED (code) | Line 750 | `publishIfActive(transEv)` is called inside `synchronized (stateLock)` in the device-open failure path of `play()`. It breaks the class's own rule of publishing outside the lock. Latent today because no SYNC subscriber of `TransportStateEvent` calls back into the engine. | Return the event from the block and publish after it. |
| B7 | VERIFIED (code); the harm is latent | Lines 1374 to 1378, `StudioEventBus` SYNC delivery | The pump publishes `HarmonicEngineChangedEvent`, tempo and section events itself, so the two SYNC subscribers of `HarmonicEngineChangedEvent` run on the audio thread: `RealLoopsTempoConductor.onEngineChanged` (line 103) and `StudioProfileManager.onHarmonicEngineChanged` (line 95). On a section switch both return after a cheap comparison, because the track has not changed. Their expensive branches (a tempo request; saving and loading a profile file, lines 118 to 127) run on whichever thread delivers the first engine-changed event after a track change, which is normally the load thread. Nothing stops a future SYNC subscriber, or a change to these two, from putting slow work on the audio thread, where it becomes a gap in the A2A feed. | The pump enqueues events to a single relay thread and never calls `bus.publish`. |
| B8 | INFERRED | `pollPlayheadTick` (lines 1083 to 1164), `activeAudibleEpochLocked` (line 1441), `audibleSectionFrameLocked` (line 1462) | The line position is read separately for the epoch lookup and for the frame calculation. If the device advances across an epoch boundary between the two reads, one tick pairs the old epoch with the new position and can show the wrong chord for 16 ms. | Read `sink.audibleFramePosition()` once per tick and pass it to both. |
| B9 | INFERRED | Queued-switch branch, lines 1231 to 1232 | Section B enters with `activeSectionBpms[B]`. If B's stretch has not landed, B plays at the old tempo while A was already at the new one, then B swaps at its next bar line. The listener hears new tempo, old tempo, new tempo. `LoopStretchManager` stretches the active section first and the others after, so this window is the stretch time of one section. | Commit tempo for all needed sections together (component 2 below). |
| B10 | INFERRED | `requestTargetBpm` lines 407 to 434 | The target is set under `stateLock`, and the stretch request is issued after the lock is released. Two threads can interleave, for example the Swing thread via the BPM spinner and the roulette I/O worker via `onPromptSelected` in Match Prompt mode, or the track-load worker via `onEngineChanged`: T1 sets 126, T2 sets 120, T2 requests 120, T1 requests 126. The manager's newest request is 126 and it discards the 120 work, but `targetBpm` is 120, so the 126 results fail the check at line 505. Nothing lands and the engine stays at the old tempo with a target it will never reach. | Carry a request number from the engine through the callback and compare that instead of the tempo, or hold a dedicated lock across both steps. |
| B11 | VERIFIED (code) | Lines 993 and 1238 | `stemMixMode = stemMixMode.resolveAvailable(...)` overwrites the user's chosen mix whenever a section lacks a stem, and never restores it. Latent: all 194 sections ship both files. `resolveAvailable` also checks only that a stem exists, not that it has signal, which is why `guitar_only` goes silent on keys-only tracks. | Keep the requested mode and the effective mode in separate fields. Treat a stem below about -60 dBFS RMS as absent (the builder can write per-stem RMS into the manifest). |
| B12 | VERIFIED (code) | `play()` line 742 | `sink.open` runs under `stateLock`, so the Swing timer's `pollPlayheadTick` blocks for as long as CoreAudio takes to open the device. | Cosmetic. Open outside the lock if it is ever noticeable. |
| B13 | INFERRED | `stopInternal` | On stop, `sectionFramePos` is the render position, which is ahead of the audible position by the line's fill, and the flush discards that audio. Each stop and play skips up to 2048 frames (43 ms) of the loop. | Optional: set `sectionFramePos = audibleSectionFrameLocked()` before the flush. |

#### The components to split out

Three components, each with a narrow seam, plus one rule.

**1. `PlayheadClock` — the epoch map.**

- Owns `writtenLineFrames` and the `PlayEpoch` deque.
- API: `rebase(long lineFrame)`, `mark(long lineFrame, int section, int sectionFrame, int sectionLength, double bpm)`, `Position resolve(long audibleLineFrame)`.
- It holds no reference to the sink. The caller reads the line position once and passes it in, which removes B8 by construction.
- Seam: the six `recordEpochLocked` call sites become `clock.mark(...)`; `pollPlayheadTick` and `queueSection` call `resolve` once.
- About 120 lines. Bugs B1, B4, B8 and B13 become plain unit tests with a counter in place of a line.

**2. `SectionBufferBank` — tempo generations.**

- Owns `nativeSections`, `activeSections`, `activeSectionBpms`, `targetBpm`, `pendingActiveSwap` and a request counter.
- API: `long requestTempo(double bpm)`, `void onStretched(long requestId, int section, LoadedSectionAudio audio)`, `Commit pollCommit(int activeSection, Integer queuedSection)` called by the pump at every bar line and wrap, `LoadedSectionAudio audio(int section)`, `double bpm(int section)`.
- Policy inside: results are kept in a staging array keyed by request number. A commit is offered only when the active section and the queued section, if any, are both staged for the current request. The commit flips every staged section at once. Sections that arrive later are flipped when they arrive, since they are not playing.
- Seam: it replaces the body of `handleStretchedSectionReady` and the three swap sites in `pumpOneChunk` (wrap swap, interior swap, the clearing in the queued-switch branch) with one call.
- About 200 lines. It removes B2, B3, B9 and B10 as a class rather than one at a time.

**3. `LoopChunkRenderer` — the signal path.**

- Owns the three smoothed gains, the crossfade tail and its counters, soft clipping and PCM16 conversion.
- API: `render(LoadedSectionAudio audio, int fromFrame, int frameCount, float[] dryOut, byte[] pcmOut)` and `beginCrossfadeFrom(LoadedSectionAudio outgoing, int fromFrame, int frames)`, which mixes a fade still in progress into the new tail instead of cutting it.
- Seam: the pump loop changes from a per-frame branch to "find the next boundary inside this chunk, render up to it, handle the boundary, continue". That is shorter and removes the per-sample conditionals.
- Pure and deterministic, so gain ramps and crossfade continuity can be tested on arrays.

**The rule: the pump never publishes.** Give the engine a single-thread relay with an ordered queue. The pump enqueues; the relay calls `bus.publish`. That removes B6 and B7 and keeps every subscriber, present and future, off the audio thread.

Order of work: the two-line fixes for B1 and B2/B3 first, with their tests, because they are user-visible today. Then the relay rule and B5. Then the three extractions, `PlayheadClock` first since it is the smallest and the most self-contained.

### Q4.1 — Will a section's own accompaniment prompt steer tempo, groove and density while a Goose or Spafford adapter keeps its timbre?

No code implements this yet. VERIFIED: the ten `*_accomp_prompt_10s.wav` files exist under `data/real_loops/<id>/`, but no `track.json` references them and nothing in `practice-studio` reads them.

#### What the code establishes. VERIFIED.

- **How style reaches the model.** A 10 s clip at 16 kHz mono goes through MusicCoCa to one 768-dimensional embedding, which is quantised to 12 tokens of 1024 values each (`magenta_rt/musiccoca.py`: `clip_length = 10.0`, `sample_rate = 16000`, `rvq_depth = 12`, `rvq_codebook_size = 1024`). The same 12 tokens are repeated on every 40 ms frame. In `MagentaRTA2A.depthformer_config` (`magenta_rt/mlx/model.py` lines 620 to 697) they are embedded, summed, projected, and merged with the input-audio, role and guidance tokens into the encoder's input.
- **How much of it is used.** This project runs Hello A2A with style depth 4 (`AGENTS.md` section 5), so tokens 5 to 12 are masked. Four tokens is 40 bits.
- **Where an adapter acts.** The encoder has no cross-attention; the temporal decoder cross-attends to the encoder; the depth decoder has `use_cross_attention=False` and sees only the temporal decoder's output for the current frame. `_matches_lora_target` in `src/mrt3_goose/train/lora.py` (lines 133 to 187) restricts a `depth_decoder` adapter to `decoder/depth_body/transformer/x_layers_*`. The style embedder, the encoder and the temporal decoder are untouched.
- **What the adapters were trained on.** `src/mrt3_goose/tokenize/sharder.py` (lines 552 to 565) computes training style tokens from the plain sum `bass + drums + other`, in 10 s clips every 5 s. So a guitar-free 10 s band mix is exactly the kind of signal the adapters were conditioned on. What is out of distribution about a backing-track prompt is its content and level, not its format.

Three consequences follow from the structure. INFERRED.

1. A style token cannot carry the drum pocket in the sense of beat phase or bar position. It is constant over time. Timing has to come from the audio input, which is what the dossier's own probe result (onset lock roughly doubling with the loop in the input) shows.
2. Whatever a style token does to arrangement, density and tempo feel, it does through frozen stock weights. The adapter does not change how strongly a prompt steers; the stock model's response is what you get.
3. The adapter changes only the last step, from the temporal decoder's per-frame state to codec tokens. It was trained only on states produced under Goose or Spafford style tokens, guitar-only inputs and that band's past output. Whether its effect carries over to states produced under a session-band prompt is the open question.

#### What the prompts look like to the style encoder. VERIFIED (MusicCoCa run on CPU).

| Prompt | RMS dBFS | Peak | First four tokens |
| --- | --- | --- | --- |
| `-fmrxy7VxEI` A | -17.1 | 0.88 | 456, 107, 349, 958 |
| `-fmrxy7VxEI` B | -17.0 | 0.96 | 456, 261, 895, 958 |
| `Z58ChcSz4IQ` Verse | -15.1 | 0.87 | 968, 302, 548, 1001 |
| `Z58ChcSz4IQ` Chorus | -14.2 | 0.86 | 968, 469, 349, 983 |
| `hlwBc6l3Q_I` Quiet | -25.1 | 0.29 | 911, 348, 226, 979 |
| `hlwBc6l3Q_I` Groove | -21.9 | 0.73 | 868, 938, 212, 294 |
| `hlwBc6l3Q_I` Peak | -19.9 | 0.81 | 1013, 648, 854, 1002 |
| `wRNzsTGz_YU_groove` Main | -13.8 | 0.99 | 456, 699, 503, 986 |
| `wRNzsTGz_YU_vamp` Vamp | -18.7 | 0.99 | 618, 492, 771, 369 |
| `wRNzsTGz_YU_vamp` Peak | -17.3 | 0.92 | 663, 492, 771, 320 |

- **Sections are distinguishable at depth 4.** Every pair of sections from the same track differs within the first two tokens. My worry that depth 4 would erase the difference is refuted.
- **Every section switch is a coarse style change.** The *Elizabeth Reed* Vamp and Peak prompts have a cosine similarity of 0.963, yet differ in the first token (618 against 663). *Meditation* Quiet against Groove is 0.116. Auto-pushing a prompt on each section change therefore sends the model a new coarse style every time, even between sections the embedding considers nearly identical.
- **Level changes the tokens.** Re-encoding the same file quieter:

| Change to the file | Files whose first four tokens changed (of 10) | Cosine similarity to the original |
| --- | --- | --- |
| -6 dB | 6 | 0.97 to 0.99 |
| -12 dB | 9 | 0.87 to 0.96 |
| -18 dB | 10 | 0.74 to 0.91 |

  Upstream says the same in a comment in `HelloA2aLiveStyle.h` ("MusicCoCa embeddings are not level-invariant") and normalises each live window to a peak of 0.95. This project's prompt server deliberately embeds without normalising (`src/mrt3_goose/prompts/server.py`, comment near line 1421), which matches how the training tokens were made.
- **The prompts are not at training level.** The guitar-free accompaniment in 24 sampled training slices per set, in 10 s windows:

| Training set | 5th percentile | Median | 95th percentile |
| --- | --- | --- | --- |
| Cotter 2026 | -18.7 dBFS | -16.8 dBFS | -15.4 dBFS |
| Spafford 2026 | -23.7 dBFS | -18.2 dBFS | -15.6 dBFS |

  Two prompts are louder than the Cotter range (-13.8 and -14.2) and two are well below it (-21.9 and -25.1).
- **Coarse-token coverage.** How often each prompt's first token occurs among the style windows in the training shards:

| First token | Prompts | Cotter 2026 (5,145 windows) | Spafford 2026 (6,937 windows) |
| --- | --- | --- | --- |
| 456 | *Wicked Game* A and B, *Elizabeth Reed* Main | 1.3 percent | 5.0 percent |
| 968 | *Slow Dancing* Verse and Chorus | 0.6 percent | 2.9 percent |
| 868 | *Meditation* Groove | 1.2 percent | 0.8 percent |
| 1013 | *Meditation* Peak | 0.3 percent | 0.1 percent |
| 618 | *Elizabeth Reed* Vamp | 0.1 percent | 2.8 percent |
| 663 | *Elizabeth Reed* Vamp Peak | never | 0.2 percent |
| 911 | *Meditation* Quiet | never | never |

  No prompt's four-token prefix occurs in any training set, but that is normal: four-token prefixes are almost unique even inside the training data (4,415 distinct among 5,145 Cotter windows), so it is not evidence of anything. The first token is the informative level. *Meditation* Quiet is the outlier on every axis: first token never seen by any adapter, 8 dB below the Cotter median, peak of 0.29.

#### The answer

Whether the adapters keep their timbre under these prompts, drift toward stock tone, or become unstable in quiet passages is a HYPOTHESIS. The structure says steering strength equals the stock model's and timbre retention depends on how the adapter generalises; the measurements say where the risk concentrates (quiet, low-level prompts with unseen first tokens) and that level is an uncontrolled variable today.

Cheapest decisive experiment, offline, with the existing probe harness:

- Inputs: the loop beds of three sections chosen to span the risk: *Elizabeth Reed* Vamp, *Slow Dancing* Verse, *Meditation* Quiet. 40 s each, style depth 4.
- Models: stock and one adapter.
- Style conditions: (a) the section's own prompt as shipped, (b) the same prompt with one gain applied to bring it to -17 dBFS RMS, (c) one embedding pooled over all of the track's section prompts (average the embeddings, then normalise, as upstream pooling does), (d) a known-good prompt from the existing roulette database.
- Measures: drone count and onset lock (both exist); prompt adherence, the cosine between the output's MusicCoCa embedding and the prompt's; timbre retention, the cosine between the output's embedding and the mean embedding of about 50 accompaniment windows from the adapter's training slices.
- Decision: adopt per-section prompts if, for the adapter, condition (a) or (b) shows no more drones than (d), higher prompt adherence than (d), and timbre retention at least 80 percent of (d)'s. If (c) passes and (a) fails, use one prompt per track and let the existing ladder rungs carry the verse-to-chorus energy. If (b) beats (a), the level convention is confirmed.

Two design recommendations that hold whatever the experiment shows:

- **Fix the level convention now.** Write prompts at the training level: one gain per track so that the median 10 s RMS of its guitar-free mix is about -17 dBFS, never per-window normalisation, since that would erase the level difference between quiet and peak sections that the training tokens also carried.
- **Do not auto-push on every section switch.** Push a new prompt only when the two sections' embeddings are genuinely different (cosine below about 0.8). For near-identical sections the switch buys nothing and costs a coarse style change.

### Q4.2 — The level ratio of the Real Loop to the live guitar going into A2A

There is no theoretical optimum I can derive from the code. What the code and data do provide are anchors, and they are enough to choose a starting point and an experiment.

VERIFIED (code and measurement):

- The adapters were trained with the isolated guitar stem as the only input (`AGENTS.md` section 5). Keys in the input are something the adapters never saw.
- Level of that training input, in 10 s windows over 24 sampled slices per set:

| Training set | 5th percentile | Median | 95th percentile |
| --- | --- | --- | --- |
| Cotter 2026 guitar stem | -29.0 dBFS | -20.7 dBFS | -16.9 dBFS |
| Spafford 2026 guitar stem | -49.0 dBFS | -24.4 dBFS | -18.6 dBFS |

- Level of the Real Loop beds as the engine sums them with each track's `defaultStemMix`, over all 194 sections: median -22.7 dBFS, 5th to 95th percentile -28.2 to -19.4 dBFS.

Two things follow. INFERRED.

1. At a send gain of 0 dB the bed alone is at the level of a normal training guitar input. The model has every reason to treat it as the instrument it is following, which fits the reported gain in onset lock. Adding a live guitar at a similar level makes the sum about 3 dB hotter than the training median and gives the guitar only half of the encoder's input.
2. "0 dB" is not a fixed ratio. Bed level varies by 9 dB across the library, so the same fader position means a different balance on every track.

Recommendations:

- **Make the ratio a controlled quantity.** Have the builder write the bed's RMS into `track.json` (for example `bedRmsDbfs`) and have the engine apply a per-track trim on the A2A send only, so every bed arrives at one reference level (-23 dBFS is close to the current median). The room monitor keeps its own fader.
- **Starting point.** Bed 6 dB below the live guitar's typical RMS, and the sum kept inside the training input range (about -29 to -17 dBFS for Cotter). This is a starting point, not a result.

HYPOTHESIS, with a test. The codec's eight input levels refine the loudest content first, so there should be a level below which the bed no longer changes the coarse tokens and stops helping, and a level above which the guitar's own tokens are displaced. Find both directly with the frozen input encoder (upstream `scripts/encode_input_audio.py`): encode a dry guitar take alone, then mixed with a bed at 0, -6, -12, -18 and -24 dB relative to the guitar. For each mix, compute the share of frames whose token changed against guitar-alone, separately for levels 1 to 2 and levels 3 to 8. The useful window is where the coarse levels still mostly follow the guitar and the fine levels have changed. Then confirm with the probe's onset-lock score at the two or three ratios inside that window. If onset lock is flat across the window, pick the quietest bed, which leaves the most room for picking dynamics.

### Q4.3 — Zero-training Allman Brothers style banks

Things to watch, each tied to something checked above.

- **Level. VERIFIED that it matters.** Tokens move with level (Q4.1). A 1971 live master is quieter and more dynamic than a modern soundboard. Apply one gain per album so the guitar-free mix's median 10 s RMS lands near the training median (about -17 dBFS), and keep the relative dynamics inside the album.
- **Tape hiss matters less than feared. VERIFIED for the mechanism.** MusicCoCa hears 16 kHz mono, so nothing above 8 kHz reaches it. Hiss and bleed below 8 kHz do. Stereo placement (two drummers panned apart) is collapsed to mono before embedding.
- **Residual guitar is the main risk. INFERRED.** That band has two lead guitars, often in harmony, and the second-stage guitar separator was chosen for one guitar against keys. Guitar left in `other` puts guitar into the prompt. The project's own notes (`RESEARCH_POSSIBILITIES.md`, which is a brainstorm board and not established fact) record guitar in the prompt as a cause of the model playing guitar-like parts. Run the existing bleed scorer on these demixes and take windows only from the green bucket.
- **Coverage screen. VERIFIED as computable; its predictive value is a HYPOTHESIS.** For each candidate window, compute the first style token and look up how often it occurs in the target adapter's training shards. This takes about 0.2 s per window on CPU. Start by admitting only windows whose first token occurs at least 10 times. To learn whether the screen predicts anything, probe six windows that pass and six that fail and compare drone rate and onset lock. If there is no difference, drop the screen.
- **Quiet passages. INFERRED.** Upstream's live-style code skips windows below an RMS of 0.005 (about -46 dBFS) with the comment that conditioning on silence walks the model into silence. Organ-only interludes and drum breaks are the windows most likely to be both quiet and far from the training distribution. Exclude windows more than about 8 dB below the album median unless they are wanted as deliberate quiet rungs, and test those rungs individually.
- **One bank, one convention.** Index these with the same 10 s framing, the same un-normalised embedding path and the same depth-4 comparison the existing roulette database uses, so the transition logic reviewed in dossier 2 treats them like any other window.

---

## 3. Silent failure modes and missing tests the dossier did not ask about

### Python builder (`scripts/build_real_loops_batch.py`)

1. **The default mix never looks at the guitar level. VERIFIED.** Line 918: `default_mix = "guitar_only" if oth_rms < -38.0 else "guitar_plus_keys"`. A track whose guitar stem is empty and whose keys happen to be below -38 dBFS would default to a silent bed. In the shipped library 4 sections have `guitar_only` below -50 dBFS and 44 have `other_only` below -50 dBFS. Write both RMS values into the manifest and choose the default from both.
2. **A user-specific absolute path is the default for `--media-root`. VERIFIED.** Line 710. `AGENTS.md` asks for explicit data roots and no hard-coded machine paths. Make the argument required.
3. **`--stage finalize` rewrites every track in the plan. VERIFIED.** There is no way to rebuild one track. Add `--only`.
4. **`LOW_CC50` cannot detect a 16th-note error. VERIFIED.** The threshold is 0.50 (line 956) and a wrong 16th changes `cc50` by about 0.01 (0.697 against 0.707 on `W0qArI8BVA0`). Add the `BEAT1_FAR` and `BEAT1_MARGIN` flags from Q1.1.
5. **The seam reel cannot detect a Beat-1 phase error. INFERRED.** Add the click-overlay reel from Q1.1.
6. **Nominal BPM is never checked against the audio. VERIFIED.** Add the loop-period measurement from Q1.1 and flag a difference above 0.03 percent.
7. **A section's loop start carries the previous section's ring-out. INFERRED.** See Q2.2. Check: compare the chroma of the first 300 ms of each non-first section's loop with the section's own last chord and with the previous section's last chord. Where the previous section wins, take the first 300 ms from a later repetition of the same section if one exists.
8. **Seven of the 88 Elevated tracks are outside the two batch plans.** The plans hold 27 and 54 tracks. I did not audit the other seven or the Beat-1 of the five hand-built hit-list bundles.

### Java engine and sinks

9. **A missing output device falls back silently. VERIFIED.** `JavaSoundPcmSink.findMixer` (lines 153 to 171) accepts a partial name match, and `open` falls back to the system default with only a log line (lines 63 to 70). On this machine the system default is a Multi-Output device, so a mistyped or unplugged primary device would send the loop to the speakers at full level as well as to BlackHole, and the same-device guard, which compares names, would not notice. Fail loudly instead: surface an error state and do not play.
10. **No sample-rate check. VERIFIED.** The JDK inserts a rate converter silently when the device is not at 48 kHz. Check the device's rate on open and warn.
11. **No test loads a second track, combines a tempo change with a section switch, or runs two threads.** `WavSectionLooperEngineTest` has two tests, `MonitorBusPumperTest` one, `PaddedWrapStretcherTest` three, `RealLoopsTempoConductorTest` two.
12. **The stretcher's seam test cannot fail for the right reasons.** It uses `FakeLoopTimeStretcher`, which has an exact time map and no phase behaviour. Add an integration test, skipped when the binaries are absent, that runs the real backends on a synthetic chord pad plus click loop and asserts the output length, the click position within 2 ms, and the level change across the wrap within 1.5 dB.
13. **`RealLoopsTempoConductor.closed` is a plain boolean read from several threads. VERIFIED.** Make it volatile.
14. **`MonitorBusPumper` has no counters.** Dropped frames, underruns and resynchronisations are invisible. Count and log them; that alone would have answered the drift question empirically.

### Section prompts

15. **Prompt files are orphaned.** Add an optional `accompPrompt` field per section in `track.json` and record the prompt's RMS and its 12 tokens beside it, so a level or encoder change is detectable later.

---

## 4. Dossier inaccuracies

1. **"Sub-ms Beat-1 locking."** The Stage A search step is about 1 ms and the objective's peak is about 0.5 ms wide, so the search does not resolve its own objective (the true maximum is a median of 1.49 times the value the grid finds), and three tracks are off by one to three 16ths.
2. **The cause given for `W0qArI8BVA0`** ("a loud snare/crash peak sat at -594 ms"). The same objective, sampled fully, prefers +48 ms. The cause is the search grid.
3. **`0ScKDTjylT8` is presented as resolved by re-weighting Stage A.** Its shipped Beat-1 is still about one 16th (197 ms) early by three independent indicators.
4. **"Zero `[LOW_CC50]` flags" and "100% manual ear-audit on combined seam reels" as evidence of correct locks.** Neither check can see a 16th-note phase error.
5. **"We currently use `ffmpeg atempo` as fallback until the user installs `rubberband`."** Both `rubberband` and `rubberband-r3` are installed on this machine and R3 is selected.
6. **"Up to 64 ms variable latency skew" and "a tick every few minutes."** 64 ms is the sawtooth in one drift direction only; the possible skew spans about -43 to +96 ms. A drop every few minutes needs 200 to 350 ppm of clock offset; at a more typical 50 ppm it is every 21 minutes. The opposite drift direction, which underruns instead of dropping, is not mentioned.
7. **"Pre-rendering 2–3 bars ahead."** `PRE_RENDER_LOOKAHEAD_BARS` is 2.
8. **Framing of the `accomp_prompt_10s.wav` direction as feeding prompts "when loading/switching sections."** That describes an intention. No code path does it.
9. **Expected tempo drift of ±0.2 to 0.5 percent on live-feel tracks.** Measured drift on the hit-list tracks is 0.06 to 0.13 percent.

Claims I checked and found correct: the corpus size (93 track directories, 194 sections), every line count in the component table, the Stage A weights and the Stage B score formula, the stretch clamp and quantisation constants, the ring and drift constants, and the observation that `guitar_only` goes silent on keys-only tracks.

---

## 5. What I could not verify

- Anything about how something sounds. No listening was done. The three Beat-1 corrections need the click-overlay check.
- Anything about model behaviour: all of Q4, the tone half of Q2.1, and the triplet-meter question. No model or GPU runs.
- Real audio hardware: the clock offset and its sign between the two devices, whether JavaSound offers a 4-channel line on an Aggregate device, and what a write does when a device disappears. Engine bugs B1 to B3 are reproduced against the fake sink, whose position semantics I matched against the OpenJDK source, not against a real line.
- The size of the guitar-against-keys timing shift when stems are stretched separately. The mechanism is verified in the code; my measurement had too few usable windows.
- The seven Elevated tracks outside the batch plans, the Beat-1 of the five hit-list bundles, and the count of skipped 6/8 scrapes.
