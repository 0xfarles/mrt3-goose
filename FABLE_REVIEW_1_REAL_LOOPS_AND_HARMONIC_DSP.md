# Fable Review Dossier 1 of 3 — Real Loops Pipeline, Beat-1 DSP, Live Time-Stretch & Section Audio Prompts

**Date:** 2026-12-30  
**Target Scope:** Audio ingestion, stem separation, Beat-1 alignment, dual-bus PCM looper DSP, live background BPM stretching, and per-section guitar-free audio prompts across `mrt3-goose` (`HEAD = c716086`) and `practice-studio` (`HEAD = e6c4fd8`, `studio-harmonic/realloops/`).  
**Companion Dossiers:**
- [FABLE_REVIEW_2_MRT3_CONTROL_GLIDE_AND_SLERP.md](FABLE_REVIEW_2_MRT3_CONTROL_GLIDE_AND_SLERP.md) (MRT3 Live Control Surface, Dual-LFO Modulation, Smooth Switch & 768-d MusicCoCa SLERP)
- [FABLE_REVIEW_3_PRACTICE_STUDIO_ARCHITECTURE_AND_UX.md](FABLE_REVIEW_3_PRACTICE_STUDIO_ARCHITECTURE_AND_UX.md) (Practice Studio v2 Architecture, Live Chords/Embellishment Deck, Studio Profiles & Phase 2 Roadmap)

**How to Review This Document:** Please critique like a skeptical audio/MIR engineer and real-time DSP architect. Challenge our assumptions on Beat-1 locking, SpectroStream interaction with time-stretched loops, cross-device CoreAudio drift, `WavSectionLooperEngine` concurrency/state-machine complexity, and the new per-section accompaniment-prompt hypothesis. Flag silent failure modes, missing tests, and highest-ROI fixes.

---

## 1. System Context & What We Built

Live playtesting and 8-bit MLX controlled probes (`data/eval/elevated_poc/yFio_dOM1d4/elevated_poc_report.json`) showed that feeding **demixed real studio chord beds** (`drums` and `bass` stripped via our 2-stage BS-RoFormer + HTDemucs cascade, leaving clean `guitar.wav` + `other.wav` keys/pads) alongside live Fractal FM9 guitar into **Hello A2A** nearly doubled onset lock on our fine-tuned adapters vs. Stock (`Spafford s0400 +0.314`, `Cotter s0400 +0.306` vs. `Stock +0.178`, `0/12` drones). Crucially, the live musical sweet spot turned out to be **Dual-Bus routing**: feeding the Real Loop steadily at **`0 dB` to Hello A2A** (`BlackHole 2ch`) while tucking the **Room Monitor bus low (`-9` to `-18 dB` or Ghost Mute)** so MRT3's freshly improvised bass/drums/keys dominate the speakers.

We scaled this from a 1-track POC to a **93-track (`194`-section, `2.6 GB`) verified Real Loops library** under `mrt3-goose/data/real_loops/` backed by a native Java 48 kHz dual-bus PCM engine with live `±15%` background time-stretching in `practice-studio`.

### Current Corpus Snapshot (`data/real_loops/`, `93` tracks / `194` sections)
- **88 Elevated Jam Tracks** (auto-built from `182` JamHunter OCR chord scrapes in `audio/scrapes/` via `scripts/build_real_loops_batch.py`, `977` lines): `58–142 BPM`, `10` keys (`D, B, A, E, C, G, C#, F, F#, Bb`), Aeolian / Ionian / Mixolydian / Lydian / Blues; `2` and `3` sections per track.
- **5 Custom Non-Elevated YouTube Hit-List Bundles** (fetched via `scripts/fetch_jam_track.py`, `408` lines — downloads `<=720p` video + 48 kHz WAV + interval/deduplicated chord-chart slides + `contact_sheet.jpg`):
  1. `-fmrxy7VxEI` — *Wicked Game (Chris Isaak)* (`111.0 BPM`, B Dorian, 2 vocal-free 8-bar sections: `Intro Groove` `-64.8 dBFS` vocals + `Lush Swell` `-50.1 dBFS` vocals)
  2. `Z58ChcSz4IQ` — *Slow Dancing (John Mayer Style)* (`68.0 BPM`, C# Aeolian, `Verse` 8b + `Chorus` 4b with bass-decoded `1 + 3` beat anticipations)
  3. `hlwBc6l3Q_I` — *Meditation (Cory Wong Style)* (`84.0 BPM`, E Mixolydian, 3 dynamic tiers: `Piano Quiet` → `Full Groove` → `Peak Climax`, skipping a 1-bar mid-song drum fill)
  4. `wRNzsTGz_YU_groove` — *In Memory of Elizabeth Reed — Main Groove* (`115.0 BPM`, A Dorian, 8b B3 organ pocket, `corr = 0.988`)
  5. `wRNzsTGz_YU_vamp` — *In Memory of Elizabeth Reed — Extended Solo Vamp* (`110.0 BPM`, A Dorian, 8b `Funk Vamp` `-13.9 dBFS` + 8b `Horn Swell` `-11.5 dBFS`)
- **All `93/93` tracks (`194/194` sections) pass hard invariants:** `schemaVersion == 1`, `48000 Hz`, 2-ch stereo `PCM_24`, `guitar.frames == other.frames`, `abs(frames - round(bars * 4 * 60 / bpm * 48000)) <= 1`, `sum(beats) == bars * 4`, finite non-silent audio, and 100% manual ear-audit on combined seam reels (`batch25` 162s + `batch50` 324s + hit-list 60s).

---

## 2. Offline Ingestion & Alignment Pipeline (`mrt3-goose`)

### 2.1 Scrape Parsing & Cycle Selection (`scripts/build_real_loops_batch.py`)
1. **Strict 4/4 Gate:** Excludes `6/8` and `3/4` scrapes (`six_frac > 0.40 and four_frac < 0.40`, ~15 tracks skipped) and out-of-band tempos outside `[58, 165]` BPM.
2. **Tier-1 + Tier-2 Structure Parser (`parse_scrape_plan`):**
   - RLE-collapses consecutive identical OCR chords (`evs`) and merges consecutive `structure.sections` entries sharing the same normalized name (e.g., two 2-bar `"A Section"` halves → one 4-bar section).
   - **Tier 1:** Exact RLE match against `structure.sections` with beat-relative boundary snapping (`dur_err <= 0.40 s`, `max_snap_err <= 0.52` beats, `bars ∈ {4, 8, 12, 16}`).
   - **Tier 2 Fallback:** Start-chord-locked fuzzy LCS (`>= 0.78`) when JamHunter's LLM-summarized `structure.sections` differs by 1 turnaround/passing chord from the frame-by-frame OCR `chords[]` timeline.
   - Selects ONE compact interior cycle (`span_sec <= 110 s`, `t_lo >= 15 s`, `+6 s` pre/post margins) so demixing costs only ~`1 min/track` on M5 Pro MPS (`RTF = 0.94–1.02x`, `59.9 min` audio for 54 tracks in `56m 31s`).
3. **Coarse Scrape-to-MKV Offset Alignment (`find_scrape_to_media_offset`):**
   - Raw `.mkv` files have constant intro offsets relative to scrape timestamps (`delta_t ∈ [-29 s, +118 s]`, up to `+118 s` when matching a later interior repeat).
   - Sweeps 10 Hz `chroma_cqt` (unit-normalized, mean-subtracted across time) over `[-30 s, +120 s]` at `0.1 s` steps (`corr` gate `>= 0.30`).

### 2.2 Two-Stage Sub-ms Beat-1 Locking (`snap_beat1_joint`)
Earlier kick-only locking (`±100 ms` search) suffered `30–213 ms` phase clamps and missed half-time Beat-3 snares (`dJu5UO0gkQ0` @ 136 BPM, `3_dEI5zgzdI` @ 122 BPM, `z6_AjDIAsoo` @ 98 BPM). Current algorithm:
- **Stage A (Sub-ms Beat-Grid Comb mod `beat_s`):** Bandpass kick (`<110 Hz`) + snare (`200–1800 Hz`) + bass onset envelopes (`4 ms` RMS window positive diff, mean-normalized); searches `1 ms` grid across `[t0_approx - beat_s/2, t0_approx + beat_s/2]` maximizing `ok_n + osn_n + 0.10 * ob_n` across all `total_bars * 4` beats.
- **Stage B (Discrete Beat-1 Selection `k ∈ [-2, +2]`):** Builds exact 50 Hz (`hop=960`) `chroma_cqt` (`fmin=C2`) on isolated `(guitar + other + bass)` and correlates against the ground-truth multi-section chord template:
  `total_sc = cc50 + 0.012 * backbeat_ratio + 0.004 * kick_ratio - 0.001 * |t - approx_t0|`
  where `backbeat = max(0.5*(s2 + s4), s3)` handles standard B2/B4, half-time B3 ballads at *any* tempo (including 83–98 BPM!), and gospel B4 grooves without letting drum heuristics jump 1 beat off chord changes.
- **Observed Performance:** Across `batch25` + `batch50` (`81` tracks), `cc50 = 0.576 – 0.846`, zero `[LOW_CC50]` flags.
- **Seamless Loop Slicing (`slice_seamless_loop`):** Slices exact `round(n_bars * bar_sec * 48000)` samples and folds `20 ms` (`960` samples) of trailing post-loop audio into the first `20 ms` via equal-power `sin/cos` crossfade (`tail-wrap`), preventing loop clicks without cutting reverb/strum decay.

### 2.3 Observed Edge Cases Caught During Batch & Hit-List Audits
1. **Slow Ballad Sub-Beat Ambiguity (`W0qArI8BVA0` @ 70 BPM, `0ScKDTjylT8` @ 76 BPM):** When Stage A weighted bass/guitar too heavily (`0.4*ob + 0.25*og`), slow pushed anticipations pulled the comb `~200 ms` (`1/4` beat) off drum transients; even after tightening Stage A to `ok + osn + 0.10*ob`, `W0qArI8BVA0` still shifted `-594 ms` (`cc50=0.697` vs continuous 50 Hz peak `0.728` at `-300 ms`) because a loud snare/crash peak sat at `-594 ms`.
2. **Keys-Only Backing Tracks (`lXni41dHyz8`, `wRNzsTGz_YU_groove`):** `guitar.wav` is effectively silent (`-88` to `-121 dBFS`) while `other.wav` carries Rhodes/B3 (`-19.6` to `-27.5 dBFS`). Handled via `defaultStemMix = "guitar_plus_keys"`, though `guitar_only` mix mode in UI would go silent if clicked by the user.
3. **Non-OCR Hit-List Decoding (`Z58ChcSz4IQ`, `hlwBc6l3Q_I`, `wRNzsTGz_YU`):** Isolated `bass.wav` beat-by-beat chroma proved far more reliable than full-mix chroma for uncovering pushed `1 + 3` chord rhythms (*Slow Dancing*) and spotting 1-bar transition drum fills (*Meditation*) — not yet generalized into an automated CLI script.

---

## 3. Real-Time PCM Looper, Dual-Bus & Live Time-Stretch (`practice-studio/studio-harmonic/realloops/`)

| Component | Lines | Responsibility & Key Parameters |
| --- | ---: | --- |
| `WavSectionLooperEngine.java` | 1,698 | Primary audio pump (`CHUNK_FRAMES=512` / `10.67 ms`, `BUFFER_FRAMES=2048` / `42.7 ms`), live stem mix with `10 ms` linear ramps, Beat-1 queued section switches (`10 ms` xfade), immediate cuts (`15 ms` xfade), Beat-1 BPM swaps (`20 ms` equal-power xfade), `PlayEpoch` deque mapping `audibleFramePosition()` to 60 Hz `BeatTickEvent`/`ChordChangedEvent`. |
| `MonitorBusPumper.java` | 510 | Clock-isolated secondary Room Monitor daemon (`studio-wav-monitor`) fed by non-blocking bounded ring buffer (`RING_CAPACITY=8192` / `170 ms`), independent `-48..0 dB` gain + `Ghost Mute` (`10 ms` ramps), drift clamp (`DRIFT_HIGH_WATER=4096` / `85 ms` → drops to `DRIFT_TARGET=1024` / `21 ms`), same-device doubling guard. |
| `PaddedWrapStretcher.java` | 174 | Wraps loop with `[last 1.0s \| loop \| first 1.0s]` (`N + 96,000` frames) before stretching at `nativeBpm / targetBpm` so Rubber Band / `atempo` analysis windows never see boundary silence, extracts interior `targetFrames`, applies `20 ms` equal-power tail-wrap crossfade, asserts exact `guitar == other == targetFrames*2`. |
| `LoopStretchManager.java` | 233 | Background CPU worker + LRU cache keyed by `(trackId, sectionId, quantizedBpm)`; prioritizes active section then pre-stretches sibling sections so queuing Section B lands already stretched; clamps `±15%`. |
| `RubberBandTimeStretcher.java` / `FfmpegAtempoStretcher.java` | 168 / 157 | Plug-in `LoopTimeStretcher` backends (Rubber Band R3 primary via `brew install rubberband`, automatic `ffmpeg atempo` fallback; `0%` Metal GPU). |
| `RealLoopsTempoConductor.java` | 510 | Implements `Locked`, `Type-II Wander` (`±1–2 BPM` every `4–8 bars` within `±5%`, pre-rendering `2–3 bars` ahead, paused by `Groove Lock`), `Follow Peak` (`-5%` quiet → `+6%` peak), and `Match Prompt` (octave-aware match to Prompt Roulette BPM). |

---

## 4. New Experimental Direction — Per-Section Guitar-Free Band Prompts (`accomp_prompt_10s.wav`)

For all 5 custom hit-list bundles (`-fmrxy7VxEI`, `Z58ChcSz4IQ`, `hlwBc6l3Q_I`, `wRNzsTGz_YU_groove`, `wRNzsTGz_YU_vamp`), we emitted a **10.000 s guitar-free accompaniment prompt** (`drums + bass + other`, zero guitar, zero vocals, `48 kHz / 2-ch / PCM_16`, ~`1.9 MB/section`, tile-looped seamlessly if `< 10s`, cropped from Beat 1 if `> 10s`) straight from the already-demixed stems at zero extra GPU cost.

**Hypothesis:** Feeding a section's own `accomp_prompt_10s.wav` into Hello A2A's MusicCoCa style slot when loading/switching sections (`A → B → C`) gives our Goose/Spafford LoRAs the **exact drum pocket, percussion (e.g., *Elizabeth Reed* congas/cowbell + B3), tempo feel, and Verse→Chorus energy jump** of that track — while still generating live reacting Goose/Spafford improvisation (and allowing instant escape to Prompt Roulette / Type-II Glide whenever the player wants to leave the song's feel behind).

---

## 5. Specific Questions for Fable to Critique

### Q1. Beat-1 Locking Edge Cases & Non-OCR Generalization
1. In `snap_beat1_joint`, Stage A runs a quarter-note comb over `[-beat_s/2, +beat_s/2]` *before* Stage B checks 50 Hz chroma, which allowed a single loud off-beat snare/crash to pull `W0qArI8BVA0` `-594 ms` away from the continuous chroma peak (`-300 ms`). Should we invert the order (continuous 50 Hz chroma coarse lock → narrow `±120 ms` drum transient refinement), or does CQT's symmetric low-frequency window + guitar anticipations make drum-first strictly superior? How should we handle tempo drift (`±0.2–0.5%` on live tracks like *Elizabeth Reed*) across 8–16 bar loops?
2. For generalizing our non-OCR hit-list workflow (`scripts/fetch_jam_track.py` → Real Loop): given an unordered chord set or static chord chart with no timestamps, what is the cleanest, lowest-failure-rate beat-synchronous Viterbi/HMM design combining isolated `bass.wav` root likelihood + `guitar + other` chroma + bar-boundary transition priors? Is `6/8` & `12/8` support (*Stormy Monday*, *Whipping Post*, ~15 skipped Elevated tracks) worth adding to `track.json` (`beatsPerBar: 6` or `12`), or will MRT3 fine-tunes trained 99% on 4/4 fight triplet meters?

### Q2. Live Time-Stretching (`PaddedWrapStretcher`) & SpectroStream Artifacts
1. We currently use `ffmpeg atempo` (WSOLA) as fallback until the user installs `rubberband` (R3 phase vocoder). When stretched `±10–15%` and fed into **Hello A2A's frozen 25 Hz SpectroStream encoder**, how do `atempo` (time-domain splice jitter / flamming on guitar strums) vs. `Rubber Band R3` (subtle phase dispersion on sustained Rhodes/B3 pads) affect MRT3's rhythmic lock and tone? Should we tighten the default clamp from `±15%` to `±8–10%` when `atempo` is active?
2. In `PaddedWrapStretcher`, is a `1.0 s` pre/post wrap pad sufficient for slow `60–70 BPM` ballads with long reverb tails, and does our `20 ms` equal-power tail-wrap crossfade introduce noticeable comb filtering on sustained synth/B3 organ chords (e.g., *Elizabeth Reed*, *Wicked Game*)?

### Q3. Dual-Bus Clock Drift & `WavSectionLooperEngine` Concurrency Audit
1. `MonitorBusPumper` bridges two independent CoreAudio devices (`BlackHole 2ch` primary vs. `MacBook Pro Speakers` / `FM9` monitor) using an `8192`-frame ring buffer that drops down to `1024` frames whenever drift hits `4096` frames (`85 ms`). That hard sample drop could cause an audible tick in the room monitor every few minutes (and introduces up to `64 ms` variable latency skew between the player's room monitor and what Hello A2A hears!). Should we replace the step-drop with subtle fractional resampling (e.g., linear/cubic 0.05% adaptive drift-tracking ASRC) or is an explicit macOS Aggregate/Multi-Output device strictly better for zero-drift dual-bus monitoring?
2. `WavSectionLooperEngine.java` has grown to **`1,698` lines** handling buffer decoding/swaps, live mix ramping, crossfading, `PlayEpoch` audible-frame tracking, Beat-1 queueing, and stretch coordination. What are the highest-risk race conditions (e.g., `PlayEpoch` desync across a Beat-1 BPM swap coinciding with a queued section switch or `nudgePlayheadBeats`) and the cleanest 2–3 sub-components to split out?

### Q4. Per-Section `accomp_prompt_10s.wav` vs. Band Identity & Input Mix Balance
1. Feeding a YouTube backing track's own `drums + bass + other` prompt (`accomp_prompt_10s.wav`) into a Goose or Spafford LoRA creates an out-of-distribution MusicCoCa style token (synthesized/session backing drums & horns rather than Cotter/Tkachyk soundboard drums). From MRT3's `depth_decoder`-only LoRA mechanics, will this cleanly steer **tempo/groove/arrangement density** while keeping Goose/Spafford drum/keys timbre — or will OOD style tokens pull the model toward Stock-like generic tone or induce quiet-passage instability?
2. When mixing live Fractal guitar + tucked Real Loop (`guitar + other`) into Hello A2A's single stereo input, what is the theoretical sweet spot for the **Real Loop-to-Live-Guitar level ratio** going *into* A2A (separate from the room monitor fader!) so chords lock harmony without drowning out the player's live picking dynamics and double-stop accents?
3. **Zero-Training Artist Style Banks:** If we demix 5–10 classic Allman Brothers live jams (*At Fillmore East* / Beacon era) into `drums + bass + other` (twin drummers + melodic bass + Hammond B3) and index them into a mini Prompt Roulette DB (zero LoRA training), what should we watch out for (e.g., vintage 1971 analog hiss/bleed shifting MusicCoCa tokens vs. modern soundboards)?
