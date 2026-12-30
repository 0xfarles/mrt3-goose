# Research Possibilities — mrt3-goose

> [!NOTE]
> **Brainstorm Board Only — Not Settled Truth or Active Instructions.**
> Everything below is an exploratory hypothesis, architectural hunch, or potential experiment to investigate. Do **not** treat items here as verified recipes or mandatory rules. Promote an idea into `AGENTS.md`, configs, or production pipelines only after controlled empirical testing and ear-audits.

*Status tags:* `[Idea]` · `[Ready to Test]` · `[Testing]` · `[Promoted]` · `[Parked]` · `[Disproved]`  
*Last updated: 2026-12-29 (Experiment 1 PASSED: `s0400` statistically beats Stock on onset lock with 0/20 drones & identical tone; Zero-Bleed Chord-Bed / ChordPulse harmonic-anchor probe PASSED; live `Auto` role, Cruise-Control send gating & mid-jam prompt randomization logged)*

---

## Prerequisite Measurement Repairs (Before Judging Any Bet)

1. **Real MLX Seeds (`state_62` uint32 `(1, 2)` PRNG key):** Overwrite the sampler key tensor inside `_initial_state` with `mx.random.key(seed)` (and `mx.stack([mx.random.key(seed + i) ...])` for batch-2); assert two seeds diverge and one seed repeats bit-for-bit. Measure 4-seed SD on the 8 Part 1 clips.
2. **24-Clip Paired Manifest + Bootstrap CIs:** Sample 24 held-out 45s clips (max 2/track across 15 tracks), save per-clip/per-seed metrics, and report paired deltas with track-level bootstrap 95% CIs (fixing `onset_wins` interpretation).
3. **Change-Response Metrics (`score_switch_response` + Common-Seed Divergence + `t80_sec`):** Port guitar A→B cross-key splices (`20s` of `45s`), post-splice onset preference, common-seed coarse-token divergence (`1s / 2s`), and seconds to 80% of steady prompt lift (`t80_sec`).
4. **Training Housekeeping (Before Any Future GPU Run):** Fix `val_loss` / `lora_best` selection from `(1.4, 0.6, 3.6)` → `(0, 0, 0)` (`train/dataset.py:706-715`, called from `train/loop.py:307`), update stale dataclass defaults in `config.py`, and run `diag_position_bands.py` on `Stage A+ r=64`.

---

## Top 3 Zero-Training Frontier Bets (Completed on Local M5, `$0` Cloud — see `FRONTIER_BETS_RESULTS.md` & `HANDOFF_REVIEW.md`)

- **`[Promoted — Curated & Gain-Scaled Ladders]` Bet 1 — Goose Prompt Ladder, Level Control & Live Switching / Glide:**
  - *Mechanism:* Training slices are flat (`5` of `102` ≥6 dB source builds sit wholly inside a slice; 34% of rising minutes survive inside 40s windows), while training refreshed MusicCoCa style every 5s from the guitar-free band mix, and Hello A2A holds the prompt frozen.
  - *Bet 1 A1–A5 final results (`bet1_report.json`, 320 renders, real `state_62` seeds):*
    - **A3 Level-vs-Content Control (Calibrated):** Scaling one peak prompt (`Feel It Now`) down `-12 / -6 / 0 dB` lifts `-12 → 0 dB` in `8/8` renders (`+3.81 dB` RMS / `+7.94 dB` mid / `1.85×` onset rate, `0%` dropouts), though the `-6 dB` middle rung ordered between them in `4/8` renders (verified two-position switch so far; level sweep not yet run on Stock). Gain-matched pairs (`-18.0 dBFS`) independently lift `+3.26 dB` RMS / `+1.43/s` onsets (`4/4` clips) from content alone.
    - **A1 + A2 (Curation Gate Caveat):** All 3 train-pool same-jam pairs cleared `> +3.0 dB` (`12/12` clip wins: *Feel It Now* `+4.07` vs Stock `+0.87`, *Red Bird* `+3.21`, *This Old Sea* `+3.12`). Held-out *Madhuvan* lifted `+1.77 dB`, while held-out *Factory Fiction* inverted (`-1.62 dB`, failing automated `3 dB` & 4-rung gates) due to `6.9%` >4 kHz cymbal wash in its auto-picked quiet window.
    - **A5 Switch Speed (`Coherence 100%`):** *LTW ↔ Red Bird* reached `t80` in `4.4s` build / `7.0s` release (`11–12/16` reached); *Feel It Now* took `17.7s / 14.0s` (`8/16` reached; lower Coherence untested).
  - *Next check:* Verify exported glide stones order monotonically in level; consider bumping `GlideConfig` default period (`60s → 120s`) to match 8–18s response lag.

- **`[Promoted — Matched Input 1.2 Parity Confirmed on Stems; Dry DI Pending]` Bet 2 — Input Recalibration (`45–60%`) + Seeded 24-Clip & Switch Audit:**
  - *Final results (`bet2_report.json`, 672 renders across 24 clips / 15 tracks × 4 real seeds + 12 cross-key splice pairs, incl. matched `Stock_in12`):*
    - **Matched `Input 1.2` (`StageAPlus_in12` vs `Stock_in12`, 96 renders each):** Warm onset **`+0.1342` vs `+0.1401`** (**`-0.0058`, `t=-0.78`, exact `12/24` tie, CI `[-0.0221, +0.0085]`**!), `post_onset_b_minus_a` **`+0.0941` vs `+0.1025`** (`-0.0085`, `t=-0.74`, `6/12`), identical **`1/96` drone flags**. Input knob lift on Stage A+ (`+0.0132`, `t=+2.76`, `19/24`) matches/exceeds Stock (`+0.0104`, `t=+1.74`, `17/24`).
    - **Remaining tiny differences at matched `1.2`:** Harmonic `switch_gain` (`0.2314` vs `0.2622`, `-0.0308`, `t=-1.78`, `4/12`, CI `[-0.064, +0.0001]`) and `div_2s` (`0.6333` vs `0.7158`, `t=-4.00`, `1/12`, no audible counterpart) — clean falsifiable targets for our Cotter 2026 **`--no-dropout`** arm!
    - **8-of-8 Drone Ear Audit (`FRONTIER_BETS_RESULTS.md` §5A):** 5/8 flags (`2/2` Stock, `3/3` `in06`) were clean false positives on quiet breaks/fades; all 3 real audible faults (`1/96` `in12`, `1/48` `in09`, `1/48` `in20`) occurred exclusively on `butter_rum`'s sudden quiet drop at `Input >= 0.9`.
    - **Remaining control:** `--dry-dir` with user's 8 dry Fractal DI takes.

- **`[Parked — Closed: Working Diagnostic Only]` Bet 3 — Guitar-Only Batch-2 Logit Guidance:**
  - *Closed after `HANDOFF_REVIEW.md`:* Stage 1 (`knobs 0/0/0`) proved guitar conditioning can be amplified, **but** against `Input 1.2` + defaults (`+0.168` on those 8 clips), `s10` trails, `s15` ties (`t = -0.07`), blind multimodal ear audit tied `4–4` (note: `3/3` calibration tested gross faults only), and `in20 − in12` (`+0.003, t=+0.42`) shows extra guitar weight has stopped paying on this metric. **Skip Stage 2**; reopen *only* on switch pairs if dry DI takes show a gap `Input ≥ 0.9` cannot close.

---

## Gated Training & Data Bets (Only If Bets 1–3 Route Here)

- **`[Promoted — Pure Cotter '26 & Combined Models Shipped; Multi-Seed drop0/drop1 Check Optional]` Pure 4-Piece Cotter 2026 & Combined Ben+Cotter Adapters:**
  - *Pure 4-Piece Cotter 2026 (`156` green shards, `7.03` clean hrs, 46 curated 48 kHz tracks, zero Jeff percussion, locked 5-track holdout with zero Stage A overlap):*
    - **Cloud `fp32` Shootout:** `drop1_s2400` (`plain0` CE `3.9602`, `-0.4125` vs base `4.3727`, `g_shuf=+0.0847`) and `drop0_s2400` (`plain0` CE `3.9595`, `-0.4132`, `g_shuf=+0.0847`, identical `0:50..500:1000` position-band `sqKL` `71–76%` & `lgRMS` `78–80%`) were virtually identical in teacher-forced `fp32` (ruling out frozen-trunk dropout as the cause of teacher-forced ~20% audio-KL damping; `--no-dropout` trains ~3.5% faster at `0.507` vs `0.525 s/step`).
    - **Arm 3 (`combined_ben_cotter26_r64_s3200`, `--no-dropout`, ~12 clean hrs):** `plain0` CE `4.0267` (`-0.4117` vs base `4.4384`; Ben `HA=4.0647` `-0.4060`, Cotter `HB=4.0026` `-0.4174`), `plain0 g_shuf=+0.0613` (`92.6%` base), `guided g_shuf=+0.0914`.
    - **Local 7-Arm MLX Benchmark (`data/eval/mlx_bench_cotter2026/cotter2026_bench_report.json`, 10 held-out Cotter '26 clips × seed 42, Cotter `Big Modern!` groove prompt):**
      - **Era & Style Lock (bulletproof):** `Cotter26_drop0_in12` hit `cos_real=0.4897` (`+0.1749` vs `Stock_in12`, `t=+5.00`, `9/10`, CI `[+0.116, +0.259]`), highest Cotter centroid cosine (`0.6520` vs `StageAPlus 0.5881` and `Stock 0.3961`), highest Cotter−Ben era contrast (`+0.3050` vs `StageAPlus +0.2356`), and exact 4-piece spectral balance (`87.6/10.6/1.8%` vs real Cotter '26 `87.9/9.7/2.4%`, while `Combined_in12` sits cleanly between eras at `83.6/14.8/1.6%` and `cos_real=0.4850`, `10/10` vs Stock).
      - **Following & Health:** `Cotter26_drop0_in06` (`warm=+0.1037`, `0/10` flags), `Cotter26_drop0_in12` (`warm=+0.0973`, level with `Stock_in12 +0.1015`, `t=-0.26`, `0/10` flags), and `Combined_in12` (`warm=+0.1158`, `1/10` `run>=18` flag) all achieved warm onset parity with Stock while `0–15s` cold lock trailed slightly (`+0.053–0.060` vs Stock `+0.083`).
      - **Open 1-seed curiosity (`drop0` vs `drop1` in free-running MLX):** At `Input 0.6`, `Cotter26_drop0_in06` beat `Cotter26_drop1_in06` by `+0.0586` warm onset (`t=+2.71`, `8/10`, CI `[+0.015, +0.102]`, `0` vs `1` flag) despite identical teacher-forced `fp32` metrics—treat as a 1-seed signal until confirmed with 2–4 seeds.
  - *Still queued (separate):* Build-loss attribution on Stage A stems (`-30 dBFS` vocal mask vs. whole-slice bleed gate vs. 60s floor) and live Improved Mirror trial with `MRT_LOG_STEP_STATS=1`.

- **`[Idea]` Depth-Only LoRA Under Stochastic DAD (`dad_alpha = 0.95 / 0.90`, Gated on Bets 2 + 3):**
  - *Scope update:* Prior failed `dad < 1.0` runs were temporal adapters with 15% corruption or silent-keys shards; a clean depth-only DAD arm was never tested (needs explicit user exception to `AGENTS.md`). Run zero-cost archive pre-check first (`diag_position_bands.json` optimal-response formula at `0.96` vs `1.0`); if positive, test 3 × 13-min arms (`0.95`, `0.90`, control `1.0`), all evaluated at `1.0`. Include `--no-dropout` control on frozen trunk.

- **`[Parked — Superseded by Free s0400 Checkpoint]` Conditioning-Delta KL Anchor (Audio Knob `γ = 0.75`):**
  - *Outcome of Experiment 1 (`cotter2026_exp1_s400_2seed_report.json`):* `s0400` beat `s2400` AND beat `Stock` on onset lock while losing only **`-0.0022` Cotter centroid cosine** (`0.6372` vs `0.6394`, way inside Fable's `0.03` threshold) — directly hitting Fable's **"ship `s0400` for free; no `3×`-slower anchor training needed"** branch. Reopen only if live ear-tests find `s0400` lacking tone vs `s2400`.

- **`[Promoted — Free High-Lock Winner Across Both Bands!]` Early-Checkpoint `s0400` (`drop0` Step 400 vs `s2400`):**
  - *2-seed Cotter 2026 MLX Benchmark (`seeds 42 & 1337`, 20 renders/arm):* `Cotter26_drop0_s0400_in12` is our **first fine-tuned model to statistically beat Stock on onset lock** — `warm=+0.1157` (`+0.0267` vs `Stock_in12`, `t=+2.28`, `8/10`, CI `[+0.0014, +0.0584]`), `full=+0.0984` (`+0.0171` vs Stock, `t=+2.09`, `9/10`, CI `[+0.0113, +0.0211]`), `cold=+0.0736` (100% parity with Stock `+0.0721`; **`+0.0224`** over `s2400`, `t=+2.35`, `9/10`, CI `[+0.0028, +0.0412]`), **`0/20` drones**, and identical Cotter centroid cosine (`0.6372` vs `s2400` `0.6394`).
  - *Zero-bleed synthetic chord-bed replication across BOTH bands (`synth_chord_probe_report.json`):* `Cotter s0400` (`+0.530` onset lock vs `s2400` `+0.397`) and `Spafford s0400` (`+0.494` vs `s2400` `+0.425`) both jump straight to `92–99%` of Stock's zero-bleed lock (`+0.537`). Both `mrt3_goose_cotter26_r64_drop0_s0400_b8` and `mrt3_spafford26_depth_r64_drop0_s0400_b8` are exported to Hello A2A.

- **`[Promoted — Validated Prototype!]` Sidechain Ghost Chord Bed + Bar-Quantized Footswitch Section Switcher (`synth_chord_probe_report.json`):**
  - *Concept:* Mix a clean, drum-free/bass-free rhythm chord bed (e.g., ChordPulse or Ableton Session View with drums & bass muted, muted from the player's headphones) alongside live lead guitar into Hello A2A's input to eliminate single-note harmonic ambiguity.
  - *Zero-bleed 8-bit MLX verification (3 synthetic electric-guitar beds + separated real D-minor keys from *Before The Dawn*):*
    - **Abrupt tritone key modulation (`E Dorian → Bb Major` at 18.0s):** All fine-tunes pivoted on beat 1 (`< 0.5s`), capturing **`75–85%`** of the guitar's own pitch-class shift (`Cotter s2400 +1.838`, `Stock +1.814`, `Spafford s2400 +1.712`, `Spafford s0400 +1.708`, `Cotter s0400 +1.622` vs guitar ceiling `+2.167`).
    - **Zero-bleed rhythmic lock:** `Cotter s0400 +0.530` / `Spafford s0400 +0.494` (no stage drum bleed anywhere).
    - **Guitar-driven dynamic lift at a fixed style prompt (sparse arpeggios → funk comp → driving strums):** **`+4.48 dB`** (`Spafford s2400`), **`+3.99 dB`** (`Spafford s0400`), **`+3.89 dB`** (`Cotter s0400`) vs Stock `+3.42 dB` — disproving the teacher-forced `< 1 dB` dynamic-cue prediction in free-running play!
    - **Soloed AI band ear-audit (*Before The Dawn* D-minor isolated chords):** Both `Cotter s0400` and `Spafford s2400` invented distinct, organic live jam arrangements (moving bass walking `Dm → Bb → C`, live kit grooves, spacious keys leaving a wide center lane for live lead guitar).
  - *Next evolution — Bar-Quantized Footswitch Section Switcher:* Define 3–4 harmonic sections per song/jam (e.g., *Verse/Dark Groove → Tension Build → Bliss Peak → Space Reset*). Mid-solo, a MIDI footswitch queues the next section to switch seamlessly on the **exact downbeat boundary of the next loop pass**, optionally firing a synchronized **Prompt Ladder rung jump** over `MRT3 Live Console`'s `TriggerTarget` / `:62422` bridge so harmony, rhythm, and dynamics shift together on beat 1 while the guitarist stays on single-note lead. Prototype zero-code first via ChordPulse / Ableton Session View + BlackHole/loopback; optionally build natively into `com.mrt3:mrt-core` later.

- **`[Ready to Test]` Hello A2A `Auto` Role (`target_role = -1`) & Lower `Role` CFG (`1.0–1.5`) for Organic Arrangement Drop-Ins:**
  - *Mechanism (`HelloA2aController.mm:128, 959`):* Selecting `Auto` sets `target_role = -1` (`ROLE_MASK_TOKEN`), which our adapters were explicitly trained on (`role_mask_prob: 0.10`) exclusively across the 7 guitar-free / vocal-free accompaniment subsets (`bass`, `drums`, `other` and their combinations).
  - *Hypothesis:* Whereas `Bass+Drums+Other` at `Role = 3.6` forces all 3 stems to play continuously, `Auto` (with `Auto-Increment` OFF) or lower `Role` (`1.0–1.5`) should let the rhythm section naturally strip back to bass+drums or drums+keys during breakdowns and re-enter on peaks without hallucinating vocals or guitar. Needs live Fractal playtest to verify zero unwanted solo-instrument stalls.

- **`[Ready to Test]` Live Dual-Input Steering & Guitar-Send "Cruise Control" Gating Over Ghost Chord Bed:**
  - *Hypothesis:* Mixing live Fractal guitar (`+6–9 dB` over a quiet, drum-free/bass-free Ghost Chord Bed) lets double-stops, rhythmic chops, and dynamics actively pull the band's accents and swells on top of the chord bed's harmonic grid. Conversely, mapping a Fractal Output 2 / USB footswitch to mute *only* the guitar send into Hello A2A ("Cruise Control") while keeping the Ghost Chord Bed steady lets the player solo freely/chromatically or drop to quiet sustained notes without pulling the drummer off-grid or risking quiet-drop drones. Measure optimal lead-to-bed dB ratio empirically on live rig.

- **`[Idea]` Mid-Jam Orthogonal Prompt Randomization & Song-Mapped Chord-Bed Pairing:**
  - *Hypothesis:* Because the Ghost Chord Bed governs harmony/tempo/bar-grid (`< 0.5s` lock) while `Accomp Only` prompts govern band timbre/groove texture (`4–10s` swell), (a) 1-tap mid-jam prompt randomization (Same-Song / Checked Pool / Full Wildcard via pre-encoded `a2a_presets/*.json`) should shift sonic flavor smoothly without breaking harmonic lock, and (b) mapping ChordPulse progressions directly to the exact jam vehicle of the currently loaded song/ladder should yield the highest stylistic coherence.

- **`[Promoted — Live-Verified!]` Demixed Real-Audio Section Looper + Dual-Bus Low-Monitor Mix + Live BPM Time-Stretch / Type-II BPM Wander:**
  - *POC (`data/eval/elevated_poc/yFio_dOM1d4/demo.html`, `elevated_poc_report.json`):* Demixed `yFio_dOM1d4.mkv` (*Deep Gliding Groove in B*, B Ionian, `115.0 BPM`) via `mrt3-demix --profile standard --device mps` (`RTF 1.03x`). Isolated `guitar.wav` (`-22.0 dBFS`, studio-clean shimmering arpeggios, zero drum/bass smear) and `guitar + other` (`-25.5 dBFS` lush Rhodes/pad) both passed ear-audit with an invisible `20 ms` tail-wrap crossfade across Beat-1 kick-snapped seams (`0.1 ms` drift over 32 bars). Expanded to **7 verified tracks (`14` sections)** in `data/real_loops/` across Blues, Mixolydian, Lydian, Aeolian, and Ionian (`74–136 BPM`).
  - *8-bit MLX Ear-Audit & Live Jam Verification:*
    - **`guitar + keys` (A → B pivot @ 16.7s):** Onset lock jumped ~50% across all 3 fine-tunes, crushing Stock (`+0.178`): **`Spafford s0400 +0.314`**, **`Cotter s0400 +0.306`** (`full +0.315`), **`Spafford s2400 +0.292`** (highest chroma similarity `0.452`).
    - *Live Playtest Insight:* Sounds best with the WAV loop **tucked lower in the room monitor** (or faded to Ghost Anchor) while **A2A Send stays steady**, letting MRT3's freshly generated drums/bass/keys dominate the speakers with full harmonic/rhythmic lock.
  - *Next (`[Ready to Prototype]`):* **Background-Thread Live BPM Stretch & `Type-II BPM Wander`** — stretch `guitar` + `other` in memory with pitch-locked Rubber Band R3 (`~0.6–1.5 s` on 1 M5 CPU core, `0%` GPU, transparent within `±12–15%`) and swap cleanly on Beat 1 of the next bar (`15 ms` equal-power xfade), keeping on-screen chords 100% locked. Enables **`Type-II Wander`** (organic `±1–2 BPM` drift every `4–8 bars` within `±5%`, paused by `Groove Lock`), **`Follow Peak`** (`-5%` quiet → `+6%` peak coupled to Prompt Glide energy), and **`Match Prompt BPM`** against Prompt Roulette windows.

- **`[Ready to Test]` Per-Section Band Audio Prompts for Real Loops (`accomp_prompt_10s.wav` Auto-Push on Section Switch):**
  - *Concept:* Because every Real Loops track is already demixed into aligned 48 kHz `drums`, `bass`, `guitar`, and `other` stems at the exact Beat-1 section timestamps, emit a seamless **10.0s** `accomp_prompt_10s.wav` (`drums + bass + other` — guitar-free to prevent MusicCoCa guitar hallucination, proven in `PROMPT_ROULETTE_REVIEW.md` D1; optionally also `full_prompt_10s.wav` for A/B) per section inside `data/real_loops/<id>/` (~1.9 MB/section; tile-looped seamlessly if section `< 10s`, bar-aligned 10s crop if `> 10s`) and optionally pre-encode its MusicCoCa JSON preset (`a2a_preset_k4.json`).
  - *Live Jam Payoff:* With an optional **`[✓] Section Audio Prompt`** toggle in Practice Studio, switching `A → B → C` (or loading a track like *Elizabeth Reed*, *Slow Dancing*, or *Cory Wong — Meditation*) automatically feeds that exact section's real band groove, percussion, bass pocket, and dynamic intensity straight into Hello A2A's style slot (with optional SLERP morph) while your fine-tuned Goose/Spafford model still generates the live reacting band — and you can break out into Type-II territory anytime by hitting Prompt Roulette or the Type-II Glide LFO.

- **`[Idea]` Constrained Chord-Set Real Loops Aligner & Artist-Specific Zero-Training Audio Prompt Banks (e.g., Allman Brothers):**
  - *Chord-Set Alignment:* Given only an audio file + static slide/description chords (`scripts/fetch_jam_track.py`), beat-synchronous Viterbi + 50 Hz chord-template chroma alignment on demixed `bass + guitar + other` locates Verse/Chorus/Solo Vamp sections and dynamic builds automatically without scrolling OCR timestamps.
  - *Zero-Training Style Banks:* Demixing classic live jam recordings (e.g., Allman Brothers *At Fillmore East* / Beacon era) into guitar-free `drums + bass + other` (twin drummers + melodic bass + Hammond B3) creates instant Prompt Roulette style banks to steer existing Goose/Spafford/Base models into that exact pocket with zero LoRA training.

- **`[Promoted — Built & Tested!]` Smooth Mode Transitions (`Smooth switch`, ON by default) & Live MusicCoCa SLERP Prompt Morphing:**
  - *Knob & LFO Morphing (`KnobGlideEngine`, `GlideEngine`):* Optional `Smooth switch` (`6 s` default cosine ease-in-out) eliminates abrupt jumps when switching LFO shapes/bounds, `From`/`To` endpoints, clicking `REALTIME KNOB PROFILES`, toggling `Groove Lock`, or clicking ladder rungs (`glide_*` stepping-stone walks).
  - *Live Audio-Prompt Morphing (`src/mrt3_goose/prompts/server.py` + `MrtConsolePanel`):* Prompt Roulette caches the live 768-d MusicCoCa embedding and steps up to 6 unique `k=4` SLERP stepping stones over `6 s` via hidden `glide_roulette_morph_a/b` slots on every explicit or `✦ Random` pick (exploiting `HelloA2aController.mm:1575` reading `<id>.json` fresh from disk!). Arbitrary saved preset clicks in `MrtConsolePanel` perform a smooth `Style Strength` dip (`1.4 → 0.35`) → quiet swap → bloom (`0.35 → 1.4`).

- **`[Ready to Test]` Realtime Knob Creativity Profiles & Dual-LFO Continuous Parameter Glide:**
  - *Mechanism (`HelloA2aController.mm:1099-1190`):* Every sampling/CFG/gain knob (`Temperature`, `Top-K`, `Coherence`/`dad_alpha`, `Input Strength`, `Input Gain dB`, `Style Strength`, `Style Depth k`, `Role Strength`, `Target Role`) is a lock-free atomic applied on the next 40 ms frame with zero KV reset and zero extra GPU ms at `batch = 1` (provided **Improved Mirror** stays OFF — 8-bit MLX already runs at `~30.4 ms / 40 ms`).
  - *Hypothesis:* Pairing discrete 1-click presets (`Tight Pocket`, `Live Default`, `Dynamic Jam`, `Type-II Space`, `Band Leads`, `Peak / Shred`) with a second **Creativity Glide LFO** (smooth float interpolation at ~2–4 Hz with quantized deadband, hysteresis on `Auto` role / `Style Depth k`, manual-slider hold/ease-back, polymetric period offset vs. the Prompt Ladder LFO, and Fractal expression-pedal `SET_ENERGY` control) lets the band continuously breathe between locked groove and exploratory Type-II improvisation without stepping artifacts. Needs live ear-check for optimal `Temp`/`Top-K` ceiling (`~1.18–1.22`) before SpectroStream texture degrades.

- **`[Ready to Test]` Guitar `Input gain` (`-6 / 0 / +6 dB`) as Primary Live Steering Lever (`SPAFFORD_FABLE_REVIEW.md` §3 Q1):**
  - *Finding:* Re-encoding held-out guitar at `±6 dB` moves fine-tune predictions by KL `0.034–0.041` (`2.5×` larger than the full `Input` CFG sweep `0.3 → 1.4` at `0.013–0.016`); `+6 dB` is likelihood-free (`+0.001 nats`) while `-6 dB` costs `0.019` nats in warm frames. Do **not** normalize or jitter guitar level in training; test free-running gain sweep (`-6 / 0 / +6 dB`, ±1 clamp) on Spafford holdouts and live Fractal rig.

- **`[Promoted — Diagnostic Insight]` Quiet-Guitar Mechanism Behind BASE `audKL` & `drop0` Calibration Win (`SPAFFORD_FABLE_REVIEW.md` §2.4 & §3 Q4):**
  - *Quiet-guitar `audKL`:* Across 54 shards, `corr(log(audKL_BASE), guitar_rms) = -0.69` (`0.071` below `-30 dBFS` vs `0.022` above `-20 dBFS`). Fine-tuning compresses BASE's over-reaction to quiet/resting guitar (`31%` kept below `-30 dBFS` vs `52%` above `-20 dBFS`), matching why all 3 historical drone faults occurred on quiet guitar drops at `Input ≥ 0.9`.
  - *`drop0` calibration:* On 31/31 held-out shards across Spafford + Cotter 2026 (`weight cosine = 0.996`), `drop0` beats `drop1` on `NLL − entropy` calibration by `~0.04` nats (`0.020–0.028` vs `0.058–0.070`). Default flipped to `dropout_enabled: false` in `configs/train_lora_default.yaml`; confirming 2nd MLX bench seed before writing into `AGENTS.md`.

- **`[Idea]` Dual-Band Pure-4-Piece Adapter (`Spafford + Cotter 2026`, `16.5` Clean Hrs):**
  - *Pre-check (`SPAFFORD_FABLE_REVIEW.md` §3 Q5):* Cross-band zero-shot transfer is **61–70%** (shared weight cosine `0.52` at step 400, `0.39` at step 2400). Cheap `~$1` A100 test (`4000` steps, `drop0`), evaluated with crossed-band prompts to watch for quiet-guitar level shortcutting. Will not improve knob responsiveness.

- **`[Idea]` Input-Robustness Training (Gated ONLY on Dry-Guitar-Only Deficit in Bet 2):**
  - *Hypothesis:* If Bet 2's deficit shows up exclusively on dry DI guitar (not demixed stems), train with input noise / coarser guitar RVQ dropout (as SingSong did, cutting isolated-input FAD `3.01 → 1.36`) — distinct from ruled-out *past-band-target* token dropout.

- **`[Idea]` Guidance-at-Deployment-Knobs Distillation Stage (Gated on Bet 3 Passing):**
  - *Hypothesis:* If Bet 3's batch-2 guitar-only guidance clearly wins blind, distill its guided logits into a short KL stage so the prebuilt batch-1 Hello A2A app gets the boost via the Input knob.

- **`[Idea]` Query-and-Key-Only Depth Adapter:**
  - *Mechanism:* At depth slot 0, attention has a single key, so restricting LoRA to attention `Q/K` leaves coarse RVQ level 0 mathematically identical to Stock while adapting levels 1–11. Check per-level response split first.

- **`[Idea]` Ground-Truth Demix Test & Keys-Ducking Relaxation + Role-Matched Solo Style:**
  - *Context:* `strict_clean_guitar` min-ensemble discarded energy accounts for ~4/5 of midrange keys ducking (`-0.41 dB/dB` vs guitar), and stage guitar carries 1–2 kHz drum bleed. Test on a synthetic ground-truth mix before any re-demix. Also consider role-matched style conditioning for solo-role training samples (currently all roles use full-band style).

- **`[Ready to Test]` MusicCoCa Resampler Skew, Live Prompt Gain Steering & Guitar-In-Prompt Test (`PROMPT_ROULETTE_REVIEW.md`):**
  - *Resampler skew (`D4`):* `soxr VHQ` 16 kHz (training shards) vs. `resampy` (`magenta_rt` default) gives cosine `0.980` (`8/24` first-4 token matches). Both Prompt Roulette and `export_a2a_presets.py` now match training (`soxr VHQ` 16 kHz) via shared `src/mrt3_goose/export/a2a_presets.py`; run a quick `a2a_file_to_file` ear check to see if the difference is audible.
  - *Live prompt gain steering (`D3`):* Whole-mix `-6 / -12 dB` shifts MusicCoCa (`cosine 0.977 / 0.914`) and reliably drives Bet 1's gain ladder; Prompt Roulette now exposes 1-click `-12 / -6 / 0 dB` Gain Ladder building from any demixed pocket.
  - *Guitar-containing prompts (`D1`):* Adding `guitar.flac` back shifts MusicCoCa almost as far as an unrelated window (`cosine 0.47` vs `0.40`). Ear-check whether guitar-containing prompts leak guitar texture into `other` on the fine-tune.

- **`[Parked]` Era-Specific Adapters (Moved to `[Ready to Test]` above with Build-Leg Recovery).**

---

## Archive — Parked & Disproved Ideas (Do Not Re-Explore Without New Evidence)

- **`[Disproved]` Coherence 80% (`dad_alpha = 0.96`) as a Following Fix / "2.4× Chroma" Claim:** Paired stats on 8 clips show zero onset-lock effect (`t = +0.40` full, `-0.38` warm), chroma `t = 1.50` (key detector), and teacher-forced matched-alpha ratio actually drops (`78.2% → 73.5%`). Keep Coherence 100% as reference; 80–90% is purely taste.
- **`[Disproved]` Shuffle-Margin / InfoNCE Guitar-Contrastive Loss:** Ill-posed on demixed stems — cheapest signal separating real vs. shuffled guitar is 1–2 kHz drum bleed and keys ducking, so contrastive loss would reward reading artifacts.
- **`[Disproved]` Cross-Attention-Only Temporal LoRA Under Plain CE:** Plain CE likelihood gives the temporal decoder no reason to read guitar (optimal response is ~0.36–0.57× Stock), and temporal adapters cost ~2× guitar dependence per nat.
- **`[Disproved]` Loss Weighting to Keep Coarse RVQ Levels at Stock:** Depth weights are shared across all 12 levels (zero weight doesn't hold a level at stock), and 42.6% of tone gain sits in levels 0–3 (`0.95` nats at level 0 alone).
- **`[Disproved]` Treating Softer Transients / Darker Balance as a Model Defect:** Stage A+ matches real Goose stems (`14.9` vs `14.4 dB` >2kHz contrast, `1.07` vs `1.10 ms` rise, `84.7%` vs `83.4%` <250 Hz); Stock (`29.8 dB`) is the outlier. Taste adjustment via peak prompts or playback EQ tilt.
- **`[Disproved]` Learned Guitar-to-Style Mapper / Loudness-Based Dynamics Targets / Slice-Coupling Curation:** Learned mapper reproduces flat data; loudness targets reward keys ducking; slice coupling split-half reliability is `~0.1`.
- **`[Disproved]` Wide Positive CFG Knob Randomization, Past-Decoder Token Dropout (`0.15`), Pitch-Shift Augmentation, High Style-Masking / Frozen-Style Alone, Intruder-Dimension Damping / DoRA / L2-SP / Fisher Penalties, RL with Agreement Rewards, Activation Steering:** All closed by prior ablations or deep research evidence.
- **`[Parked]` More Bulk Hours by the Same Recipe / Temporal FFN Adapter (`c00`) / Elevated Jam Tracks Training:** Stage A+ made the data pool flatter (`2.8%` vs `7.0%` ≥3 dB windows); keep parked.
