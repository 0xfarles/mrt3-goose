# AGENTS.md — mrt3-goose

## 1. Mission & System Overview
Build an end-to-end pipeline to fine-tune **Magenta RealTime 3 (MRT3)** (`mrt3_base.safetensors`, 2.3B params) on demixed, lossless live Goose soundboard FLACs so it acts as a responsive, real-time jam-band rhythm section (`bass`, `drums`, `other`/keys) reacting to live electric guitar input in **Hello A2A** on Apple Silicon.

### Compute Split
* **Local Machine (`<repo-root>`):** macOS Apple Silicon (MacBook Pro M5, 24 GB unified memory). Used for code development, 1-show demix prototyping, bleed QA & HTML ear-audit review, `mrt mlx export`, and live Hello A2A playback (`~/Documents/Magenta/magenta-rt-v3/models/`).
* **Cloud GPU (RunPod / Linux CUDA):**
  * **Demixing & Pre-tokenization:** RTX 4090 (24 GB) or L40S (48 GB).
  * **LoRA / SFT Training & Batch Eval:** Single A100 or H100 (80 GB).
* **Rule:** Keep every script hardware-configurable via CLI flags/YAML (`--device mps|cuda|cpu`, `--workers`, explicit data root paths). Never hardcode cloud paths or assume a CUDA GPU is present during local unit tests.

---

## 2. Target Repository Layout
Maintain clean separation between code, configs, tests, and gitignored media/artifacts:

```text
mrt3-goose/
├── AGENTS.md
├── pyproject.toml              # Managed with uv
├── configs/                    # YAML configs for demix cascades, QA thresholds, LoRA runs
├── scripts/                    # CLI entrypoints & RunPod bootstrap scripts
├── src/mrt3_goose/
│   ├── demix/                  # Two-stage audio-separator cascade + dereverb + ensembling
│   ├── qa/                     # Bleed scoring, vocal/crowd slicing, HTML worst-5s audit UI
│   ├── augment/                # Locked multi-stem pitch shifting (Rubber Band)
│   ├── tokenize/               # Offline SpectroStream & MusicCoCa sharding + 8-frame alignment
│   ├── train/                  # Teacher-forced wrapper, parity tests, LoRA/SFT loop, weight merge
│   └── export/                 # Batch a2a_file_to_file eval + mrt mlx export helpers
├── tests/                      # Fast local pytest suite (synthetic audio + logit parity)
├── third_party/                # Cloned magenta-realtime (gitignored or submodule)
└── data/                       # STRICTLY GITIGNORED (raw_flac/, stems/, slices/, shards/, checkpoints/)
```

**Git hygiene:** Never commit audio files (`.flac`, `.wav`), token shards, checkpoints (`.safetensors`, `.mlxfn`), or large HTML audit assets. Keep `.gitignore` updated before generating data.

---

## 3. Non-Negotiable Audio & DSP Invariants
Violating any of these silently corrupts MRT3 timing or audio quality. Enforce them with runtime assertions in code:

1. **48 kHz Stereo PCM Everywhere:** Every stem, slice, and augmented clip written to disk must be **48,000 Hz, 2-channel stereo** (`soundfile` WAV/FLAC).
2. **BANNED: Default `librosa.load()`:** Never call `librosa.load(path)` with default arguments (it silently resamples to 22,050 Hz and downmixes to mono). Read/write audio with `soundfile` directly, or explicitly pass `sr=None, mono=False` and assert shape `(N, 2)` and `sr == 48000`.
3. **Exact Sample-Count Parity:** Across every track/slice, `guitar`, `bass`, `drums`, `other` (and `vocals` during filtering) MUST have identical frame counts (`assert len(s) == expected_len`). Some VR/RoFormer models trim trailing samples—pad or trim deterministically and assert parity before saving.
4. **No Independent Stem Timing Edits:** Never time-stretch, beat-grid, or phase-shift one stem independently of the others. Pitch-shift augmentation (`±1`, `±2` semitones via Rubber Band) MUST process all four stems with identical parameters and pass sample-count parity checks afterward.
5. **Two-Stage Separation Cascade (Upstream Bleed Prevention):**
   * Do not rely on single-pass `htdemucs_6s` for the final dataset (high guitar/keys midrange bleed).
   * Stage 1: Strip `vocals`, `drums`, and `bass` using dedicated high-SDR models to obtain a clean guitar+keys residual.
   * Stage 2: Separate `guitar` vs. `other` (keys/clav/Rhodes/synth) using a dedicated RoFormer guitar model (e.g., `becruily` RoFormer).
   * Asymmetric targets are allowed and encouraged: `guitar` input can use `avg_fft` for natural tone, while `other` target can use stricter masking (`min_fft` / higher-recall guitar subtraction) plus lightweight dereverb to eliminate stage wash and delay-tail ghosting.
   * Use `python-audio-separator`'s **file-based API** with `native_fp16=True` (do NOT use `separate_numpy()` for multi-model ensembles).
6. **No Destructive Post-DSP Bleed Scrubbing:** Do NOT write custom FFT spectral subtractors, aggressive Wiener filters, or deep static midrange notches to "rescue" bad splits. SpectroStream faithfully memorizes metallic phase smear. Fix bleed upstream or quarantine the slice.

---

## 4. Dataset Curation & Bleed QA Rules
* **Target Yield:** Curate continuous **1-to-4-minute vocal-free instrumental stretches** (hard minimum **45–60 seconds** per slice so MRT3's 40 s input window gets full unpadded context). Never train on raw full songs with verses, crowd banter, tuning, or applause.
* **Dynamic Balance:** Tag and balance slices across four energy states (~40% steady `groove`, ~30% dynamic `build`, ~15% `quiet` resets, ~15% high-energy `peak`), including clean instrumental passages with chord changes—not solely single-chord vamps.
* **Bleed Scoring:** Do NOT rely on naive broadband RMS envelope correlation (false-positives when the whole band hits funk accents together). Score guitar-to-keys bleed using:
  1. Fine-bin **STFT magnitude coherence** in the **300 Hz – 4 kHz** collision band.
  2. **Asymmetric silent-region leakage RMS** (energy in `other` during frames where `guitar` is > -20 dBFS and keys are resting).
* **Human-in-the-Loop Audit UI:** Bucket slices into `green` (auto-keep), `yellow` (review), and `red` (auto-drop). Generate a lightweight local HTML review page that extracts **only the single worst 5-second bleed window** per slice (playing `other` soloed alongside `guitar`) with keyboard hotkeys (`Keep`, `Re-run stricter`, `Drop`) so the user can calibrate thresholds in minutes.

---

## 5. MRT3 Architecture & Training Invariants
Before modifying or wrapping anything in `magenta_rt/`, audit the actual upstream code first—never assume tensor shapes or mask conventions from memory.

* **Offline Pre-Tokenization:** Run frozen **SpectroStream** (25 Hz, 40 ms/frame) and **MusicCoCa** once and store compact integer token shards on disk. Never run audio codecs inside the GPU training step.
  * Input (`guitar`): **8 RVQ levels**.
  * Target (`bass`, `drums`, `other`, and random subsets): **12 RVQ levels** paired with the matching `role` token.
  * Style: **12 MusicCoCa tokens** (sampled from accompaniment audio or consistent style tags).
* **Mandatory 8-Frame (320 ms) Look-Ahead Alignment:** When the encoder observes input guitar tokens through frame `t`, the 6-layer Depthformer MUST predict the 12 RVQ accompaniment tokens for frame `t + 8`. Document and unit-test index math explicitly.
* **Keep Live Knobs Responsive (Empirically Calibrated):** Train at **plain conditional knobs `(0.0, 0.0, 0.0)`** with **10% modality masking** (`style`, `guitar`, `role`), `dad_alpha = 1.0` (matching Hello A2A Coherence=100% default), and Hello A2A `k=4` style suffix depth (`k4=0.50, k6=0.15, k12=0.20`). Do **NOT** randomize wide positive guidance knob ranges (`style [-1,4], audio [0,2], role [-1,4]`) or train with `dad_alpha < 1.0`—controlled ablations proved wide-knob training flattens distilled CFG knob response and mismatched `dad_alpha` induces free-running drones.
* **No Past-Decoder Token Corruption & No Pitch-Shift Augmentation at Catalog Scale:** Controlled ablations (`c00` vs `c15`) proved `0.15` past-decoder token dropout degraded validation CE, over-sharpened entropy, and caused high-frequency solo-keys squeals; keep `decoder_token_dropout = 0.0`. Skip Rubber Band pitch-shift augmentation (`max_shifted_prob = 0.0`) whenever catalog depth covers natural keys.
* **Two-Stage Sequential LoRA & Weight Merge:** Stage 1 targets `depth_decoder` (`rank=32, alpha=64` in `bfloat16`), leaving the encoder and temporal guitar-reading path frozen; optional Stage 2 merges Stage 1 and stacks a light `temporal_decoder` FFN-only adapter (`rank=16, alpha=32`, merged at `0.25–0.50` strength). Merge cleanly back into a copy of `mrt3_base.safetensors` (`W_merged = W_base + (B @ A) * alpha / rank`) without altering tensor names, dtypes, or keys expected by `mrt mlx export`.

---

## 6. Mandatory Verification Gates
Do NOT skip ahead to batch cloud jobs until the preceding gate passes:

* **Gate 1 — Audio & Pipeline Integrity (Local):** `pytest` passes on synthetic 48 kHz stereo fixtures verifying sample-count parity, zero `librosa` resampling regressions, locked pitch-shift alignment, and bleed scorer ranking (synthetic clean vs. injected-bleed mix).
* **Gate 2 — Logit-Parity Unit Test (CRITICAL — Before Any GPU Training):** Feed an identical 10-second tokenized clip through (a) the official streaming inference path in `magenta_rt/` and (b) our parallel teacher-forced training forward pass with zeroed LoRA weights (`B = 0`). Output logits across the temporal and depth decoders MUST match within floating-point tolerance (catching off-by-one 50-frame sliding-window masks or RoPE offset bugs).
* **Gate 3 — 1-Track Overfitting Sanity Check:** Train on a single 2-minute curated Goose jam clip. Confirm cross-entropy loss drops smoothly and `a2a_file_to_file.py` renders recognizably tight accompaniment over that clip before launching a multi-show run.
* **Gate 4 — Ear-First Checkpoint Evaluation:** Never choose a checkpoint by validation loss alone. Run `examples/python/a2a_file_to_file.py` against held-out isolated Goose guitar solos AND dry user guitar recordings across candidate checkpoints before merging and exporting to `.mlxfn` (8-bit for M5 Pro, 4-bit `g64` for base M5).

---

## 7. Agent Operating Rules
* **Audit Before Implementing:** For any work touching `magenta_rt/` attention masks, KV-cache state, Depthformer indices, or weight export, read the upstream source files and propose a concrete plan before editing.
* **Fail Loudly:** Prefer explicit `assert` checks on sample rates, channel counts, tensor shapes, token vocab bounds, and `t + 8` index alignment over silent fallbacks or automatic coercion.
* **Small, Testable Milestones:** Keep each PR/commit focused on one stage (`demix`, `qa`, `tokenize`, `parity_test`, `train`, `export`) with a runnable CLI smoke test.
* **Protect Cloud Spend:** Any script meant for RunPod must support `--dry-run`, resumable checkpointing/skipping of already-processed files, and explicit logging of processed duration and elapsed GPU time.
* **Single-Line CLI Commands:** Whenever giving shell commands for the user to copy and run, format every command as a single unbroken line (no `\` multi-line continuations) to prevent terminal line-wrap copy/paste errors.
* **Maintain `USER_TODO.md` & `USER_DONE.md`:** Keep `USER_TODO.md` in the repo root strictly up to date with actionable items waiting on the user (playtests, recordings, decisions, cloud cleanup, optional side quests). Add new items as they arise; when the user completes an item, remove it from `USER_TODO.md` and append it to `USER_DONE.md` with the date and brief outcome; edit items in place when requirements/models/knobs change; and remove items immediately if they become OBE (overcome by events).
* **Maintain `RESEARCH_POSSIBILITIES.md` (Brainstorm Board):** Keep `RESEARCH_POSSIBILITIES.md` in the repo root updated as a living research brainstorm board (architecture ideas, loss functions, inference/steering hacks, data curation angles). Auto-add promising ideas as they emerge in discussion or research reviews, update statuses (`Idea` / `Ready to Test` / `Testing` / `Promoted` / `Parked` / `Disproved`) as evidence lands, and refine or prune stale entries. **Caveat:** Treat `RESEARCH_POSSIBILITIES.md` strictly as an exploratory brainstorm board — never as settled truth, active project invariants, or mandatory instructions until empirically verified and promoted.
