# mrt3-goose

**LoRA fine-tuning pipeline for [Magenta RealTime 3 (MRT3)](https://github.com/magenta/magenta-realtime) to jam live with a real-time AI Goose rhythm section on Apple Silicon.**

`mrt3-goose` takes raw, lossless live soundboard recordings (FLAC), cleanly isolates electric guitar from bass, drums, keys/synths, and vocals, filters out bleed and stage chatter, pre-tokenizes everything into 25 Hz codec shards, fine-tunes lightweight **~14–28 MB sequential LoRA adapters** (`depth_decoder` + optional light `temporal_ffn`) on MRT3's 2.3B-parameter Audio-to-Audio (A2A) model, and merges + exports a quantized **MLX (`.mlxfn`)** model that drops straight into **Hello A2A** for low-latency live jamming on a Mac.

---

## What It's Good For

- **Live jam-band accompaniment on your Mac:** Plug your electric guitar into Hello A2A and play with a responsive AI rhythm section (`bass`, `drums`, `other`/keys, or any subset of the three) that reacts to your phrasing, chord changes, tension/release builds, and tempo feel in real time.
- **Role-flexible practice & songwriting:** Solo just `drums` to lock in pocket, `bass+drums` to comp chords, or `bass+drums+other` for a full-band Type II jam—while keeping Hello A2A's live `style`, `input_audio`, and `role` guidance knobs responsive.
- **Swappable era/band adapters (Goose + Spafford):** Each trained LoRA is only ~14–28 MB (`depth_decoder` r32/r64 or `temporal_ffn` r16), so you can maintain separate adapters for different tours/eras or entirely different bands—starting with **Goose** and expanding to **Spafford** (a pure 4-piece guitar/bass/drums/keys quartet mapping 1:1 onto MRT3's four-stem formulation), or adapt the exact same pipeline to *any* live band's lossless soundboards.
- **10-Second Audio Prompt Roulette for Hello A2A:** Includes a lightweight local web app (`scripts/prompt_roulette.py`) that scans your raw soundboards or guitar-free demixed slices, scores musical jam pockets (`groove`, `build`, `peak`, `quiet`), snaps windows to beat transients, and lets you roll, nudge `±5s`, and save clean 48 kHz stereo WAV prompts straight into a bank for Hello A2A.
- **MRT3 Live Console & Type-II Prompt Glide (`clients/java/`):** A general-purpose, model-agnostic Java 21 + Swing/FlatLaf live control surface (`com.mrt3:mrt-core` + `com.mrt3:mrt-ui`) that drives unmodified Hello A2A over its `:62422` dev-server hook with **Dynamic Prompt Ladders**, **LFO / Type-II Glide** trajectories, **Blind A/B** model testing, atomic role pinning, and live GPU latency + stereo I/O telemetry.

---

## How the Pipeline Works

```text
Raw 48 kHz / 44.1 kHz / 96 kHz Live Soundboard FLACs
  │
  ▼  1. mrt3-demix        Two-stage RoFormer + Demucs cascade + dereverb (48 kHz stereo PCM)
  ▼  2. mrt3-qa           Vocal-free 1-4 min slicing, bidirectional bleed QA, worst-5s HTML audit
  ▼  3. mrt3-tokenize     Frozen 25 Hz SpectroStream + MusicCoCa -> compact .npz shards (7 roles)
  ▼  4. mrt3-train        Functional JAX/Flax LoRA SFT (8-frame lookahead, depth_decoder -> temporal_ffn)
  ▼  5. mrt3-export/eval  Merge LoRA -> 8-bit/4-bit .mlxfn for Hello A2A + Gate 4 & Blind A/B ear-eval
```

### Why the Extra Audio & ML Engineering Matters

Live jam-band soundboards break naive fine-tuning pipelines in subtle ways. `mrt3-goose` enforces strict audio and architecture invariants end-to-end:

1. **Two-stage separation instead of single-pass Demucs (`mrt3-demix`):** Single-pass `htdemucs_6s` leaks electric guitar and clav/Rhodes/synth across the 300 Hz–4 kHz midrange. Stage 1 strips vocals, drums, and bass; Stage 2 splits the guitar+keys residual with a multi-model `min_fft` ensemble (`strict_clean_guitar` profile) plus lightweight dereverb to remove stage wash—without destructive post-DSP spectral scrubbing that SpectroStream would memorize as metallic artifacts.
2. **Bidirectional bleed QA + human-in-the-loop audit (`mrt3-qa`):** Extracts continuous 1–4 minute vocal-free instrumental stretches (minimum 45–60 s so MRT3's 40 s window gets unpadded context), tags energy states (`groove`, `build`, `quiet`, `peak`), and scores **both** `guitar→other` and `other→guitar` midrange STFT magnitude coherence plus silent-region leakage RMS. Buckets slices into `green` / `yellow` / `red` and generates a fast local HTML review UI showing only the single worst 5-second bleed window per slice.
3. **Strict 48 kHz stereo PCM & exact sample-count parity:** Never uses default `librosa.load()` (which silently downmixes and resamples). Every demixed stem and curated slice is verified on disk for 48,000 Hz stereo and exact sample-count parity across all four stems.
4. **Offline pre-tokenization (`mrt3-tokenize`):** Runs frozen **SpectroStream** (25 Hz, 40 ms/frame) and **MusicCoCa** once, storing compact `uint16` `.npz` shards across all 7 A2A role combinations (`bass`, `drums`, `other`, `bass+drums`, `bass+other`, `drums+other`, `bass+drums+other`). On CUDA, causal shape-bucketing runs SpectroStream at **~1,500× real-time** with bit-exact token parity.
5. **Logit-parity verified training (`mrt3-verify-parity`, `mrt3-train`):** Before spending cloud GPU budget, Gate 2 verifies that our parallel teacher-forced training forward pass with zeroed LoRA weights matches official MRT3 streaming inference across 50-frame sliding-window blocks (`< 6.1e-5` max logit error in fp32 on the real 2.3B `mrt3_base.safetensors`). Training enforces exact **8-frame (320 ms) look-ahead alignment**, explicit track-level holdout manifests (preventing song or show leakage), energy-balanced sampling, **plain conditional `(0,0,0)` knobs + 10% modality masking** (preserving base distilled CFG knobs), `dad_alpha=1.0`, `k=4/6/12` MusicCoCa suffix masking, `decoder_token_dropout=0.0` (avoiding solo-keys squeals), and zero pitch-shift augmentation on full catalogs (`max_shifted_prob=0.0`). Stage 1 adapts `depth_decoder` (`r=32–64`) while keeping the guitar-reading path frozen; optional Stage 2 stacks a light `temporal_ffn` adapter (`r=16`, merged at `0.25–0.50` strength).
6. **Ear-first checkpoint evaluation (`mrt3-export`, `mrt3-eval`):** Merges LoRA adapters cleanly back into `mrt3_base.safetensors` (`W_base + (B @ A) * alpha / rank`), exports 8-bit (M5 Pro / 24 GB+) or 4-bit (base Apple Silicon) `.mlxfn` models for Hello A2A, and renders side-by-side A/B/C comparison mixes across held-out unseen songs and dry guitar clips in a local HTML player.

---

## Compute Split

| Environment | Role | Typical Specs & Cost |
| --- | --- | --- |
| **Local Mac (Apple Silicon)** | Code dev, unit tests, bleed QA ear-auditing, `mrt3-export` to `.mlxfn`, Gate 4 A/B eval, live Hello A2A playback | MacBook Pro M5 / M-series (24 GB+ unified memory recommended for 8-bit) |
| **Cloud CUDA GPU** | Parallel multi-show demixing (`--demix-jobs`), bleed QA, JAX CUDA pre-tokenization, LoRA SFT training | Single Vast.ai / RunPod **A100 80 GB** or **L40S 48 GB** (~3–4 hrs / ~$4–5 for a 7–9+ hr curated batch) |

---

## Quickstart

### Prerequisites

- Python `3.12` and [`uv`](https://docs.astral.sh/uv/)
- Official `magenta-realtime` checked out at `third_party/magenta-realtime` and base weights downloaded via `mrt models init --a2a`
- Your own legally owned lossless soundboard FLACs placed under `audio/` (gitignored)
- *(Optional, tiny single-show sets only)* [`rubberband`](https://breakfastquay.com/rubberband/) CLI if invoking legacy `mrt3-augment` (disabled in production catalog runs via `max_shifted_prob: 0.0`)

### 1. Local macOS Setup & Tests

```bash
uv sync --extra demix-mps --extra mrt-mlx
```

Run the fast local unit test suite (Gate 1 audio parity, bleed QA ranking, pitch-shift alignment, tokenizer alignment, micro-model parity & training loop, export/eval):

```bash
uv run pytest && uv run ruff check src tests
```

### 2. Cloud GPU Setup (Vast.ai / RunPod)

Bootstrap CUDA dependencies and MRT3 assets on a Linux GPU box:

```bash
bash scripts/cloud/bootstrap_cuda.sh
```

Verify Gate 2 logit parity against the real 2.3B `mrt3_base.safetensors` checkpoint before training:

```bash
uv run mrt3-verify-parity --checkpoint /workspace/magenta-rt-v3/checkpoints/mrt3_base.safetensors --shard data/shards/<sample_shard>.npz --frames 60
```

Run the resumable cloud data-prep pipeline (demix → QA with `--write-slices` → JAX CUDA pre-tokenization; pass `--skip-augment` on multi-show catalogs where natural key coverage is already rich, or use the chunked band launchers `scripts/cloud/run_cotter2026_prep.sh` / `scripts/cloud/run_spafford_prep.sh`):

```bash
bash scripts/cloud/run_cloud_prep.sh --profile strict_clean_guitar --raw-dir data/raw_flac --shards-dir data/shards_batch1 --skip-augment --cleanup-stems-after-qa
```

Launch multi-show LoRA training (`depth_decoder` `r=32` default in `configs/train_lora_default.yaml`, or `--rank 64 --alpha 128` for 7–12+ hr corpora; `bfloat16`, gradient checkpointing, track-level val holdout, checkpoints every 200 steps + `lora_best.safetensors`):

```bash
bash scripts/cloud/run_train_multi.sh --shards-dir data/shards_batch1 --out-dir data/checkpoints/goose_depth_r32
```

To train across multiple prepared shard batches simultaneously, pass multiple directories to `mrt3-train --shards-dir`:

```bash
uv run mrt3-train --config configs/train_lora_default.yaml --checkpoint /workspace/magenta-rt-v3/checkpoints/mrt3_base.safetensors --shards-dir data/shards_batch1 data/shards_batch2 --out-dir data/checkpoints/goose_2023_b1b2_r64 --rank 64 --alpha 128
```

### 3. Merge, Export to Hello A2A, and Ear-Eval on Mac

Pull the compact (~14–28 MB) LoRA adapters back to your Mac with `scripts/cloud/vast_sync.sh`, then merge and export an 8-bit MLX model directly into `~/Documents/Magenta/magenta-rt-v3/models/`:

```bash
uv run mrt3-export --lora data/checkpoints/goose_depth_r32/checkpoints/lora_best.safetensors --output-name mrt3_goose_depth_r32 --bits 8
```

Pass `--lora-strength 0.5` (any value in `(0, 2]`) to blend lighter Goose flavor with full base responsiveness without retraining.

Run offline Gate 4 A/B ear evaluation against held-out guitar stems or dry guitar recordings and open the interactive HTML player:

```bash
uv run mrt3-eval data/qa/slices/<heldout_slice>/guitar.wav --models Base=mrt3_base Goose=mrt3_goose_depth_r32 --roles bass+drums+other --max-duration-sec 30 --out-dir data/eval/depth_r32_ab
```

Then select `mrt3_goose_depth_r32` in **Hello A2A**, plug in your guitar, and jam.

### 4. 10-Second Audio Prompt Roulette & One-Click Live Send to Hello A2A

![10-Second Audio Prompt Roulette with Live Send to Hello A2A](docs/images/prompt_roulette.png)

Hello A2A accepts **10-second audio style prompts** in addition to text prompts. `scripts/prompt_roulette.py` indexes either guitar-free demixed accompaniment slices (`data/qa/slices`) or your raw soundboard catalog (`audio/`) using fast CPU DSP scoring (filtering out silence, crowd applause, and stage banter, classifying track-relative `groove` / `build` / `peak` / `quiet` pockets, and snapping starts to local transients):

```bash
uv run python scripts/prompt_roulette.py index --index data/prompt_index.sqlite --demixed-roots data/qa/slices --raw-roots audio/batch_2022 audio/batch1 audio/batch2 --workers 8
```

Then launch the local dark-mode roulette UI (`http://127.0.0.1:8765`) to roll diversity-weighted 10-second snippets (`R`), nudge `±5s` (`←`/`→`), dismiss duds (`D`), save clean 48 kHz stereo WAVs (`S`), hit **`⚡ Audition in A2A` (`A`)** to encode the pocket on the fly via `soxr` VHQ MusicCoCa (`roulette_live.json`) and switch the live band immediately over the `:62422` bridge (while **Keep Roles** preserves your active Bass/Drums/Keys toggles so Hello A2A can stay quietly in the background), or click **`🪜 Build Gain Ladder`** to export a calibrated `-12 / -6 / 0 dB` 3-rung gain ladder + 15 SLERP glide stones straight into `a2a_presets/ladders/` for the Java Live Console:

```bash
uv run python scripts/prompt_roulette.py serve --index data/prompt_index.sqlite --save-dir data/a2a_prompts --open
```

---

## MRT3 Live Console & Dynamic Prompt Glide (`clients/java/`)

![MRT3 Live Console with Type-II Wander Glide Active](docs/images/mrt_live_console.png)

### The Concept: Breaking Out of Static Backing Loops

In stock Hello A2A, a single audio or text style prompt locks the rhythm section into one fixed intensity level for the entire jam. Real improv doesn't stay flat—it breathes through sparse ambient pockets, patient builds, soaring peaks, and quiet resets.

Because Hello A2A re-reads user preset JSONs (`~/Documents/Magenta/magenta-rt-v3/a2a_presets/<id>.json`) fresh from disk on every `selectPreset` call with zero model reload, you can steer MRT3's dynamics continuously without modifying Hello A2A's native binary:

1. **Dynamic Prompt Ladders:** `scripts/export_a2a_presets.py` encodes guitar-free (`Accomp Only`) audio windows—either distinct quiet/groove/build/peak pockets from a jam or gain-swept slices of a single pocket—into native 12-token MusicCoCa user presets plus a ladder manifest (`a2a_presets/ladders/*.json`). Jump instantly between energy rungs (`1`–`4`) while **Pin active roles** keeps your Bass/Drums/Keys toggles untouched via atomic bridge dispatch.
2. **Smooth Stepping Stones & LFO / Type-II Glide:** Alongside discrete rungs, the exporter spherically interpolates (SLERP) between rung embeddings in MusicCoCa space and quantizes 12–15 distinct intermediate stepping-stone presets (`glide_*`). The console's **Glide Engine** traverses those stones on a live trajectory—**Type-II Wander** (a three-harmonic incommensurate wave that evolves organically without sounding mechanically periodic), **Sine**, **Triangle**, **Build (Ramp Up)**, **Release (Ramp Down)**, or **Random Walk**—enforcing configurable minimum dwell time and boundary hysteresis so the band settles naturally into each pocket before moving on. Hit **Hold** anytime to lock onto a great pocket, or nudge `◀` / `▶` manually.
3. **Model-Agnostic Live Console & Blind A/B:** Built as a general-purpose MRT3 controller (works with Stock MRT3 or any custom `.mlxfn`), featuring one-click **Live Defaults**, **Blind A/B** mode (randomizing two local models behind hidden `Model A` / `Model B` buttons with a `Reveal` toggle for honest ear tests), stereo `IN`/`OUT` peak-hold meters, live Metal GPU `frameMs` + `resyncs` telemetry, and a collapsible **Advanced & Calibration** drawer exposing all 22 Hello A2A parameters plus live MusicCoCa tokens.

### Reusable Two-Module Maven Architecture

`clients/java/` is split cleanly into two Java 21 LTS Maven modules (`mvn clean install` publishes both to `mavenLocal()` so any Java desktop app or music workbench can depend on them directly):

- **`com.mrt3:mrt-core` (headless, zero Swing/AWT deps):** Embedded `MrtBridgeServer` (`127.0.0.1:62422`), `MrtApi` / `HttpMrtApi` / `FakeMrtApi`, single-worker `MrtDriver` + `LatestOnly` coalescer, `PresetStore`, deterministic `GlideEngine`, and Phase 2 `TriggerTarget` seams for MIDI footswitches / guitar-to-MIDI reactive control.
- **`com.mrt3:mrt-ui` (Swing + FlatLaf 3.6):** Embeddable `MrtConsolePanel` (`FULL` studio console or `COMPACT` vertical dock) plus `MrtStandaloneApp`.

```bash
# Build, run all JUnit/Swing tests, and install com.mrt3:{mrt-core,mrt-ui} to ~/.m2
./clients/java/build.sh

# Preview the console offline with live simulated meters & Type-II Wander (no Hello A2A needed)
./clients/java/run-fake.sh

# Export starter ladders & smooth glide stepping stones to Hello A2A's a2a_presets/
uv run python scripts/export_a2a_presets.py --config configs/a2a_preset_packs.yaml

# Run live (start console first so the :62422 bridge is listening, then open MRT3 - Hello A2A.app)
./clients/java/run-console.sh
```

To embed the panel (or just the headless engine) in another Maven project:

```xml
<dependency>
    <groupId>com.mrt3</groupId>
    <artifactId>mrt-ui</artifactId> <!-- or mrt-core for headless control -->
    <version>0.1.0-SNAPSHOT</version>
</dependency>
```

---

## CLI Reference

| Command | Purpose |
| --- | --- |
| `mrt3-inspect-flac` | Audit raw FLAC sample rates, bit depths, peak headroom, clipping, and duration |
| `mrt3-demix` | Two-stage vocal/stem/guitar+keys separation cascade (`standard`, `strict`, `strict_clean_guitar`) |
| `mrt3-qa` | Vocal-free jam slicing, energy tagging, bidirectional bleed scoring, and worst-5s HTML audit UI |
| `mrt3-augment` | *(Optional / disabled at catalog scale)* Locked multi-stem Rubber Band pitch-shift augmentation (`±1, ±2` semitones) |
| `mrt3-tokenize` | Offline frozen SpectroStream (MLX/JAX) + MusicCoCa pre-tokenization into `.npz` shards |
| `mrt3-verify-parity` | Gate 2 logit-parity check: parallel teacher-forced forward pass vs. official MRT3 streaming inference |
| `mrt3-train` | Functional JAX/Flax `depth_decoder` / `temporal_decoder` LoRA SFT loop with `remat`, grad accumulation, and val tracking |
| `mrt3-export` | Merge LoRA adapter into `mrt3_base.safetensors` and run `mrt mlx export` for Apple Silicon |
| `mrt3-eval` | Batch offline A2A rendering across candidate checkpoints + side-by-side HTML ear-eval player |
| `scripts/prompt_roulette.py` | Index soundboards/slices and serve the local 10s Hello A2A Audio Prompt Roulette web app |
| `scripts/export_a2a_presets.py` | Encode `Accomp Only` ladders & SLERP glide stepping stones into Hello A2A `a2a_presets/` |
| `scripts/probe_spafford_track.py` | Phase 1 local A/B demix (`standard` vs. `strict_clean_guitar`), bleed QA, and vocal peak-bleed probe |
| `scripts/curate_spafford_catalog.py` | Cached Bandcamp metadata curator, outlier filter, Jam Guide, and interactive local HTML shopper UI |
| `scripts/ingest_spafford.py` | SHA-256 deduplicating lossless ingest, Vorbis tag audit, and canonical hardlinking for Spafford FLACs |
| `clients/java/run-console.sh` | Launch the standalone Java/Swing MRT3 Live Console with embedded `:62422` Hello A2A bridge |

---

## Current Training Batches (2018–2019, 2022–2024 & 2026 Goose Tours)

All current training and evaluation batches are curated from lossless live soundboards with clean headroom and kept distinct by tour year so you can train standalone era models (**2018**, **2019**, **2022**, **2023**, **2024**, or **2026**) or combine shard directories for a multi-year model without re-demixing. Full per-track tables (song, date, venue, duration, sample rate) live in [`audio/BATCHES.md`](audio/BATCHES.md):

| Batch | Era / Year | Tracks | Raw Duration | Focus | Full Tracklist |
| --- | --- | ---: | ---: | --- | --- |
| **Batch 2018** | 2018 | 28 | 5.89 hrs | Early 4-piece club era (Peter on keys behind Rick's lone guitar + classic funk/disco jams) | [Batch 2018 table](audio/BATCHES.md#batch-2018-audiobatch_2018) |
| **Batch 2019** | 2019 | 24 | 6.93 hrs | Breakout 4-piece era (*Peach Fest*, *Buffalo* LP, *Mousetrap*, *Goosemas VI*, 100% native 48 kHz) | [Batch 2019 table](audio/BATCHES.md#batch-2019-audiobatch_2019) |
| **Batch 2022** | 2022 | 23 | 8.38 hrs | *Dripfield* era — all 4 2022 JOTY Final Four jams + Cleveland/Fillmore/Legend Valley/Chrysalis/Red Rocks/NYE | [Batch 2022 table](audio/BATCHES.md#batch-2022-audiobatch_2022) |
| **Batch 1** | 2023 | 17 | 6.40 hrs | Top-tier / Jam of the Year bracket heaters (`strict_clean_guitar` QA: 86 slices / 173.6 min, 84 green, 2 yellow, 0 red) | [Batch 1 table](audio/BATCHES.md#batch-1-audiobatch1) |
| **Batch 2** | 2023 | 21 | 6.15 hrs | Melodic, chordal, and quiet-to-build dynamics + core fan-favorite jam vehicles (0 overlap with Batch 1) | [Batch 2 table](audio/BATCHES.md#batch-2-audiobatch2) |
| **Batch 2024** | 2024 | 21 | 7.59 hrs | Spring Capitol Theatre debut & Summer 2024 Cotter-era jams (`Tumble`, `Red Bird`, `Madhuvan`, `Borne`, `Elmeg`, `Give It Time`, etc.) | [Batch 2024 table](audio/BATCHES.md#batch-2024-audiobatch_2024) |
| **Batch 2026** | 2026 | 46 | 12.91 hrs | Pure 4-piece Cotter Ellis (post-March 2025, 46/46 native 96 kHz / 24-bit, 0 guests; `156` green slices / `7.03` clean hrs) | [Batch 2026 table](audio/BATCHES.md#batch-2026-audioraw_flac_cotter26--curated-from-audiobatch_2026) |
| **Heldout Eval** | 2023 | 3 | 1.16 hrs | Unseen 2023 recordings (`Tumble`, `Red Bird`, `Dripfield`) strictly excluded from training for Gate 4 ear eval | [Heldout Eval table](audio/BATCHES.md#heldout-eval-audioheldout_eval) |
| **All Curated Train** | **2018–2019, 2022–2024, 2026** | **180** | **54.26 hrs** | **Standalone era LoRAs (`Stage A+`, `Cotter 2026`) or combined multi-era adapters across all 7 A2A roles** | [Summary](audio/BATCHES.md#summary) |

### Multi-Band Expansion: Spafford (Pure 4-Piece 2025–2026)

Spafford's dedicated 4-piece lineup (**Brian Moss** guitar, **Shon Gordon** bass, **Cory Schechtman** keys, **Nick Tkachyk** drums) eliminates dual-guitar overlap and silent-keys stretches while delivering massive Type-II jam density:

- **Local Feasibility Probe (`scripts/probe_spafford_track.py`):** A/B testing on a single 18.4-minute 2026 Bandcamp FLAC (*Shelter In Place*, 48 kHz stereo, 0 clips, 15.2 dB crest) confirmed **`strict_clean_guitar`** out-of-the-box: **77.5% vocal-free yield** (`14.2m`), **6/6 green** (`0.063` median guitar→keys coherence, `0.153` max worst-5s), **100% active-keys coverage** (`-27.9 dBFS`), and textbook `1 quiet / 2 groove / 2 build / 1 peak` energy balance.
- **Bandcamp Curator & Interactive Shopper (`scripts/curate_spafford_catalog.py`):** Scans & caches `spaffordmusic.bandcamp.com` (`2024-09-01` onward), automatically flags guest sit-ins, horn/sax appearances, dual-keys reunions, and fill-ins, and generates a zero-dependency local HTML shopper (`data/spafford_curation/spafford_shopper.html`) with live budget/hour caps and vibe filters.
- **Standalone V1 Corpus & Trained Adapter (`scripts/ingest_spafford.py`, `configs/spafford_holdouts.yaml`, `scripts/cloud/run_spafford_{prep,train}.sh`):** **31 unique lossless tracks (`13.25` raw hrs, `5.67 GB`, `0` clips)** with 5 locked holdouts (`1.93` hrs / `14.6%`). Cloud prep yielded **229/235 green slices (`97.4%` pass rate, `9.46` clean curated hrs = `71.4%` raw-to-green yield)**; standalone `depth_decoder` r=64 training on `mrt3_base.safetensors` dropped held-out CE by **`-0.3458` nats** (`4.3528 → 4.0070`) while preserving **83%** warm-frame guitar responsiveness vs. Base, exported to Hello A2A as `mrt3_spafford26_depth_r64_drop0_s2400_b8`.

---

## Repository Layout

```text
mrt3-goose/
├── AGENTS.md                   # Engineering invariants, DSP rules, and mandatory verification gates
├── LICENSE                     # MIT License
├── README.md
├── pyproject.toml              # uv-managed dependencies & CLI entrypoints
├── audio/
│   └── BATCHES.md              # Text manifest of curated batches (all audio files are gitignored)
├── configs/                    # YAML configs for demix profiles, QA thresholds, augment, tokenize, LoRA
├── clients/java/               # Reusable Java 21 Maven modules (mrt-core headless engine + mrt-ui Swing console)
├── docs/images/                # README screenshots & visual assets
├── scripts/
│   ├── curate_spafford_catalog.py # Cached Spafford Bandcamp curator & interactive local HTML shopper UI
│   ├── export_a2a_presets.py   # Export Accomp-Only preset ladders & SLERP glide stones to Hello A2A
│   ├── ingest_batch_2026.py    # Pure 4-piece Goose Cotter 2026 96k/24-bit ingest & audit
│   ├── ingest_spafford.py      # SHA-256 deduplicating Spafford lossless ingest & audio quality audit
│   ├── probe_spafford_track.py # Local A/B demix & bleed QA feasibility probe for new bands/tracks
│   ├── prompt_roulette.py      # CLI + local web UI for 10s Hello A2A audio prompt roulette
│   └── cloud/                  # Vast.ai / RunPod bootstrap, sync, prep, Gate 3 overfit, and train scripts
├── src/mrt3_goose/
│   ├── audio.py                # Strict 48 kHz stereo PCM I/O, soxr VHQ resampling, parity assertions
│   ├── cli/                    # 9 mrt3-* CLI entrypoints
│   ├── demix/                  # Two-stage audio-separator cascade + ensembling + dereverb
│   ├── qa/                     # Vocal-free slicing, bidirectional bleed scoring, HTML worst-5s audit UI
│   ├── augment/                # Optional locked multi-stem Rubber Band pitch shifter (disabled at catalog scale)
│   ├── prompts/                # 10s DSP window scorer, SQLite diversity sampler, stdlib HTTP UI server
│   ├── tokenize/               # 8-frame lookahead alignment, MLX/JAX SpectroStream, MusicCoCa sharder
│   ├── train/                  # Functional LoRA, teacher-forced forward pass, parity checker, SFT loop
│   └── export/                 # Safe LoRA merge, mrt mlx export wrapper, batch A/B HTML eval
└── tests/                      # Fast local pytest suite (synthetic 48 kHz fixtures & micro-model tests)
```

---

## License & Audio Disclaimer

Code is released under the [MIT License](LICENSE). This repository contains **code, configs, and text manifests only**—no copyrighted audio, soundboard recordings, pre-tokenized shards, or model weights are included or committed. Users supply their own legally owned audio and obtain Magenta RealTime 3 weights under upstream terms via `magenta-realtime`.
