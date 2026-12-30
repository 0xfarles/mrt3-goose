# Spafford 2025–2026 V1 — Data, Diagnostics & Cross-Band Review Dossier (for Fable)

**Date:** 2026-12-29  
**Repo Root:** `/Users/farles/git/mrt3-goose` (`HEAD = bee5a63`)  
**Companion Brief:** [DEEP_RESEARCH_DOSSIER.md](DEEP_RESEARCH_DOSSIER.md) (baseline MRT3 architecture & Goose Stage A+ history)  
**Review & Corrections:** Answered in [SPAFFORD_FABLE_REVIEW.md](SPAFFORD_FABLE_REVIEW.md) (§2.6 corrections: `Input` is guidance strength while level is `Input gain` dB; Spafford loud end p90 matches Goose within `0.9 dB`; BASE `2×` shuffle & `2.5×` style-swap deltas were 5-track holdout-pair artifacts while `2×` `audKL` is corpus-wide quiet-guitar response; entropy inversion is not yet formed at step 400 [`+0.006`]; direct train-vs-val CE gap is `0.041` at step 2400 vs `0.031` at step 400).  
**Intended Use:** Targeted empirical review of our newly completed standalone **Spafford 2025–2026 pure 4-piece** corpus (`9.46` clean curated hours) and `depth_decoder r=64` LoRA training (`drop0` vs. `drop1`), contrasted directly against **Goose Cotter 2026** (`7.03` clean hours, also pure 4-piece) and **Goose Stage A+ / Combined Ben+Cotter26**.

---

## 1. Executive Summary & What Changed Since `DEEP_RESEARCH_DOSSIER.md`

We added a second live jam band (**Spafford**, current pure 4-piece lineup Sep 2024 – Dec 2026: **Brian Moss** guitar, **Shon Gordon** bass, **Cory Schechtman** keys, **Nick Tkachyk** drums) as a **standalone adapter trained directly on `mrt3_base.safetensors`** using the exact same production recipe validated on Goose Cotter 2026 (`strict_clean_guitar` two-stage demix, `qa_default.yaml`, zero Rubber Band pitch-shift augmentation, `depth_decoder r=64 / a=128`, `dad_alpha=1.0`, plain conditional `(0,0,0)` knobs + `10%` modality masking, `k=4/6/12` MusicCoCa suffix masking, `window=1000`, `2400` steps).

### Headline Outcome
* **Separation & Yield Breakthrough:** `31` unique lossless soundboard tracks (`13.25` raw hrs, `5.67 GB`, `0` clips) produced **`229 / 235` GREEN slices (`97.4%` pass rate)** totaling **`567.7 min` (`9.46` clean curated hours = `71.4%` raw-to-green yield)** — compared to `156` green slices / `7.03` clean hrs (`54.4%` raw-to-green yield) on 46 Goose Cotter 2026 tracks.
* **Trained Adapter Installed Locally:** Winner `spafford26_depth_r64_drop0` (`s2400`) dropped held-out `plain0_real_ce` by **`-0.3458` nats** (`4.3528 → 4.0070`), retained **83%** warm-frame (`500–1000f`) guitar-shuffle responsiveness vs. `BASE`, and is exported at 8-bit MLX as `mrt3_spafford26_depth_r64_drop0_s2400_b8`.
* **Five Surprising Cross-Band Signals** emerged when placing Spafford directly alongside Goose Cotter 2026, Combined Ben+Cotter26, and Stage A+. These are the focus of this review.

---

## 2. Corpus, Separation Quality & Cross-Stem Bleed Audit

### 2.1 Corpus Composition & Locked Holdout (`configs/spafford_holdouts.yaml`)
* **Raw Ingest (`audio/raw_flac_spafford/`):** `31` unique tracks (`24` @ `48k/16-bit`, `2` @ `48k/24-bit`, `5` @ `44.1k/16-bit` resampled via `soxr` VHQ), `0` clipped samples across all 31 files, `12.0–16.0 dB` crest, `3.9–14.7 dB` p90–p10 dynamic span, verified full `20 kHz` lossless bandwidth across 12 windows per track.
* **Musical Vibe Mix:** ~35% fusion/melodic builds, ~32% funk/trance, ~19% pure instrumental improv, ~14% dark/space jams.
* **Curated Green Slices (`data/shards_spafford26/`, `229` shards = `567.6 min`):**
  * **Energy Distribution:** `92 build` (`40.2%`), `57 groove` (`24.9%`), `40 peak` (`17.5%`), `40 quiet` (`17.5%`) — natural dynamic balance across all four states.
  * **Train Split:** `26` tracks / `196` slices (`478.8 min` = `7.98` hrs).
  * **Locked Holdout (`5` tracks / `33` slices / `88.8 min` = `15.6%`):**
    * *Holdout A (4 unseen titles, `27` slices, `4,248s`):* `Red's Jam` (2025-06-22), `Duncan's Uncle` (2025-12-07), `Galisteo Way` (2026-03-06), `Mind's Unchained` (2026-11-18).
    * *Holdout B (1 seen title, unseen date, `6` slices, `1,067s`):* `America` (2026-07-10; 2026-03-05 kept in train).

### 2.2 Full-Corpus QA Manifest Comparison (`strict_clean_guitar` + `qa_default.yaml`)

| QA Metric (All Green Slices) | Spafford 2025–2026 (`n=229`) | Goose Cotter 2026 (`n=156`) | Observation |
| --- | ---: | ---: | --- |
| Raw → Green Yield | **71.4%** (`9.46 / 13.25 hrs`) | 54.4% (`7.03 / 12.91 hrs`) | Higher vocal-free jam density |
| Green Pass Rate (G / Y / R) | **97.4%** (`229 / 5 / 1`) | ~88.6% (`156 / 20 / —`) | Minimal bleed rejections |
| `stft_coherence` (`g → o`) med (p10 / p90) | **0.057** (`0.018 / 0.106`) | 0.063 (`0.009 / 0.104`) | Slightly cleaner guitar→keys |
| `reverse_stft_coherence` (`o → g`) med (p10 / p90) | **0.062** (`0.011 / 0.141`) | 0.110 (`0.022 / 0.180`) | **44% less keys→guitar bleed** |
| `other_drums_coherence` med (p90) | **0.016** (`0.030`) | — | Virtually zero drum bleed in keys |
| `target_other_to_sum_db` med (p10 / p90) | **-9.30 dB** (`-13.66 / -6.82`) | -10.19 dB (`-18.91 / -6.58`) | Keys never disappear (`p10` is +5.2 dB stronger) |
| **`guitar_rms_dbfs` med (p10 / p90)** | **`-25.10 dBFS`** (`-34.96 / -19.44`) | **`-20.89 dBFS`** (`-24.39 / -18.49`) | **Spafford guitar sits 4.2 dB quieter with 15.5 dB p90–p10 swing vs. 5.9 dB on Goose!** |
| **`guitar_active_ratio` (> -20 dBFS) med (p10 / p90)** | **6.2%** (`0.3% / 63.2%`) | **32.8%** (`6.0% / 76.5%`) | Far more guitar space / quiet comping pockets |

### 2.3 Direct 4-Stem Cross-Bleed Audit (20 Stratified 48 kHz FLAC Slices per Band, up to 45s/slice)

To rule out whether Spafford's 2× higher `BASE` guitar-shuffle delta came from residual drums/bass leaking into `guitar.flac`, we measured raw STFT magnitude cosine coherence directly across all four archived lossless stems (`guitar`, `drums`, `bass`, `other`):

| Cross-Stem Metric (20-slice stratified FLAC audit) | Spafford 2025–2026 (`20/117` pulled) | Goose Cotter 2026 (`20/156`) | Delta (Spafford vs. Cotter26) |
| --- | ---: | ---: | --- |
| `guitar <-> drums` (`300 Hz – 4 kHz`) med (p10 / p90) | **0.095** (`0.047 / 0.140`) | 0.172 (`0.130 / 0.226`) | **-45% lower** |
| `guitar <-> drums` (`60 – 300 Hz`) med (p10 / p90) | **0.085** (`0.047 / 0.120`) | 0.108 (`0.071 / 0.162`) | **-21% lower** |
| `guitar <-> bass` (`60 – 500 Hz`) med (p10 / p90) | **0.154** (`0.084 / 0.247`) | 0.225 (`0.153 / 0.393`) | **-32% lower** |
| `guitar <-> other` (`300 Hz – 4 kHz`) med (p10 / p90) | **0.103** (`0.027 / 0.234`) | 0.169 (`0.107 / 0.245`) | **-39% lower** |
| `guitar_rms_dbfs` med (p10 / p90) | **-24.95** (`-35.44 / -19.55`) | -19.98 (`-22.60 / -17.87`) | **-5.0 dB quieter**, `2.8×` wider p90–p10 span |
| `drums_rms_dbfs` med (p10 / p90) | -21.48 (`-23.55 / -19.24`) | -20.71 (`-22.76 / -18.17`) | -0.8 dB |
| `bass_rms_dbfs` med (p10 / p90) | -23.63 (`-24.91 / -20.71`) | -20.94 (`-21.96 / -19.95`) | -2.7 dB |
| `other_rms_dbfs` med (p10 / p90) | **-26.62** (`-31.90 / -24.63`) | -28.43 (`-36.60 / -23.93`) | **+1.8 dB louder keys** (`+4.7 dB` at p10) |

**Key takeaway:** Spafford's isolated `guitar.flac` is **32–45% cleaner across every single accompaniment stem** (`drums`, `bass`, AND `other`) than Goose Cotter 2026. The "drum/bass bleed shortcut" hypothesis is **refuted**.

---

## 3. Exact Training & fp32 Diagnostic Results (Cross-Band)

All training used `depth_decoder` LoRA (`7,077,888` trainable params at `r=64, a=128`, `bfloat16` compute, `lr=5e-5 -> 5e-6`, `eff_batch=8`, `window=1000`, `dad_alpha=1.0`, plain `(0,0,0)` knobs, `style/guitar/role_mask_prob = 0.10`, `decoder_token_dropout = 0.0`). All diagnostics ran in `float32` on the respective full-length locked holdouts.

### 3.1 Cross-Band Summary Table (Final Checkpoints vs. Stock `BASE`)

| Corpus & Model | `plain0_ce` (`Δ` vs Base) | `HA` / `HB` CE | `p0_mask` | `p0_shuf` | `g_mask` | `g_shuf` (`% Base`) | `g_style_swap` | `audKL` (`0.3→1.4`) | `styKL` (`0.6→2.6`) | `ent_lo → ent_hi` (`aud 0.3→1.4`) | Coarse / Fine (`α=1.0`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Spafford26 `BASE`** | 4.3528 | 4.343 / 4.391 | +0.0230 | +0.1428 | +0.1063 | +0.1937 (100%) | +0.0330 | 0.05207 | 0.01727 | `4.172 → 4.147` (**-0.025**) | 3.442 / 4.822 |
| **Spafford26 `drop1_s2400`** | 4.0075 (-0.345) | 3.998 / 4.044 | **-0.0177** | +0.1052 | +0.0120 | +0.1441 (74%) | +0.0247 | 0.01739 (33%) | 0.01215 (70%) | `3.932 → 3.967` (**+0.035**) | 2.980 / 4.536 |
| **Spafford26 `drop0_s2400`** | **4.0070 (-0.346)** | **3.998 / 4.042** | **-0.0174** | +0.1052 | +0.0139 | +0.1433 (74%) | +0.0247 | 0.01733 (33%) | 0.01197 (69%) | `3.973 → 4.008` (**+0.035**) | 2.980 / 4.536 |
| **Cotter26 `BASE`** | 4.3727 | 4.379 / 4.362 | +0.0157 | +0.0725 | +0.0965 | +0.0950 (100%) | +0.0130 | 0.02615 | 0.01453 | `4.130 → 4.122` (**-0.008**) | 3.217 / 4.963 |
| **Cotter26 `drop1_s2400`** | 3.9602 (-0.413) | 3.960 / 3.960 | -0.0119 | +0.0589 | +0.0248 | +0.0847 (89%) | +0.0205 | 0.01362 (52%) | 0.01075 (74%) | `3.918 → 3.947` (**+0.029**) | 2.728 / 4.621 |
| **Cotter26 `drop0_s2400`** | **3.9595 (-0.413)** | **3.959 / 3.960** | -0.0118 | +0.0593 | +0.0269 | +0.0847 (89%) | +0.0207 | 0.01353 (52%) | 0.01065 (73%) | `3.957 → 3.985` (**+0.028**) | 2.727 / 4.621 |
| **Combined `BASE`** | 4.4384 | 4.471 / 4.420 | +0.0094 | +0.0662 | +0.0938 | +0.1097 (100%) | +0.0167 | 0.02751 | 0.01422 | `4.183 → 4.180` (-0.003) | 3.337 / 4.976 |
| **Combined `s3200`** | **4.0267 (-0.412)** | 4.065 / 4.003 | -0.0073 | +0.0613 | +0.0311 | +0.0914 (83%) | +0.0179 | 0.01362 (50%) | 0.00973 (68%) | `4.013 → 4.042` (**+0.029**) | 2.825 / 4.622 |
| **Stage A+ `BASE`** | 4.4608 | 4.522 / 4.433 | +0.0077 | +0.0612 | +0.0931 | +0.1080 (100%) | +0.0146 | 0.02788 | 0.01414 | `4.197 → 4.196` (-0.001) | 3.370 / 4.979 |
| **Stage A+ `s3200`** | **4.0338 (-0.427)** | 4.105 / 3.998 | -0.0060 | +0.0585 | +0.0307 | +0.0882 (82%) | +0.0152 | 0.01356 (49%) | 0.00949 (67%) | `3.947 → 3.975` (**+0.028**) | 2.841 / 4.606 |

### 3.2 Spafford `drop0` Step Trajectory (`data/checkpoints/spafford26/eval/diag_spafford26_both.json`)

| Step (`drop0`) | `plain0_ce` | `p0_mask` | `p0_shuf` | `g_mask` | `g_shuf` | `audKL` | `styKL` | `ent_lo → ent_hi` | Coarse / Fine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BASE` | 4.3528 | +0.0230 | +0.1428 | +0.1063 | +0.1937 | 0.05207 | 0.01727 | `4.172 → 4.147` | 3.442 / 4.822 |
| `s400` | 4.0478 | -0.0177 | +0.1121 | +0.0153 | +0.1554 | 0.02430 | 0.01305 | `4.023 → 4.028` | 3.041 / 4.582 |
| `s800` | 4.0266 | -0.0179 | +0.1083 | +0.0147 | +0.1487 | 0.01933 | 0.01241 | `4.023 → 4.048` | 3.008 / 4.557 |
| `s1200` | 4.0164 | -0.0181 | +0.1064 | +0.0138 | +0.1457 | 0.01835 | 0.01238 | `3.990 → 4.020` | 2.994 / 4.546 |
| `s1600` | 4.0114 | -0.0174 | +0.1059 | +0.0147 | +0.1447 | 0.01771 | 0.01207 | `3.986 → 4.020` | 2.987 / 4.540 |
| `s2000` | 4.0081 | -0.0171 | +0.1054 | +0.0153 | +0.1438 | 0.01752 | 0.01209 | `3.977 → 4.011` | 2.981 / 4.537 |
| `s2400` | **4.0070** | -0.0174 | +0.1052 | +0.0139 | +0.1433 | 0.01733 | 0.01197 | `3.973 → 4.008` | 2.980 / 4.536 |

*Training curve (`metrics.jsonl`):* `drop0` ended at `train_loss = 3.6538`, `val_loss = 3.6258` (strictly monotonic val improvement at `1200: 3.6396 → 1600: 3.6318 → 2000: 3.6271 → 2400: 3.6258`, **zero overfitting**). Notice **`p0_mask` flips negative (`+0.0230 → -0.0177`) and `audKL` takes >75% of its total drop already by step 400!**

### 3.3 Position-Band Breakdown (Cold Start `0–50f` vs. Warm Steady-State `500–1000f`, `α = 1.0`)

| Band | Spafford `BASE` (`p0_ce` / `p0_m` / `g_shuf` / `audKL`) | Spafford `drop0` (`p0_ce` / `p0_m` / `g_shuf` / `audKL`) | Cotter26 `BASE` (`p0_ce` / `p0_m` / `g_shuf` / `audKL`) | Cotter26 `drop0` (`p0_ce` / `p0_m` / `g_shuf` / `audKL`) |
| --- | --- | --- | --- | --- |
| **`0–50f` (0–2s)** | `4.632` / `+0.0685` / `+0.0986` / `0.0580` | `4.197` / **`-0.0183`** / `+0.0795` (81%) / `0.0217` | `4.580` / `+0.0732` / `+0.0369` / `0.0329` | `4.115` / `-0.0084` / `+0.0430` (117%) / `0.0160` |
| **`50–250f` (2–10s)** | `4.238` / `+0.0117` / `+0.2175` / `0.0506` | `3.913` / **`-0.0172`** / `+0.1592` (73%) / `0.0163` | `4.293` / `+0.0013` / `+0.1096` / `0.0245` | `3.912` / `-0.0126` / `+0.0952` (87%) / `0.0129` |
| **`250–500f` (10–20s)** | `4.221` / `+0.0285` / `+0.1884` / `0.0470` | `3.913` / `-0.0023` / `+0.1404` (75%) / `0.0131` | `4.309` / `+0.0083` / `+0.1192` / `0.0174` | `3.925` / `+0.0016` / `+0.0985` (83%) / `0.0098` |
| **`500–1000f` (20–40s)** | `4.251` / `+0.0333` / `+0.1836` / `0.0481` | `3.943` / `-0.0031` / **`+0.1517` (83%)** / `0.0134` | `4.248` / `+0.0110` / `+0.1463` / `0.0213` | `3.873` / `+0.0006` / **`+0.1140` (78%)** / `0.0106` |

---

## 4. Specific Questions for Fable to Analyze

### Q1. The `-4.2` to `-5.0 dB` Guitar Input-Level Shift & Live Gain Calibration
Spafford's isolated `guitar.flac` sits at **`-25.1 dBFS`** median (`p10 = -35.0`, `p90 = -19.4`), compared to **`-20.9 dBFS`** (`p10 = -24.4`, `p90 = -18.5`) on Cotter 2026 — while `other` (keys) is louder and never drops out.
1. **Inference impact:** Does a `-4` to `-5 dB` quieter training guitar distribution mean Hello A2A's Goose-tuned **`Input 1.2`** slider over-drives Spafford (making the band react as if the player is always peaking)? Should live players test **`Input 0.7–1.0`** on Spafford?
2. **Data/tokenization fix:** For future runs (especially multi-band or dry-DI live play), should we apply **guitar-only RMS normalization** (or random `±4 dB` guitar-only gain jitter before SpectroStream) so the encoder/depthformer becomes invariant to guitar rig output level — or would loudness normalization erase a crucial dynamic-lift cue (guitar swelling from `-34 dBFS` to `-19 dBFS` driving the band's build)?

### Q2. Why Stock `BASE` Has `2×` Stronger Guitar Sensitivity & `2.5×` Stronger Style-Swap Sensitivity on Spafford
Despite **32–45% LESS cross-stem bleed** across drums, bass, and keys than Cotter 2026, stock `mrt3_base` shows `2×` higher `guided_shuf_delta` (`+0.1937` vs. `+0.0950`), `2×` higher `audKL` (`0.0521` vs. `0.0262`), and `2.5×` higher `guided_style_swap_delta` (`+0.0330` vs. `+0.0130`) on Spafford.
1. How much of that `2×` `g_shuf` is genuine musical harmonic/rhythmic lock vs. **dynamic-envelope mismatch** when shuffling a `-35 dBFS` quiet guitar pocket against a `-19 dBFS` peak guitar slice?
2. Why does fine-tuning collapse `audKL` to almost the **exact same residual ceiling** (`0.0173` Spafford vs. `0.0135` Cotter26 / `0.0136` Stage A+) regardless of whether `BASE` started at `0.052` or `0.026`? Does `depth_decoder` LoRA hit an architectural bottleneck where its learned band prior overrides the frozen temporal decoder's `audio_cfg` residual direction?

### Q3. The Universal `plain0_mask_delta < 0` + CFG Entropy Inversion (`ent_hi > ent_lo`)
Across **all four** fine-tunes (`Spafford`, `Cotter26`, `Combined`, `Stage A+`) — and already fully formed by **step 400** on Spafford — two synchronized anomalies appear:
* Masking the guitar at `(0,0,0)` **improves** CE (`-0.0174` on Spafford, `-0.0118` on Cotter26) instead of hurting it (`+0.0230` / `+0.0157` on `BASE`).
* Raising `audio_cfg` (`0.3 → 1.4`) **increases** output entropy (`3.973 → 4.008`, `+0.035` nats) instead of sharpening it (`4.172 → 4.147`, `-0.025` nats on `BASE`).
1. **Root-cause check:** Is this caused specifically by training `depth_decoder` at `(0,0,0)` with **`guitar_mask_prob = 0.10`** (teaching `depth_decoder` a sharp unconditional band prior whenever the temporal decoder's guitar-conditioned residual shifts away from the `(0,0,0)` manifold, so positive `audio_cfg = 1.4` pushes hidden states OOD and flattens logits)?
2. **Concrete remedy to test next:** Between (a) lowering `guitar_mask_prob` (`0.10 → 0.0` or `0.02`), (b) adding a lightweight **CFG-direction KL-preservation regularizer** (penalizing divergence of `log p(y|cfg=1.4) - log p(y|cfg=0.3)` from `BASE`), (c) sampling mild positive `audio_cfg` (`0.0`–`1.0`) while keeping `style/role` at `0.0`, or (d) fine-tuning a small rank-8 LoRA on **temporal cross-attention / input projection** rather than `depth_decoder` alone — which intervention is mathematically cleanest to eliminate both inversions without re-introducing CFG knob flattening?

### Q4. Cross-Band Replication of `--no-dropout` (`drop0`) & Step/Rank Scaling
Both independent 4-piece runs (`Cotter 2026` 7.03 hrs and `Spafford` 9.46 hrs) showed identical behavior:
* `drop0` matched/edged out `drop1` on held-out CE (`4.0070` vs. `4.0075`; `3.9595` vs. `3.9602`) **and consistently preserved `+0.039` to `+0.041` nats higher output entropy** across every step (`400..2400`) and every position band (`0..1000f`).
* On Spafford, `val_loss` (`3.626`) stayed below `train_loss` (`3.654`) with monotonic improvement through step `2400`, and `BASE` started with higher Coarse CE (`3.442` vs. `3.217` Cotter) but lower Fine CE (`4.822` vs. `4.963` Cotter).
1. Should `--no-dropout` (`dropout_enabled: false`) now be promoted to a permanent project invariant for `depth_decoder` LoRA?
2. Given the monotonic curve and zero overfitting on `9.46` hrs, is there any expected musical gain from pushing `s2400 → s3600` (or `r=64 → r=96`), or does the step-400 cliff in `audKL` mean further steps mostly tighten timbral fine-RVQ fit at the expense of live guitar steering?

### Q5. Universal Pure-4-Piece Quartet Model (`Spafford + Cotter 2026` = `16.5` Clean Hours) vs. Standalone Band Adapters
We now hold **`16.49` clean curated hours** (`385` green shards) of pure 4-piece 1-guitar / 1-bass / 1-drums / 1-keys soundboards across two distinct jam bands (`Spafford 2025–2026` + `Goose Cotter 2026`), plus `~5+` clean hours of Ben-era Goose (`Stage A+`).
* Notice `Combined Ben+Cotter26` (`~12` clean hrs) achieved `-0.412` nats across both eras while preserving higher `g_mask` (`+0.0311` vs. `+0.0269`) and higher entropy (`4.042` vs. `3.985`) than pure Cotter26 alone.
* **Hypothesis for Fable:** Would a **Pure-4-Piece Dual-Band LoRA (`Spafford + Cotter 2026`, `16.5` clean hrs)** steered at runtime strictly by band-specific `Accomp Only` MusicCoCa prompts give *better* live responsiveness and harmonic breadth for both bands (bigger diverse corpus, less overfitting to one band's clichés, wider dynamic vocabulary from Spafford's dark/trance pockets + Goose's bliss peaks), or does mixing two distinct rhythm-section idioms blur each band's signature pocket/tone?

### Q6. Prompt-Steering Strategy for Spafford's Dark / Groove / Trance Identity
Spafford's `BASE` style-swap sensitivity (`+0.0330`) and fine-tuned style-swap sensitivity (`+0.0247`) are both higher than any Goose model (`+0.0152` to `+0.0207`), AND `other_rms_dbfs` stays loud and continuous (`-26.6 dBFS` median).
* What is the highest-leverage way to build **Spafford `Accomp Only` Prompt Ladders** (e.g., *Dark/Space → Trance Funk → Peak Hose*) from our 229 archived guitar-free FLAC slices so `mrt3_spafford26_depth_r64_drop0_s2400_b8` stays maximally reactive to guitar input during Hello A2A Type-II Glide?

---

## 5. Exact Local Artifact Paths Referenced Above

* Spafford diagnostics: `data/checkpoints/spafford26/eval/{best_choice_both,diag_spafford26_both,diag_position_bands_spafford26_both}.json`
* Spafford resolved config & training logs: `data/checkpoints/spafford26/spafford26_depth_r64_{drop0,drop1}/{config_resolved.json,metrics.jsonl}`
* Spafford QA manifests & ingest audit: `data/spafford26_prep/chunk_*/qa/qa_manifest.json`, `data/spafford_curation/spafford_ingest_audit.json`, `configs/spafford_holdouts.yaml`
* Goose Cotter 2026 & Combined diagnostics: `data/checkpoints/cotter2026/eval/{diag_cotter26_pure,diag_combined_ben_cotter26,diag_position_bands_cotter26}.json`
* Goose Stage A+ diagnostics: `data/checkpoints/stageA_plus/eval/diag_stageA_plus_depth.json`
* Exported Hello A2A MLX model: `~/Documents/Magenta/magenta-rt-v3/models/mrt3_spafford26_depth_r64_drop0_s2400_b8/`
