# Research Possibilities — mrt3-goose

> [!NOTE]
> **Brainstorm Board Only — Not Settled Truth or Active Instructions.**
> Everything below is an exploratory hypothesis, architectural hunch, or potential experiment to investigate. Do **not** treat items here as verified recipes or mandatory rules. Promote an idea into `AGENTS.md`, configs, or production pipelines only after controlled empirical testing and ear-audits.

*Status tags:* `[Idea]` · `[Ready to Test]` · `[Testing]` · `[Promoted]` · `[Parked]` · `[Disproved]`  
*Last updated: 2026-12-28 (re-ranked & pruned after 7-thread `DEEP_RESEARCH_REPORT.md` synthesis)*

---

## Prerequisite Measurement Repairs (Before Judging Any Bet)

1. **Real MLX Seeds (`state_62` uint32 `(1, 2)` PRNG key):** Overwrite the sampler key tensor inside `_initial_state` with `mx.random.key(seed)` (and `mx.stack([mx.random.key(seed + i) ...])` for batch-2); assert two seeds diverge and one seed repeats bit-for-bit. Measure 4-seed SD on the 8 Part 1 clips.
2. **24-Clip Paired Manifest + Bootstrap CIs:** Sample 24 held-out 45s clips (max 2/track across 15 tracks), save per-clip/per-seed metrics, and report paired deltas with track-level bootstrap 95% CIs (fixing `onset_wins` interpretation).
3. **Change-Response Metrics (`score_switch_response` + Common-Seed Divergence + `t80_sec`):** Port guitar A→B cross-key splices (`20s` of `45s`), post-splice onset preference, common-seed coarse-token divergence (`1s / 2s`), and seconds to 80% of steady prompt lift (`t80_sec`).
4. **Training Housekeeping (Before Any Future GPU Run):** Fix `val_loss` / `lora_best` selection from `(1.4, 0.6, 3.6)` → `(0, 0, 0)` (`train/loop.py:766-768`), update stale dataclass defaults in `config.py`, and run `diag_position_bands.py` on `Stage A+ r=64`.

---

## Top 3 Zero-Training Frontier Bets (Execute First — Local M5, `$0` Cloud)

- **`[Testing]` Bet 1 — Goose Prompt Ladder, Level Control & Live Switching / Glide:**
  - *Mechanism:* Training slices are flat (`5` of `102` ≥6 dB source builds sit wholly inside a slice), while training refreshed MusicCoCa style every 5s from the guitar-free band mix (`r=0.495` onset density, `75–87%` energy ordering at `k=4`), and Hello A2A holds the prompt frozen.
  - *Bet 1 A1–A5 results (`bet1_report.json`, 320 renders, real `state_62` seeds):*
    - **A3 Level-vs-Content Control (MAJOR WIN):** Both mechanisms work independently! Scaling **one single peak prompt** (`Feel It Now`) down `-12 / -6 / 0 dB` produces a clean, monotonic **`+3.81 dB` RMS / `+7.94 dB` midrange / `1.85×` onset-rate (`1.83 → 3.39/s`)** dial with zero quiet-clip dropouts; gain-matched pairs (both normalized to `-18.0 dBFS`) *still* lift `+3.26 dB` RMS / `+1.43/s` onsets (`4/4` wins) from content alone.
    - **A1 + A2:** All 3 train-pool same-jam pairs cleared `> +3.0 dB` (`12/12` clip wins: *Feel It Now* `+4.07`, *Red Bird* `+3.21`, *This Old Sea* `+3.12` with `0%` dropouts). Held-out *Madhuvan* lifted `+1.76 dB` (`+3.79 dB` mid), while held-out *Factory Fiction* inverted (`-1.62 dB`) because its `quiet` window had `6.9%` high-freq cymbal wash (breaking A4's quiet rung while `groove → build → peak` ordered monotonically).
    - **A5 Switch Speed (`Coherence 100%`):** *LTW ↔ Red Bird* reached `t80` in `4.4s` build / `7.0s` release (`±0.68 dB` gap); *Feel It Now* quiet ↔ peak was slow (`17.7s / 14.0s`) due to `1.0` history inertia. Test `Coherence 80–90%` (or brief coherence dip) and `-12/-6/0 dB` gain rungs for faster switching.
  - *Live Jam Portal path:* `javabot-cp`'s `MrtBridge` (`http://127.0.0.1:62422/api/message`) already bypasses CoreMIDI for `selectPreset` + `output_gain_db`; user's **Fishman Triple Play** hexaphonic MIDI pickup can feed clean velocity/density/polyphony straight into a lean Java portal to steer presets + fretboards without noisy audio pitch tracking.

- **`[Testing]` Bet 2 — Input Recalibration (`45–60%`) + Seeded 24-Clip & Dry-Guitar Audit:**
  - *`seed_sd` baseline (4 real seeds × 8 clips, `seed_sd_report.json`):* `StageAPlus_def` (`+0.1671` warm onset) vs `Stock_def` (`+0.1847`) paired diff `-0.0175` (`SE 0.0159, t = -1.10, CI [-0.046, +0.008], 4/8` wins — not statistically distinguishable); within-clip seed SD `0.031–0.033`. Full 24-clip stems run (`bet2`) currently executing; dry DI stratum awaits user's 8 takes.

- **`[Promoted — Stage 1 PASS]` Bet 3 — Guitar-Only Batch-2 Logit Guidance on the Already-Installed `.mlxfn` Export:**
  - *Stage 1 result (`bet3_stage1_report.json`, 172 renders, real seeds `42 & 1337`, knobs `0/0/0`):* **SMASHED every gate!**
    - `StageAPlus_s10` (`-1/-1`): warm onset `+0.1522` vs `+0.1071` (`+0.0452`, `t = +2.38`, `CI [+0.013, +0.082]`, **`7/8` clips**), drones dropped **`4/16 → 0/16`**, cross-key switch gain **`4.6×`** (`+0.041 → +0.187`), post-splice onset pref **`2×`** (`+0.034 → +0.069`), `div_1s` `0.39 → 0.56`, midrange guard `-1.67 dB` (`<= 2.0 dB` PASS).
    - `StageAPlus_s15` (`-1.5/-1.5`) & `split15` (`-1.5/0, cutoff=3`): warm onset `+0.1670 / +0.1621` (**BEATS `Stock_s10` `+0.1601`**, `7/8` clips, `CI` strictly positive!), `split15` full onset `+0.1817` (beats Stock `+0.1736`), post-splice onset pref `2.9×` (`+0.097`), and runs at **`24.1 ms/step` (`p95 = 24.9 ms` vs `40 ms` real-time budget)** on M5 Pro!
  - *Next step:* Bet 3 Stage 2 (test `s=1.0 / s=1.5 / split15` with active Role `3.6` + Style `1.4`, ear-audit renders blind vs batch-1, then either add a Guitar-Only Row-2 mode to local `Hello A2A.app` — controllable right from `MrtKnob.COARSE_STYLE / FINE_STYLE` via `MrtBridge`! — or distill into batch-1).

---

## Gated Training & Data Bets (Only If Bets 1–3 Route Here)

- **`[Idea]` Build-Leg Data Recovery (Promoted If Bet 1 Passes — or Immediately If Bet 1 Fails):**
  - *Context:* Stage A source tracks contain `102` rises `≥6 dB` (`~4,100` extrapolated across the 617h library), yet only `5` sit wholly inside a training slice (`0.14h` total). First step is **attribution** (vocals vs. bleed gate vs. slicing rule) before any new demixing. Improves *how transitions sound* when the style moves.

- **`[Idea]` Depth-Only LoRA Under Stochastic DAD (`dad_alpha = 0.95 / 0.90`, Gated on Bets 2 + 3):**
  - *Scope update:* Prior failed `dad < 1.0` runs were temporal adapters with 15% corruption or silent-keys shards; a clean depth-only DAD arm was never tested (needs explicit user exception to `AGENTS.md`). Run zero-cost archive pre-check first (`diag_position_bands.json` optimal-response formula at `0.96` vs `1.0`); if positive, test 3 × 13-min arms (`0.95`, `0.90`, control `1.0`), all evaluated at `1.0`. Include `--no-dropout` control on frozen trunk.

- **`[Idea]` Conditioning-Delta KL Anchor (Gated on Bets 2 + 3):**
  - *Hypothesis:* Keep depth-only LoRA + plain CE and add a KL penalty holding the adapter's logit shift to guitar-swap and knob changes equal to frozen Base. Well-posed where contrastive losses aren't, `0` at init, cost ~1.7–3.4× step time × 4 runs. Only worth running if Bet 2 proves a real deficit AND Bet 3 proves higher guitar response helps.

- **`[Idea]` Input-Robustness Training (Gated ONLY on Dry-Guitar-Only Deficit in Bet 2):**
  - *Hypothesis:* If Bet 2's deficit shows up exclusively on dry DI guitar (not demixed stems), train with input noise / coarser guitar RVQ dropout (as SingSong did, cutting isolated-input FAD `3.01 → 1.36`) — distinct from ruled-out *past-band-target* token dropout.

- **`[Idea]` Guidance-at-Deployment-Knobs Distillation Stage (Gated on Bet 3 Passing):**
  - *Hypothesis:* If Bet 3's batch-2 guitar-only guidance clearly wins blind, distill its guided logits into a short KL stage so the prebuilt batch-1 Hello A2A app gets the boost via the Input knob.

- **`[Idea]` Query-and-Key-Only Depth Adapter:**
  - *Mechanism:* At depth slot 0, attention has a single key, so restricting LoRA to attention `Q/K` leaves coarse RVQ level 0 mathematically identical to Stock while adapting levels 1–11. Check per-level response split first.

- **`[Idea]` Ground-Truth Demix Test & Keys-Ducking Relaxation + Role-Matched Solo Style:**
  - *Context:* `strict_clean_guitar` min-ensemble discarded energy accounts for ~4/5 of midrange keys ducking (`-0.41 dB/dB` vs guitar), and stage guitar carries 1–2 kHz drum bleed. Test on a synthetic ground-truth mix before any re-demix. Also consider role-matched style conditioning for solo-role training samples (currently all roles use full-band style).

- **`[Idea]` Era-Specific Adapters (2024–2025 Cotter Ellis vs. 2022–2023 Ben Atkind) & Improved Mirror Live Trial:**
  - *Context:* Improved Mirror (Hello A2A's shipped default) has never been evaluated here; try live with `MRT_LOG_STEP_STATS=1`. Era-specific adapters remain a fun future flavor once core bets conclude.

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
