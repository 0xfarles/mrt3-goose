# Research Possibilities — mrt3-goose

> [!NOTE]
> **Brainstorm Board Only — Not Settled Truth or Active Instructions.**
> Everything below is an exploratory hypothesis, architectural hunch, or potential experiment to investigate. Do **not** treat items here as verified recipes or mandatory rules. Promote an idea into `AGENTS.md`, configs, or production pipelines only after controlled empirical testing and ear-audits.

*Status tags:* `[Idea]` · `[Ready to Test]` · `[Testing]` · `[Promoted]` · `[Parked]` · `[Disproved]`  
*Last updated: 2026-12-28 (incorporated Claude's `HANDOFF_REVIEW.md` audit: Bet 3 closed, `div_2s` deprioritized, `--no-dropout` + build attribution queued)*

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

- **`[Ready to Test]` Build-Loss Attribution, Window-Level QA & Cotter-Era Adapter (`--no-dropout` Arm):**
  - *Build attribution first (`HANDOFF_REVIEW.md`):* `slicer.py` does NOT cut at transitions (it splits >240s stretches evenly), so longer slices alone won't recover builds. Count lost rising minutes by cause on Stage A stems first (fixed `-30 dBFS` vocal mask firing at loud peaks vs. whole-slice `red_min_worst_5s_coherence: 0.55` gate vs. 60s floor), then move QA/energy tagging from whole slices to 40s windows with track-relative thresholds.
  - *Clean Cotter benchmark & recipe:* Line-up note: `2024` (`audio/batch_2024`, 21 tracks) is **5-piece** (Cotter + Jeff Arevalo), whereas `2025–2026` is **4-piece** (Cotter solo, Jeff departed March 2025). Keep the 8 unseen-title songs (including `Fish In The Sea`) out of Cotter training, define a track-level Cotter holdout before slicing, test any new QA on Stage A stems first, and run **two arms on the same Cotter shards**: unchanged Stage A+ Depth-only recipe + **`--no-dropout`** (to test if frozen-trunk dropout caused the slight `Input 0.6` / early-token lag; evaluate at `Input 0.6` & `div_2s`).
  - *Improved Mirror Live Trial:* Hello A2A's shipped default still untested live with `MRT_LOG_STEP_STATS=1`.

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
