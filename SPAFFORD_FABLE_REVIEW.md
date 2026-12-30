# Spafford 2025–2026 V1: review of Q1–Q6

**Date:** 2026-12-29. **Answers:** `SPAFFORD_FABLE_DOSSIER.md` section 4. **Status:** advisory. Nothing in the repo was changed. Q2 and Q3 are traced through the code and backed by new measurements. Q1, Q4, Q5 and Q6 are kept short.

Every number below is teacher-forced and in float32 unless it is attributed to one of the project's free-running MLX benches. "First 10 s" means frames 0–250 of a shard, which is what the dossier's summary table measures. "Warm" means frames 250–500. "Held-out" means the five locked validation tracks of each band.

## 1. Bottom line

1. **Both anomalies come from the method, not from Spafford.** Any depth-only adapter trained with cross-entropy at knobs `(0,0,0)` on a frozen trunk shows them. On the same shards, five adapters (Spafford `drop0` and `drop1`, Cotter `drop0` and `drop1`, Combined) give the same audio-knob KL and the same entropy rise, whichever band they trained on. That rules out the corpus and dropout. No run on disk tests the 10% guitar mask, but the mechanism Q3.1 proposes for it does not match what the adapter does.
2. **Entropy inversion, exact cause.** The fine-tune's knob step is BASE's step plus the adapter's own reaction to it. BASE's step alone would sharpen the Spafford fine-tune by 0.046 nats. The adapter's reaction adds 0.078, which leaves the observed +0.031. The reaction has two main parts: it cancels 41% of BASE's step, and it adds an unstructured remainder that takes probability off the fine-tune's top tokens. The remainder is what flips the sign.
3. **Negative mask delta, exact cause.** Fine-tuning cut the useful part of the guitar response about threefold, while the size of the response fell only about 1.5 times because the frozen trunk produces it. The delta is negative on training shards as well as held-out ones, and stock BASE already has it at RVQ level 0. It should not be fixed: the only likelihood-consistent ways to make it positive are a smaller guitar response or a retrained trunk.
4. **The `audKL` floor is not a floor.** The adapter compresses the knob response. It keeps 60% to 75% of a small BASE response and 20% to 30% of a large one. BASE's response is large when the guitar is quiet, which is far more common on Spafford. In logit amplitude the fine-tunes keep 71% (Spafford) and 79% (Cotter); KL roughly squares that.
5. **Q2's `2×` and `2.5×`.** BASE's doubled shuffle and style-swap sensitivity on Spafford belongs to the five held-out tracks, not to the corpus. On a 24-track sample the shuffle delta is 0.088, against 0.063 for Cotter, and the style-swap delta is 0.011 against 0.025. Level and envelope mismatch explain about a tenth of the shuffle penalty. Only the doubled `audKL` is a corpus property.
6. **Fix.** No training change yet. The cleanest fix is the knob-delta KL anchor already on the research board, narrowed to the audio knob at γ = 0.75. Section 2.7 gives the exact loss and its measured end state. Before building it, run a zero-cost gate: the step-400 checkpoint keeps 87% to 89% of the CE gain and 48% to 64% of BASE's knob response, against 34% to 51% at step 2400, with almost no inversion. If it does not respond to `Input` better than step 2400 on the bench or by ear, the loss is inaudible and the question closes. I expect it to close. Options (a), (c) and (d) should not be run as fixes.
7. **Q1.** `Input` is the guidance-strength token, not a level control. Level is the separate `Input gain` control in dB. Spafford's guitar is not 4 dB quieter where it counts: the loud end matches Goose within 1 dB and the quiet end is 10 dB lower. Gain is a bigger lever than `Input`, and louder is safer than quieter. Do not normalise or jitter guitar level in training.
8. **Q4.** Make `drop0` the default now. It is better calibrated by 0.04 nats at equal CE on every shard tested. Write it into `AGENTS.md` after one more bench seed. More steps or more rank are not worth testing; fewer steps are.
9. **Q5.** About two thirds of what each band's adapter learns transfers to the other band unchanged. A dual-band adapter is a reasonable $1 test, but it will not improve responsiveness.
10. **Q6.** Build same-jam ladders from the training pool, ranked by level inside one jam rather than by vibe tag. The Spafford model is not more prompt-sensitive than the Goose ones, so expect the same size of lift as Bet 1. Section 3 lists five candidates from the Spafford index.

## 2. Deep trace: Q3 and Q2

### 2.1 What a depth-only LoRA can and cannot change

`MagentaRTA2A` reads 24 token channels per frame in its encoder: 12 style tokens, 8 guitar tokens, one role token and three knob tokens (`pack_encoder_inputs`, `src/mrt3_goose/tokenize/alignment.py:310`). Each knob is a discrete token (`discretize_cfg_token`, same file, line 239). The temporal decoder turns the encoder output and the band's own history into one 3072-dimensional vector per frame, written `h` here. The depth decoder receives `h` through `depth_input_adapter` (`third_party/magenta-realtime/magenta_rt/jax/model.py:234`) and predicts the 12 RVQ levels.

The `depth_decoder` LoRA touches 36 kernels inside the six depth layers and nothing else (`src/mrt3_goose/train/lora.py:156`). Under teacher forcing, `h` is therefore identical for BASE and for every depth-only fine-tune, at every knob and mask setting. So

`fine-tuned logits = BASE logits + D(h)`

where `D` is whatever the adapter adds. Guitar, style, role, knobs and history reach `D` only through `h`, and `D` was trained only on the values of `h` that occur at knobs `(0,0,0)` (`sample_training_guidance`, called at `src/mrt3_goose/train/dataset.py:649`). I used this directly: one trunk pass per condition, then one depth pass per adapter on the same `h`.

### 2.2 Entropy inversion: the exact cause

At audio knob `k` the fine-tune's logits are `BASE(k) + D(h_k)`. So its step from 0.3 to 1.4 is BASE's step plus the change in the adapter's own correction:

`fine-tune step = BASE step + ΔD`, where `ΔD = D(h at 1.4) − D(h at 0.3)`

The whole inversion is in `ΔD`. To show that, I built an oracle with `ΔD` set to zero: the fine-tune's logits at 0.3 plus BASE's step. Knobs are `(1.4, k, 3.6)`, on 12 Spafford and 19 Cotter held-out shards, first 10 s:

| Knob 0.3 to 1.4 | Entropy change | NLL change | KL moved |
| --- | ---: | ---: | ---: |
| Spafford BASE | −0.013 | +0.035 | 0.0455 |
| Spafford fine-tune, as trained | +0.031 | +0.041 | 0.0155 |
| Spafford fine-tune with `ΔD = 0` (oracle) | −0.046 | +0.076 | 0.0569 |
| Cotter BASE | −0.008 | +0.033 | 0.0259 |
| Cotter fine-tune, as trained | +0.028 | +0.042 | 0.0134 |
| Cotter fine-tune with `ΔD = 0` (oracle) | −0.029 | +0.060 | 0.0295 |

BASE's step on its own sharpens the fine-tune more than it sharpens BASE. The adapter's reaction adds +0.078 nats of entropy on Spafford and +0.057 on Cotter, which leaves the +0.031 and +0.028 the diagnostics report.

`ΔD` is not small. It is 0.27 logits rms on Spafford against 0.43 for BASE's step, and 0.21 against 0.37 on Cotter. The correction `D` itself is about 1.7 logits rms, so `ΔD` is a rotation of the correction by about 9 degrees on Spafford and 7 on Cotter, with little change in its size. It is specific to the audio knob. For the Spafford adapter, compared with `D` at `(0,0,0)`:

| Setting (style, audio, role) | Cosine with `D` at `(0,0,0)` | Projection onto it |
| --- | ---: | ---: |
| `(0,0,0)`, guitar masked | 0.989 | 1.023 |
| `(1.4,0,3.6)` | 0.998 | 0.998 |
| `(1.4,0.3,3.6)` | 0.995 | 0.984 |
| `(1.4,0.6,3.6)` | 0.988 | 0.969 |
| `(1.4,1.4,3.6)` | 0.961 | 0.927 |
| `(1.4,2.0,3.6)` | 0.930 | 0.893 |

Setting style to 1.4 and role to 3.6 leaves the correction where it was. Raising the audio knob moves it steadily.

To see what `ΔD` consists of, I fitted it with three shapes it could take and measured the entropy each part adds when applied on top of the oracle in turn (12 held-out shards per band, first 10 s):

| Part of the adapter's reaction | Spafford | Cotter |
| --- | --- | --- |
| Cancels part of BASE's step | 41% of the step, +0.028 | 32% of the step, +0.013 |
| Slightly relaxes its own correction and BASE's sharpness | 3% and 0.3%, +0.015 | 1% and 0.5%, +0.017 |
| Remainder with none of these shapes | 0.18 logits rms, +0.035 | 0.16 logits rms, +0.027 |
| Total | +0.078 | +0.057 |

Three things follow.

- **Damping does not cause the inversion.** A fine-tune that only damped BASE's step, the first row, would still sharpen as the knob rises (−0.019 and −0.016), more than BASE does.
- **The remainder flips the sign.** It is half or more of `ΔD`'s energy (51% and 63%). It lowers the logits of the tokens the fine-tune ranks highest. It also costs likelihood at 1.4 (+0.011 and +0.009 nats), where the damping row gains 0.046 and 0.029. Without the remainder the entropy change would be −0.003 and +0.001.
- **It is small in absolute terms.** The swing is 0.03 nats on an entropy of about 3.9.

As a check, the first-order identity `entropy change = −Cov_p(Δ, log p)`, taken under the fine-tune's distribution at 0.3, gives −0.024 for BASE's step and +0.057 for the three parts together on Spafford. That predicts +0.032 against the measured +0.031.

By RVQ level, BASE's sharpening with the knob sits almost entirely in level 1 (−0.128 on Spafford) and level 2 (−0.029). Level 0 already rises in BASE (+0.051). In the fine-tune level 1 flips to +0.025 and levels 2 to 11 rise by 0.012 to 0.053.

What the evidence rules in and out:

- **Not the corpus.** On Cotter's 19 held-out shards the entropy change is +0.028 for the Cotter adapter and +0.027 for the Spafford adapter, which never saw Goose. On Spafford's shards it is +0.031 for the Spafford adapter and +0.028 for the Cotter adapter. It is positive on 31 of 31 shards for every adapter, while BASE's own sign varies (positive on 8 of 31).
- **Not dropout.** `drop0` and `drop1` give +0.0313 and +0.0309.
- **The guitar mask is untested, and Q3.1's mechanism for it does not fit.** Every adapter on disk used `guitar_mask_prob = 0.10`, so no run isolates it. But the adapter has not learned a separate unconditional prior for a masked guitar: its correction with the guitar masked has cosine 0.99 with the unmasked one and is 2% larger. The other half of Q3.1 is right. The knob moves `h` to places the adapter never trained on, and its correction degrades there.
- **Not fully formed at step 400.** That statement in the dossier holds for the mask delta. The entropy change at step 400 is +0.006 on Spafford and +0.005 on Cotter. The remainder is already there (+0.029), but damping is 26% instead of 41%, and BASE's step sharpens the less-sharp step-400 model by more (−0.053). The ingredients are present at step 400; the visible sign change is not.

**Why the adapter reacts this way.** This part is inference.

- The audio knob moves `h` along a nearly fixed, low-dimensional direction. About a third of the displacement is one constant vector, the rest has an effective dimension of 5 to 6, and it is linear in the knob. Only about a third of it lies inside the 64 strongest directions of ordinary variation in `h`, so most of it is territory the adapter never saw.
- The nearest thing the adapter did see is the difference between real and masked guitar. The knob direction has cosine 0.4 to 0.5 with it in `h`, and BASE's knob step has cosine 0.47 with BASE's real-minus-masked step in logits. Along that trained axis the adapter cancels 21% to 24% of BASE's response, because likelihood wants less guitar response than BASE gives (section 2.3). Along the knob axis it does the same thing harder, and `ΔD` has cosine 0.48 to 0.56 with the adapter's reaction to real against masked guitar. That is the damping row.
- The remainder is extrapolation error. The adapter's boosts are fitted to the `h` values it saw. Moving `h` off them misaligns the boosts, and a misaligned peak loses more at its top than it adds elsewhere.

### 2.3 Negative plain mask delta: the exact cause

Take the logit difference between real and masked guitar and scale it by `λ`: `λ = 0` is the masked prediction and `λ = 1` is the real one. NLL along that line is a parabola to a good approximation, so

`mask delta = a − b/2`

where `a` is how much the guitar response points at the right answer and `b/2` is what moving the distribution by that much costs (it is close to the KL between the two predictions). The delta turns negative when `a/b` drops below one half. `a/b` is also the response scale that would minimise NLL. I scanned `λ` on 33 held-out and 33 training shards for Spafford and on 19 held-out shards for Cotter. The fitted `a − b/2` reproduces the measured delta to four decimals.

| First 10 s | Mask delta | `a` (useful) | `b/2` (price) | Best scale `a/b` |
| --- | ---: | ---: | ---: | ---: |
| Spafford BASE, held-out | +0.024 | 0.098 | 0.074 | 0.66 |
| Spafford fine-tune, held-out | −0.017 | 0.029 | 0.046 | 0.31 |
| Spafford BASE, training shards | +0.025 | 0.090 | 0.065 | 0.69 |
| Spafford fine-tune, training shards | −0.012 | 0.030 | 0.042 | 0.36 |
| Cotter BASE, held-out | +0.014 | 0.074 | 0.060 | 0.62 |
| Cotter fine-tune, held-out | −0.013 | 0.027 | 0.040 | 0.33 |

Fine-tuning cut the useful part by a factor of 2.8 to 3.4 and the price by only 1.5 to 1.6. Three things follow.

- **It is not a held-out artefact.** The delta is negative on shards the adapter trained on. Pooled over the 66 Spafford shards it is −0.014 ± 0.003, negative on 49 of 66. It is a cold-start effect: in warm frames it is −0.001 on both splits here and −0.002 to −0.003 in the archived full-frame diagnostic, with a best scale of 0.49. Real and masked guitar are then equally good predictors.
- **BASE over-responds too.** Its best scale is 0.6 to 0.8 everywhere. At RVQ level 0, the level that carries envelope and onsets, stock BASE on Spafford already predicts better with the guitar masked (−0.115 held-out, −0.088 training) while a wrong guitar costs it 0.28 to 0.63 nats. Fine-tuning halves that level-0 deficit (−0.064, −0.050). The sign of the average flips because levels 1 to 11 lose their benefit: from between +0.03 and +0.06 in BASE to between −0.006 and −0.019.
- **Why the useful part fell.** This is interpretation. The masked prediction improved more than the real one (0.386 against 0.345 nats). The adapter learned the band, so the guitar no longer has to reveal which recording this is. That fits the project's earlier finding that the tone gain is the same with real, shuffled or masked guitar. What is left of `a`, about 0.03 nats, is the moment-to-moment coupling. The price fell less because the response is made upstream in the frozen trunk and the adapter can only partly damp it.

What survives is the part that matters for playing: the penalty for a wrong guitar. The fine-tune keeps 73% to 82% of BASE's plain shuffle delta in the first 10 s and 77% to 86% in warm frames.

The Cotter bench shows the same cold-start pattern free-running. In its 0–15 s window `drop0` locks to onsets less than Stock (0.057 and 0.053 against 0.084 and 0.083). In its 15–45 s window they tie (0.104 and 0.097 against 0.089 and 0.101). The report has no paired test for the cold window.

**Do not fix the mask delta.** A negative delta means the model reacts to the guitar more than teacher-forced likelihood wants. Teacher forcing hands the model the true band history, which is exactly what it lacks on stage. Making the delta positive by likelihood training would mean a response two to three times smaller. A masked guitar is also never an input in batch-1 live play.

### 2.4 Q2.2: why `audKL` lands in the same place

Audio-knob KL from 0.3 to 1.4 at `(1.4, ·, 3.6)`, first 10 s, same shards for every adapter:

| Evaluated on | BASE | Spafford `drop0` | Spafford `drop1` | Cotter `drop0` | Cotter `drop1` | Combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spafford held-out (12 shards) | 0.0455 | 0.0155 | 0.0156 | 0.0176 | 0.0174 | 0.0162 |
| Cotter held-out (19 shards) | 0.0259 | 0.0126 | 0.0129 | 0.0134 | 0.0135 | 0.0128 |

The number after fine-tuning is set by the shards, not by the adapter. An adapter trained only on Goose compresses Spafford's response as far as the Spafford adapter does. So the dossier's 0.0173 against 0.0135 is not two bands meeting an architectural ceiling. It is one compressive map applied to two different starting values.

Per shard the map is `KL_FT ≈ 0.008 + 0.19 × KL_BASE` on Spafford (24 shards, r = 0.85) and `0.004 + 0.36 × KL_BASE` on Cotter (31 shards, r = 0.92). Pooled over 55 shards, `KL_FT` grows as `KL_BASE` to the power 0.6. The fifth of shards where BASE responds least (mean 0.014) keeps 63%. The fifth where it responds most (0.079) keeps 32%. The extremes are 77% at 0.003 and 19% at 0.110.

Guitar level in the window decides which shards respond strongly:

| Guitar RMS in the window | Shards | BASE `audKL` | Fine-tune `audKL` | Kept |
| --- | ---: | ---: | ---: | ---: |
| −47 to −30 dBFS | 8 | 0.071 | 0.022 | 31% |
| −30 to −24 dBFS | 9 | 0.053 | 0.019 | 37% |
| −24 to −20 dBFS | 21 | 0.025 | 0.013 | 52% |
| above −20 dBFS | 16 | 0.022 | 0.012 | 52% |

BASE's knob response is two to three times larger when the guitar is quiet but present. One Cotter shard with a digitally silent guitar is left out of the table; there BASE's response is small (0.017). Across the other 54 shards the correlation between log `audKL` and guitar level is −0.69.

Spafford's guitar is in the quiet state far more often. The median window level is −28 dBFS held-out and −26 on training shards, against −21 for Cotter. That is why BASE's `audKL` is twice as high on Spafford, and it holds for the corpus and not only the held-out tracks: 0.049 on 12 Spafford training shards against 0.026 on 12 Cotter training shards.

Most of what the fine-tune removes is BASE's large reaction to a quiet guitar. A band that keeps playing while the guitarist lays out is the right thing to have learned, and the project's three real drone faults all came on a sudden quiet guitar drop at `Input ≥ 0.9`. I would not count this part of the loss as damage. That is a reading, not a measurement.

Two more points put the size in proportion.

- **KL overstates the loss.** The fine-tune's knob step regresses on BASE's with slope 0.59 on Spafford and 0.68 on Cotter. In logit rms it keeps 71% and 79%. KL goes roughly with the square, and it is taken under a sharper distribution.
- **The slider still reaches BASE's response on Goose.** The Cotter fine-tune at `Input 2.0` moves exactly as far along BASE's direction as BASE does at 1.4 (projection 1.00, cosine 0.81). On Spafford's held-out shards `Input 2.0` gives 87% of it (cosine 0.77). As a rule of thumb the fine-tune's slider works at 60% to 65% of stock's sensitivity.

So there is no bottleneck in the sense Q2.2 asks about. The band prior does not override the trunk's `audio_cfg` direction. The adapter damps the depth decoder's reading of it, most strongly where BASE reacted most.

### 2.5 Q2 and Q2.1: why BASE looks twice as sensitive on Spafford

The dossier lists three BASE numbers that are 2 to 2.5 times higher on Spafford. They have different explanations. BASE never saw either band, so for BASE a sample of training shards is just a wider sample of the same corpus. Guided knobs, first 10 s, ± is the standard error across tracks:

| BASE probe | Spafford held-out (5 tracks) | Spafford training sample (24 tracks) | Cotter held-out (5 tracks) | Cotter training sample (26 tracks) |
| --- | ---: | ---: | ---: | ---: |
| Guided shuffle delta | +0.199 ± 0.041 | +0.088 ± 0.021 | +0.091 ± 0.057 | +0.063 ± 0.017 |
| Guided style-swap delta | +0.033 ± 0.012 | +0.011 ± 0.009 | +0.013 ± 0.016 | +0.025 ± 0.012 |
| KL moved by a style swap | 0.081 | 0.079 | 0.082 | 0.083 |
| `audKL`, 0.3 to 1.4 | 0.046 | 0.049 | 0.026 | 0.026 |

- **Shuffle delta (`2×`).** It comes from the held-out sets. On wider samples Spafford is 0.088 and Cotter 0.063, a gap of 0.025 ± 0.027. Inside Spafford's held-out set two of the five track pairs carry the number (Red's Jam with Duncan's Uncle as donor 0.31, America with Minds Unchained 0.24). Inside Cotter's, two of the five pairs are zero. With five fixed pairs per band, the spread between pairs (0.00 to 0.31) is larger than the gap between bands.
- **Q2.1, envelope mismatch.** It explains about a tenth. I replaced the donor with one scaled to the real guitar's level, and with one carrying the real guitar's loudness envelope, on 6 held-out shards per band. BASE keeps 87% and 91% of its shuffle penalty on Spafford, and 86% and 85% pooled over both bands (paired losses 0.017 ± 0.006 and 0.018 ± 0.008 nats out of 0.116). The penalty also does not grow with the level gap between the real and donor guitar (correlation −0.10 to −0.25 in all four shard sets). The rest is what the guitar plays and when.
- **Style-swap delta (`2.5×`).** Also the held-out set: 0.033 there against 0.011 on the wider sample, and Cotter goes the other way (0.013 against 0.025). How far a style swap moves the prediction is the same everywhere (KL 0.08). How much that move hurts depends on how different the donor's style is, which is a property of the donor pairing.
- **`audKL` (`2×`).** This one is real and corpus-wide. Section 2.4 explains it: quiet guitar.

None of the three needs Spafford's lower cross-stem bleed as an explanation. I did not test bleed directly.

### 2.6 Corrections to the dossier

- "Already fully formed by step 400" is true for the mask delta and false for the entropy inversion (+0.006 at step 400).
- "Zero overfitting" does not follow from validation loss below training loss: the two are computed on different role mixes and masks. Measured directly at step 2400, the CE gain is 0.366 on training shards and 0.325 on held-out shards, a gap of 0.041 ± 0.014. At step 400 the gap is 0.031. Small, not zero, and growing slowly.
- Q1 treats `Input 1.2` as a level control. It is not (section 3, Q1).
- "Spafford guitar sits 4.2 dB quieter" describes the median. The 90th percentile differs by 0.9 dB and the 10th by 10.6 dB.
- BASE's `2×` shuffle and `2.5×` style-swap sensitivity on Spafford, and the fine-tune's higher style-swap number in Q6, are properties of the five held-out tracks (section 2.5).
- Q5 compares Combined with pure Cotter on different validation sets. On the same 19 Cotter shards Combined's entropy is higher by 0.03 nats and its calibration is the best of all adapters.

### 2.7 Q3.2: the recommended fix

**Verdict on the four options.**

| Option | Verdict | Reason |
| --- | --- | --- |
| (a) `guitar_mask_prob` 0.10 to 0.0 | Not a fix | It can move `p0_mask` towards zero only by making the masked prediction worse. The knob settings are never seen in training either way, so the adapter's reaction to them stays an extrapolation. Removing the mask removes the one trained axis that resembles the knob, and nothing predicts which way that moves the extrapolation. It also weakens the mask token that batch-2 guitar guidance relies on. |
| (b) KL anchor on the knob response | The only one that acts on the cause | Specification below. |
| (c) CE at `audio_cfg` 0 to 1 | Harmful | The training target does not depend on the knob, so cross-entropy at a knob setting teaches the adapter to cancel BASE's knob step entirely. It would remove the inversion by removing the response. This is the mechanism behind the disproved wide-knob runs, in a smaller dose. |
| (d) LoRA on temporal cross-attention or input projection | Harmful | It changes `h`. That `h` equals BASE's is what keeps the trunk's reading of guitar and knobs intact, and the research board already records temporal adapters as costing about twice the guitar dependence per nat. |

**What to do now: nothing in training.** The free-running evidence does not show a deficit for the current recipe on its own band. On the Cotter bench `drop0` matches Stock in warm onset lock at `Input 1.2` (−0.004, t = −0.26) and at 0.6 (+0.015, t = 0.82), and in Bet 2 Stage A+ tied Stock at matched `Input 1.2` on 24 clips. The knob itself barely moves that metric: from 0.6 to 1.2 Stock gains 0.013 and `drop0` loses 0.006. One caution: lock does vary between adapters. Stage A+ run on Cotter-era clips it never trained on is 0.038 below Stock (t = −2.2), and `drop1` is 0.059 below `drop0`.

**The gate that decides whether to build anything.** Checkpoints already on disk trace out the trade between tone and steering. Twelve held-out shards per band, first 10 s, Spafford / Cotter:

| Variant | CE gain kept | `audKL` kept | Knob amplitude kept | Entropy change |
| --- | ---: | ---: | ---: | ---: |
| Step 2400 (installed) | 100% | 34% / 51% | 71% / 79% | +0.031 / +0.028 |
| Step 2400 merged at 0.75 strength | 93% | 40% / 56% | 75% / 82% | +0.021 / +0.019 |
| Step 2400 merged at 0.50 strength | 73% / 74% | 52% / 65% | 82% / 87% | +0.010 / +0.011 |
| Step 800 | 94% | 38% / 55% | 74% / 81% | +0.022 / +0.020 |
| Step 400 | 87% / 89% | 48% / 64% | 79% / 85% | +0.006 / +0.005 |
| BASE | 0% | 100% | 100% | −0.013 / −0.008 |

Step 400 gives up 0.045 nats of tone and recovers a good part of the steering, with the inversion gone. It beats merging at half strength, which loses twice as much tone for the same steering. If step 400 does not respond to `Input` audibly better than step 2400, nothing a training fix adds on this axis will be audible either. That is experiment 1 in section 4. If it does respond better, ship the earlier checkpoint first, since that is free, and build the anchor to get the tone back.

**The fix to build if the gate passes: a knob-delta KL anchor on the audio knob.** This is the board's existing "Conditioning-Delta KL Anchor" idea, narrowed to the one knob that is damaged and given a target below BASE's full step. It keeps the depth-only LoRA and the plain CE at `(0,0,0)` exactly as they are, and adds one term that tells the adapter what its reaction to the knob must be.

For a training window `x`, form two copies in which only the three knob tokens differ: `x_lo` at `(1.4, 0.3, 3.6)` and `x_k` at `(1.4, k, 3.6)` with `k` drawn from 0.6, 0.9, 1.2 and 1.4. Write `z_θ` for logits with the LoRA on, `z_0` for logits with it off, and `sg` for stop-gradient.

`target = softmax( sg[z_θ(x_lo)] + γ · ( z_0(x_k) − z_0(x_lo) ) )`

`loss = CE(z_θ(x)) + λ · mean KL( target ‖ softmax(z_θ(x_k)) )`

The softmax runs per RVQ level over that level's 1,024 valid tokens. The mean runs over valid frames and levels of windows whose guitar is not masked. Start with `γ = 0.75`. `λ` is uncalibrated: start at 1.0 and raise it if the check below fails.

In the terms of section 2.2 this sets `ΔD = −(1 − γ) × BASE's step`: the damping row stays, at a chosen strength, and the remainder goes. Its end state is the oracle of section 2.2 scaled by `γ`, which I measured:

| `γ` | Spafford: entropy change / NLL change / KL | Cotter: entropy change / NLL change / KL |
| --- | --- | --- |
| Fine-tune as trained | +0.031 / +0.041 / 0.0155 | +0.028 / +0.042 / 0.0134 |
| 0.50 | −0.017 / +0.025 / 0.0119 | −0.012 / +0.023 / 0.0067 |
| 0.75 | −0.029 / +0.047 / 0.0290 | −0.020 / +0.039 / 0.0158 |
| 1.00 | −0.046 / +0.076 / 0.0569 | −0.029 / +0.060 / 0.0295 |
| BASE, for reference | −0.013 / +0.035 / 0.0455 | −0.008 / +0.033 / 0.0259 |

- **`γ = 0.75`** makes the knob sharpen again. It moves 1.2 to 1.9 times as much probability as the fine-tune moves today, for about the likelihood cost the fine-tune already pays.
- **`γ` near 0.6 to 0.7** keeps today's damping and only removes the remainder. Entropy then falls by 0.019 and 0.016, and raising the knob costs about 0.01 nats less than it does today (+0.030 against +0.041 on Spafford). This is the fallback if 0.75 shows drone flags.
- **`γ = 1.0`** overshoots. The fine-tune's distribution is sharper, so the same logit step moves more probability than it does in BASE and costs about twice BASE's NLL. `γ ≈ 0.9` would match BASE's KL.

Code changes, for the implementing session:

- `src/mrt3_goose/train/loop.py`, `_micro_loss_fn` (line 494): after the existing `teacher_forced_forward` call, build `src_lo` and `src_k` by overwriting channels 21 to 23 of `src_b`. Take the token ids from `discretize_cfg_token` instead of computing them by hand, and unit-test the overwrite against `pack_encoder_inputs`.
- Run `teacher_forced_forward` (`forward.py:433`) on `src_lo` and `src_k` with `lora_params=lp`, and on both with `lora_params=None`. `ForwardOutputs.depth_logits` already carries the logits. Apply `jax.lax.stop_gradient` to everything except `z_θ(x_k)`.
- The guitar-mask flags come from `sample_training_guidance` (`dataset.py:649`). Carry them into the batch so masked windows can be skipped.
- Compute the KL in float32. BASE's knob step is 0.4 logits rms, and bfloat16 forward passes carry noise of roughly a tenth of that. Check `anchor_kl` on one batch against a float32 reference before a full run.
- New `loop:` config fields, off by default so today's runs stay bit-identical: `anchor_weight: 0.0`, `anchor_gamma: 0.75`, `anchor_lo: [1.4, 0.3, 3.6]`, `anchor_audio_values: [0.6, 0.9, 1.2, 1.4]`. Log `anchor_kl` to `metrics.jsonl`.
- Unit test: with LoRA `B = 0` and `γ = 1` the anchor term is exactly zero. With `γ < 1` it is positive at initialisation by design.
- Success check: `anchor_kl` under 0.001 by the end of training. By my estimate from section 2.2 it starts near 0.002 to 0.003 and would drift to about 0.006 if the term had no weight. If it is not under 0.002 by step 400, raise `λ` to 4, then 16.
- Cost: four more forward passes per step. Written naively that is 4 to 5 times today's step time. Sharing the two extra trunk passes between the LoRA-on and LoRA-off depth passes, which is valid because `h` is the same for both and `ForwardOutputs.temporal_outputs` is already returned, brings it near 3 times. At about 20 minutes per 2,400 steps today that is 60 to 100 minutes of A100.
- Read strictly, `AGENTS.md` section 5 forbids feeding non-zero knobs in training. That rule was written for cross-entropy at wide knob ranges, which flattens the response. The anchor does the opposite, but it still needs an explicit exception line before it is run.

Failure modes to watch:

- **Drone on a sudden guitar drop.** The anchor restores commitment at high `Input`, which is where all three real drone faults occurred, and section 2.4 shows the fine-tune currently suppresses exactly that region. Count flags at `Input 1.2` on clips with a quiet drop.
- **Over-sharpening.** If entropy at `Input 1.4` falls more than about 0.03 nats below entropy at 0.3, `γ` is too high. The `c15` run showed what over-sharpened entropy sounds like on solo keys.
- **Tone cost.** Plain held-out CE must stay within 0.01 nats of the control run. If it does not, the adapter is spending capacity on the anchor.
- **Leak into style and role.** Those responses are in better shape today: `styKL` keeps 69% to 73% of BASE in the dossier's table. Check that it does not fall.
- **Checkpoint selection.** Keep choosing `lora_best` by CE at `(0,0,0)`. The anchor KL must not enter it.

## 3. Short answers: Q1, Q4, Q5, Q6

### Q1. Guitar level and input gain

**`Input` is not a level control.** `Input` in Hello A2A is `A2aParamCfgAudio`, labelled "Input strength" (`ui/src/sections/GenerationSection.tsx:50`). It sets the guidance token of section 2 and does not scale the signal. Level is `A2aParamInputGainDb`, labelled "Input gain": −24 to +24 dB in 0.5 dB steps, applied to the guitar before the encoder with a hard clamp at ±1 (`HelloA2aProcessor.mm:1525-1528`, range at `HelloA2aController.mm:55`). So `Input 1.2` cannot over-drive Spafford in the level sense.

**Lower `Input` on Spafford is still worth an ear test, for a different reason.** The knob bites hardest when the guitar is quiet: about 3 times harder for BASE and 1.8 times for the fine-tune, comparing passages below −30 dBFS with passages above −20 (section 2.4). Spafford-style playing is quiet far more of the time, and the drone faults on record came on quiet drops at `Input ≥ 0.9`. On the Cotter bench `drop0` loses nothing between `Input 1.2` and 0.6. So trying 0.7 to 1.0 costs nothing measurable.

**No level offset is needed at the loud end.** From the dossier's own table, Spafford's 90th-percentile guitar level is −19.4 dBFS against −18.5 for Goose. The median is 4.2 dB lower because the 10th percentile is 10.6 dB lower: this guitarist lays out and comps quietly far more often (6% of frames above −20 dBFS against 33%). If your loud playing sits where it does for Goose, it already sits where Spafford's loud playing does.

**Gain is the bigger lever, and louder is safer than quieter.** I re-encoded the guitar at −12, −6 and +6 dB on 12 held-out shards. At live knobs, ±6 dB moves the fine-tunes' prediction by KL 0.034 to 0.041 in the first 10 s. The whole `Input` sweep from 0.3 to 1.4 moves it by 0.013 to 0.016. That is 2.5 times as much, and 1.4 to 1.5 times in warm frames. By likelihood +6 dB is free (+0.001 ± 0.008 nats) and −6 dB costs 0.010 to 0.019 (0.019 ± 0.003 in warm frames). Nothing here supports turning the guitar down.

**Is guitar level a dynamic-lift cue?** Not that teacher forcing can show. The predicted band level, read from a level-0 loudness table, moves by less than 0.1 dB for ±12 dB of guitar gain, because the band's own history pins its level. Gain changes which tokens are chosen, not how loud the next frame is. Whether that compounds into audible lift over a free-running phrase is what experiment 2 measures.

**Normalisation or jitter in training: neither.** Per-slice RMS normalisation would erase the between-slice differences that separate laying out from leading, and section 2.4 shows the trunk treats a quiet guitar as its strongest cue. Random ±4 dB jitter cannot make the frozen trunk level-invariant. With a depth-only adapter it can only teach the adapter to discount level-dependent features, which means less response. A level mismatch belongs at the input, as one `Input gain` setting per rig. For a two-band corpus, leave both bands alone: their loud ends already match.

**Ten-minute ear test.** Loop one guitar phrase into the Spafford model. Compare `Input gain` at −6, 0 and +6 dB with `Input` at 1.2, then `Input` at 0.8 and 1.2 with gain at 0. Then drop to near silence for 20 seconds and listen for whether the band holds the groove.

### Q4. `drop0` as an invariant, and step or rank scaling

**Make `drop0` the default now.** The two adapters are nearly the same object (weight cosine 0.996 on both bands) and their CE differs by 0.001 nats. The entropy gap the dossier noticed is a calibration gap. On held-out shards the excess of NLL over entropy is 0.020 for Cotter `drop0` and 0.058 for `drop1`, and 0.028 against 0.070 on Spafford. `drop0` has the higher entropy on 31 of 31 shards. `drop1` is over-confident by an extra 0.04 nats, which is what training on dropout-noised frozen features and running without the noise should produce. No regularisation benefit shows up in exchange. The free-running bench points the same way at one seed: +0.059 warm onset lock at `Input 0.6` (t = 2.7, 8 of 10 clips) and 0 against 1 drone flags.

**Write it into `AGENTS.md` after one more seed.** With weights 99.6% alike, a bench gap that large needs replication. The bench CLI defaults to seeds 42 and 1337 and the report holds seed 42 only. `configs/train_lora_default.yaml:81` still has `dropout_enabled: true`.

**More steps or rank: no.** CE improves by 0.004 nats over the last 800 steps while the train-to-held-out gap grows (0.031 to 0.041) and the knob response keeps eroding. Rank is not binding: the trained update has an effective rank of 9 to 12 in the query, key and FFN kernels and 23 to 27 in the value and output kernels, out of 64. The direction worth testing is fewer steps (experiment 1).

### Q5. Dual-band adapter against standalone adapters

**A zero-training pre-check is done.** CE gain over BASE on held-out tracks, first 20 s:

| Evaluated on | Own-band adapter | Other band's adapter | Combined Ben+Cotter |
| --- | ---: | ---: | ---: |
| Cotter held-out (19 shards) | 0.390 | 0.275 (Spafford), 70% | 0.379, 97% |
| Spafford held-out (12 shards) | 0.337 | 0.204 (Cotter), 61% | 0.232, 69% |

About two thirds of what an adapter learns is shared between the bands. The weights agree: the Spafford and Cotter adapters have cosine 0.39, and 0.52 at step 400, so the shared part is learned first. The band-specific third is 0.11 to 0.13 nats.

**Judgment.** A Spafford+Cotter adapter should land within 0.01 to 0.02 nats of each standalone adapter and be better calibrated, as Combined is against pure Cotter. It will not improve responsiveness: section 2.4 shows the knob response is the same for every adapter on the same shards. Expect a small identity blur. On the bench Combined sits at 95% of pure Cotter's Cotter-centroid cosine (0.618 against 0.652).

**The specific risk is a level shortcut.** Spafford's guitar is quiet and sparse, so a dual-band adapter can learn "quiet guitar means Spafford voicing" and stop reading the prompt.

**Quick falsifiable test.** Train one arm with the same recipe on both shard directories and both holdout lists, 4,000 steps (about 35 minutes of A100, roughly $1). Evaluate held-out CE per band against the standalone adapters, then bench with crossed prompts: Cotter guitar with a Spafford prompt, and the reverse. Kill it if either band's CE is more than 0.02 nats worse than standalone, if the band-centroid margin falls below 90% of standalone, or if identity follows the guitar instead of the prompt on more than 3 of 10 crossed clips.

### Q6. Spafford `Accomp Only` ladders

**The premise needs a correction.** The fine-tune's higher style-swap number on Spafford (+0.0247 against +0.0152 to +0.0207 for Goose models) comes from the five held-out tracks. On a 24-track sample it is 0.015 ± 0.005, against 0.021 ± 0.005 for the Cotter adapter on its own 26-track sample. How far a style swap moves the prediction is the same for both models: KL 0.055 to 0.057 on all four shard sets, about 70% of BASE's. So Spafford has no extra prompt sensitivity to exploit, and no less. Expect the size of lift Bet 1 measured on Goose, +3.1 to +4.1 dB from same-jam training-pool ladders.

**Design rules, carried over from Bet 1.**

- Take all rungs from one jam in the training pool. Key, tempo and timbre then stay fixed and only intensity moves. Held-out prompts lifted less, and one inverted.
- Rank rungs by level inside the jam, not by vibe tag. Of the 1,649 guitar-free windows in the Spafford index, 967 are tagged `peak` and 57 `quiet`, and only 13 of the `quiet` ones have active keys. The tags cannot order a ladder.
- Require `keys_active = 1`, and keep `high_pct` at or below the jam's median on the quiet rung. Cymbal wash in a quiet window is what inverted the Factory Fiction ladder.
- Space rungs at least 2.5 to 3 dB apart and check the order with `scripts/verify_glide_order.py`.
- Park on a middle rung. A `peak` prompt leaves the guitar no headroom to push the band.
- Keep the single-prompt gain ladder (−12, −6, 0 dB) as the control, and set the glide period near 120 s to cover the 4 to 18 s switch lag.

**Candidates.** Picked automatically from `data/prompt_index_spafford.sqlite` by those rules. They are not ear-checked.

| Jam | Rungs: slice, start, level | Tempo | Note |
| --- | --- | --- | --- |
| Armageddon 2025-12-06 | `s005` at 195.4 s (−25.6), 181.1 s (−23.7), 33.5 s (−21.5), 126.1 s (−19.4 dBFS) | 128 BPM | One slice, keys forward, very tonal. The dark-to-groove candidate. |
| Ghostbusters 2025-10-25 | `s004` 128.7 s (−23.1), `s004` 103.6 s (−20.9), `s005` 53.2 s (−18.4), `s003` 88.8 s (−15.8) | 113–117 BPM | Steady tempo, 7 dB span. |
| The Other One 2026-01-14 | `s011` 46.3 s (−25.0), `s006` 181.2 s (−21.9), `s006` 115.6 s (−18.9), `s010` 123.7 s (−15.7) | 122 BPM | Widest span, 9 dB. The top rung is at 134 BPM, so check it. |
| Bee Jam 2025-04-15 | `s010` 40.6 s (−21.8), `s010` 28.1 s (−19.0), `s006` 13.1 s (−16.3), `s009` 40.4 s (−13.5) | 122–128 BPM | Loudest top rung of the five. |
| Soundcheck Jam 2025-07-18 | `s004` 30.6 s (−21.6), `s008` 25.7 s (−19.8), `s005` 18.1 s (−17.4), `s009` 95.5 s (−15.2) | 134–141 BPM | Lowest high-band share, so the darkest. Also the fastest. |

## 4. Top-3 next experiments, ranked

| # | Hypothesis | Exact one-variable change | Predicted metric and ear outcome | Cost | Kill criteria |
| --- | --- | --- | --- | --- | --- |
| 1 | The last 2,000 steps buy tone and cost steering. If the lost steering is audible, an earlier checkpoint responds to `Input` better. | Checkpoint step only. Export `cotter26_depth_r64_drop0/checkpoints/lora_step_000400.safetensors` at 8-bit with `scripts/run_export.py`, add two arms for it (`cfg_audio` 0.6 and 1.2) to `ALL_ARMS` in `scripts/bench_cotter2026.py:65` and to the pairs list near line 498, and run seeds 42 and 1337. Cotter is used because its other arms are cached and the mechanism is the same on both bands. | Measured, teacher-forced: 89% of the CE gain, 64% against 51% of BASE's knob KL, entropy change +0.005 against +0.028. If the hypothesis holds, free-running: the lift in warm onset lock from `Input 0.6` to 1.2 is at least 0.02 larger than step 2400's (−0.006), cold-window lock moves towards Stock's 0.084 from 0.055, and Cotter-centroid cosine drops by no more than 0.03. By ear: a livelier slider, slightly less Cotter in the tone. My expectation: no difference outside noise, since Stock's own lift is +0.013. | $0 cloud. About 10 minutes of export and under an hour of bench for both seeds. | Step 400's `Input` lift and cold lock within ±0.015 of step 2400's: the steering loss is inaudible. Keep step 2400 and close the anchor idea. Step 400 ahead on both but more than 0.03 behind on centroid cosine: ship nothing yet and build the anchor of section 2.7. |
| 2 | Guitar level is a stronger live lever than `Input` strength, Spafford needs no gain offset, and level is not what drives the band's dynamics. | `Input gain` only: −6, 0 and +6 dB on the Spafford model at `Input 1.2`, with `Stock_in12` at 0 dB as the reference. Needs a Spafford bench config (10 clips from the five holdout tracks) and a per-arm guitar gain with a ±1 clamp. | Measured, teacher-forced: ±6 dB moves the prediction 2.5 times as far as the whole `Input` slider, +6 dB is free and −6 dB costs 0.02 nats. Predicted, free-running: band output level changes by under 1 dB per 6 dB of guitar, warm onset lock stays within ±0.02 across gains, and there are no drone flags at +6 dB. By ear: a change of feel, not of loudness, and the band holds the groove through a 20-second guitar drop. | $0 cloud. About 1.5 hours including the new config (4 arms, 10 clips, 2 seeds). | Band level moves 1.5 dB or more per 6 dB: level is a real dynamic cue, so never normalise it and treat gain as a performance control. One gain ahead on lock by more than 0.03 with a confidence interval clear of zero: make it the preset. Drone flags at one gain only: avoid that setting. |
| 3 | Two thirds of each adapter is shared, so one dual-band adapter matches both standalone adapters, and the prompt rather than the guitar's level selects the band. | Training corpus only: Spafford and Cotter 2026 shards together, same recipe, `drop0`, 4,000 steps. | Measured pre-check: cross-band transfer of 61% to 70%. Predicted: held-out CE within 0.02 nats of each standalone adapter, calibration gap near zero, band-centroid margin at 95% of standalone, identity following the prompt on crossed clips, knob response unchanged. By ear: the same pocket, slightly less distinct tone. | About $1 of A100 (35 minutes of training plus diagnostics) and 1.5 hours locally for export and two benches. | CE more than 0.02 nats worse on either band, centroid margin below 90%, or identity following the guitar on more than 3 of 10 crossed clips. |

Run the second seed for `drop0` against `drop1` together with experiment 1. It uses the same bench.

## 5. For the implementing session

Nothing below was changed by this review.

- **`USER_TODO.md`, Spafford playtest item.** Keep the `Input 0.8–1.0` against 1.2 comparison but change the reason: the knob bites hardest on quiet passages, and it is not a level trim. Add a comparison of `Input gain` at −6, 0 and +6 dB.
- **`configs/train_lora_default.yaml:81`.** Set `dropout_enabled: false` as the default. Add the `AGENTS.md` line after the second seed.
- **`RESEARCH_POSSIBILITIES.md`.** Update the "Conditioning-Delta KL Anchor" entry: narrow it to the audio knob, add the measured end states (the `γ` table), note that `γ = 1` overshoots, and replace its gate with experiment 1. Add three entries: early checkpoint as the tone-against-steering trade, with merge strength measured and dominated; input gain as a live lever; and quiet guitar as the explanation of BASE's knob response.
- **`scripts/diag_post_train.py`.** Report the excess of NLL over entropy, and the knob-step regression slope next to `audKL`, which squares the amplitude. Give per-track standard errors. Draw shuffle and style donors from a training-shard sample as well as from the five-track validation ring.
- **Bench.** Add a per-arm `guitar_gain_db` with a ±1 clamp, mirroring `HelloA2aProcessor.mm:1525-1528`. Create a Spafford bench config. Add a paired test for the cold window.
- **Dossier.** Apply the corrections in section 2.6 if it stays in the repo as a reference.

## Appendix A. What was run, and limits

Four read-only runs on this Mac. They wrote no files.

- **Run 1.** Spafford only. BASE and the `drop0` adapter at steps 2400 and 400. Nine knob settings on 12 held-out and 4 training shards. Real, masked and shuffled guitar with a `λ` scan on 33 held-out and 33 training shards.
- **Run 2.** Both bands. BASE and five adapters on 19 Cotter and 12 Spafford held-out shards, and BASE with the own-band adapter on 12 training shards per band. Guitar re-encoded at four gains, and donors matched for level and for loudness envelope, on 6 held-out shards per band.
- **Run 3.** Guided shuffle and style swap for BASE and the own-band adapter on 33 held-out and 33 training shards for Spafford and 19 and 33 for Cotter. Merge strengths 0.5 and 0.75 and checkpoints at steps 400 and 800 on 12 held-out shards per band.
- **Run 4.** The decomposition of `ΔD` in section 2.2, on 12 held-out shards per band, with the step-400 Spafford adapter as a third case.

Method. One trunk pass per condition on the first 500 frames (20 s) of each shard, or 250 frames in runs 3 and 4, then depth passes on a subset of those frames: all of frames 0–50 and every second frame after that. Role `bass+drums+other`, style depth `k = 4`, `dad_alpha = 1.0`. Trunk weights were cast to float16 to fit in memory and the depth decoder stayed in float32. In frames 0–50, where every frame is used, results match the archived float32 diagnostics to four decimals. Elsewhere they differ by up to 0.01 nats in absolute CE and 0.005 in deltas because of the frame subset. Run 3 reproduces the dossier's `g_shuf` and `g_style_swap` to within 0.006. Re-encoding an unmodified guitar reproduces the stored level-0 tokens on 99.5% of frames, and the KL between the two is under 0.001.

Limits.

- Everything is teacher-forced and covers the first 10 to 20 s of a shard, so it leans towards cold start.
- Each band's held-out set is five tracks. Standard errors across shards overstate the precision; errors across tracks are given where a claim depends on them.
- I rendered no audio. Every statement about free-running behaviour cites the project's benches or is marked as a prediction.
- The 10% guitar mask was not ablated. Every adapter on disk used it.
- The loudness table explains 62% of frame-level variance in band level. It is a proxy.
- My first run overlapped the Cotter MLX bench on this machine. `mean_render_sec` for `Cotter26_drop0_in12` (39.3 s) and `Combined_in12` (49.8 s) is inflated by that. The audio metrics are seed-deterministic and unaffected.
