# MRT3 Jam Engine • Research log

*Opened December 31, 2026 · Practice Studio and mrt3-goose*

> Imported from Daniel’s Astra conversation. Entries 01–12 preserve the handoff as written. See [entry 13](#guide) for the local follow-up and [the brainstorm board](RESEARCH_POSSIBILITIES.md) for current status.

The musical goal is to take a jam somewhere genuinely different while staying in time, keeping the harmony intelligible and leaving the guitar room to influence what happens next. A quiet change of groove can be as successful as a big peak.

> The listening question is “Did the band make me want to play a different phrase?” Then ask “When I changed my phrase, did the band respond?”

This is a running record of ideas, checks and decisions. Fable’s research was still underway at the first entry. No new audio trials, training runs or hardware measurements are claimed here. The transition miner was proposed and had not started at the last update.

## 01 • Give the band somewhere to go

Idea from Daniel’s jam sessions. Turning up temperature or Top-K can produce less coherent playing. We want the band to settle into a different musical idea and stay there long enough for a guitarist to answer it. Keep three questions separate.

| Question | What to listen for |
| --- | --- |
| Can the band inhabit a different groove? | At the same tempo, harmony and perceived loudness, listeners distinguish two sustained arrangements by feel, density or instrumentation. |
| Can it get there musically? | The band prepares the change, arrives when intended and settles instead of wandering straight back. |
| Can I still direct it? | An unexpected guitar phrase or rest changes the band’s response even when the destination stays fixed. |

Priority for the corpus miner. Collect transitions that move sideways as well as up and down. A tight, clipped pocket opening into a spacious half-time feel can have little change in average level. A search dominated by decibel increases could miss precisely the changes Daniel wants.

## 02 • First experiment before training

Proposed. Start with the same s0400 model, role, guidance, sampling settings and a steady harmonic bed. Choose two contrasting style prompts, A and B, with comparable energy. Hold the FM9 automation fixed. Use matched random seeds across each comparison and repeat with several seeds. Keep the generated band isolated for evaluation.

| Run | Change only this | What it tests |
| --- | --- | --- |
| Fresh A versus fresh B | Start separate sessions with the two prompts. | Can the model produce distinct destinations on this bed at all? |
| Stay A versus A → B | Begin with identical history. Keep A or switch abruptly to B. | Does the live switch move toward the fresh-B reference? |
| A → B step versus A → B morph | Use the same arrival time. Compare a step, direct interpolation and a mined prompt trajectory. | Does the path improve preparation or settling? |
| Full versus sparse bed | Repeat with the same chord changes and fewer rhythmic attacks, then separately vary bed send level. | Is the backing input holding the band in the original pocket? |
| Guitar A versus B | Keep the bed and planned change fixed. Swap two level-matched guitar rhythms or insert a rest. | Does the band still listen while changing? |

Listen blind at matched playback loudness. Also retain unmodified outputs to measure actual dynamics. Mark the first convincing change, the duration of the new feel and whether the guitarist would keep playing. Include one same-prompt repeat to estimate natural variation. A natural swell in the stay-A run cannot establish a cue response.

How to act on the result. If fresh A and B sound alike, investigate prompt selection, input balance and model sensitivity first. If they differ and a live switch stalls, test prompt timing and persistence. If thinning the bed unlocks movement, explore a separate harmonic control path. If the band changes but ignores the guitar, prioritize live response before adding more automation.

## 03 • Preserve the route through a transition

Addendum for Carbon’s corpus handoff, proposed before processing. Tag preparation, landing and outcome separately. Keep fills that return to the original groove, ordinary boundaries, false peaks, gradual changes and examples with no clear preparation. Keep source sample times and variable-length context, including 16 bars or more for long builds.

- Capture before-and-after descriptions of groove, feel, activation by stem, rhythmic density, space, harmonic movement and energy. Flag uncertain demixing and meter. Save raw measurements alongside normalized values.
- Keep a separate index of time-stamped 768-dimensional MusicCoCa embeddings before quantization where available. Store encoder revision, source mix, window start and end, beat position, level handling and actual quantized tokens. The current 10-second windows and 5-second hop provide a baseline. Treat short fills as separate events since a long style window can blur their timing.
- Store style and arrangement curves on the same beat grid with independent playback offsets. Preserve the difference between features measured from a recorded outcome, controls the live player can supply, and future information known to a scheduled arrangement.
- Locate comparable-energy pairs with contrasting rhythm or texture. Record how often each occurs by show and song. Keep holdouts isolated. An automatic tag remains provisional until reviewed.

Prompt and cue interaction. Compare a static prompt, moving prompt only, cue only and both together. Test prompt leads of 0, 2, 4, 8 and 16 beats with an unchanged control. Do not assume the best lead is constant across prompts or tempos. Pre-Swell currently acts when a section is queued. Record actual dispatch time relative to the intended beat.

## 04 • Let Practice Studio remember the jam

Longer-term hypothesis. Build a graph whose nodes describe stable musical states and whose directed edges represent observed changes. Start with a small, ear-verified catalog. Save dwell time, transition duration, preparation and destination, confidence, and the number of independent performances supporting each edge. Avoid treating a sparse sample as a rule about which changes are possible.

| Control | Proposed musical effect |
| --- | --- |
| Exploration | Choose a nearby feel or a much more distant one. |
| Persistence | Give an idea more or less time to develop. |
| Volatility | Ease into the next pocket or pivot quickly. |
| Initiative | Let the band suggest changes more often or wait for the player. |
| Return probability | Revisit an earlier feel in this jam, retaining a memory of what preceded it. |

Player experience. Save a pocket when it works. Wander away, then ask the band to revisit its feel with fresh playing. Let a pedal hold a build, change its destination or release it onto a future downbeat. An optional arrangement lane can specify destinations while leaving the paths open. Measure how often the band produces a recognizable return without simply repeating itself.

## 05 • Fable’s interim findings and independent checks

Source baseline. Google’s MRT3 model card, technical description and upstream source at 2adbefa. Checks below concern the published source. The private checkpoint and the installed app build have not been inspected here.

### A. Time and musical memory

Confirmed. The model card gives maxima of 40 seconds of past input and 20 seconds of past output. At 120 BPM in 4/4 a 16-bar build lasts 32 seconds. That fits the input horizon and exceeds the stated output horizon. Neither limit establishes how well the model can sustain a musical intention. The 320 ms prediction offset is separate.

Correction. The training dropout schedule cannot establish a cutoff of a few hundred milliseconds at playback. The MLX implementation accepts a runtime alpha. At alpha 1.0, the distance-weighting formula gives a multiplier of one. Treat external planning as a practical way to specify an arrival and allow the player to change it.

Test. Compare a one-time instruction, an ongoing countdown and a countdown with a destination. Vary tempo to separate elapsed seconds from musical bars. Shift the requested landing one bar later while holding the groove fixed. Does the preparation move with it?

### B. Temporal-to-depth interface

Confirmed correction. The MLX decoder takes a mean over the previous frame’s output RVQ embeddings. The style branch sums the MusicCoCa level embeddings. These operations serve different paths.

Lead. The temporal output h_t seeds each frame’s depth generation. Try a gated residual there as a low-complexity comparison. It can influence subsequent frames through generated tokens. It does not directly rewrite the temporal attention history for that step. Test one shared branch against each band’s s0400 adapter separately before assuming transfer.

### C. Reserved embedding rows

Promising lead with a host constraint. For MusicCoCa the token config places six reserved rows before the mask row in each level. At style depth four, levels 4–11 are masked. The Hello A2A processor truncates the style and maps negative style values to the mask. Merely editing a preset will not select those reserved rows through this path.

The exporter calls the quantizer. Its ordinary embedding path quantizes eligible tables and dequantizes selected rows. A 768-wide table meets the 64-element group divisibility check. That is a reason to measure the actual export.

First probe. Audit reserved IDs for conflicts. In a disposable copy, select one candidate row after host masking and log the exact model input. Compare the mask with a known nonzero row through the encoder projection and output logits before and after 8-bit export. Verify unchanged OFF behavior from identical prior state, no collisions with style morphs or depth changes, and frame-time tails. A successful routing test still leaves musical usefulness open. The summed style representation could couple the cue to style strength.

### D. Adaptive normalization

Confirmed hook, integration unproven. The MLX norm factory offers streaming affine conditioning. Selecting it also disables the ordinary learned scale in that factory. Before adapting a pretrained model, verify that neutral conditioning reproduces the original scale and that checkpoint loading, training and export agree. Compare this with the simpler h_t branch.

## 06 • Keep these questions open

- Compare discrete destinations, smooth activity controls and the combination. Two identical present grooves can be preparing very different endings. A planned destination can resolve that ambiguity.
- Keep s0400 as a reference. A fully disabled branch with a frozen base learns no gate-transition behavior from an entirely disabled window. Include partial-window entry and exit. Test OFF parity from matching state separately from musical recovery after an active cue.
- Keep the guitar and harmonic bed separable during tests. If thinning the bed improves flexibility but harms chord stability, compare explicit current and next chord conditioning with separate audio inputs.
- Preserve the options of static cross-band adapter blends, split sampling, a live vamp capture and bounded FM9 feedback. Test each independently after the basic change of groove is audible.

**Update convention.** Append a dated note when a useful lead appears. Capture its source, what the player would hear, the smallest discriminating test, the outcome and what changed. Preserve rejected ideas with the reason and what evidence would reopen them.

## 07 • December 31, 2026 — Fable’s second interim checkpoint

Working decision. Keep measuring the band’s current state in the corpus. Leave those measured curves out of the first live control experiment. Keep the option to author a desired trajectory. A request to change feel while staying equally loud is a useful test of control. Fable’s literature review was still running at this checkpoint. The corpus remains untouched.

### A. Separate musical direction, timing and measurement

| Function | First design to test | What would change the choice |
| --- | --- | --- |
| Choose and sustain a new feel | Slow prompt changes on the existing s0400 model | Two contrasting prompts produce indistinguishable states even from fresh starts on a sparse bed. |
| Prepare a particular downbeat | Give a destination and time remaining. Compare a cue with an early prompt switch. | The cue adds volume but the setup fails to move when the requested landing moves. |
| Cut and re-enter | Compare forced silent tokens with an output fade of equal audible duration. | Forced silence harms phase, recovery or the next phrase more than a fade. |
| Tell whether it worked | Measure per-stem activity, groove, persistence and response to guitar. | If the measurements miss a convincing change at matched loudness, improve the measurements before optimizing against them. |

Discriminating test. Keep the starting groove, destination, landing time and phrase fixed. Compare a gradual eight-bar build with a long hold and a last-bar surge. If only the destination and clock are supplied, there is no explicit input distinguishing those paths. Try prompt trajectories first. If the player still cannot choose the path, test one authored control for desired build progress. Preserve observed curves as evaluation data either way.

Timing caution. The reported 4.4–17.7 s prompt response times are provisional. Earlier review probes found that an unchanged output with a natural swell could satisfy the old response metric. Compare against the same-seed stay-put control, retain no-response cases and measure when the new feel settles. See response implementation.

### B. Guidance geometry and the smallest cue probe

Reported by Fable from the private checkpoint. For each distilled guidance channel separately, the leading principal component explained 96.5–97.9% of variance, with projection versus knob value R² of 0.994–0.998. Fable found zero reserved rows and a zero mask at MusicCoCa levels 0, 3, 4 and 11. These measurements have not been independently reproduced here.

Interpretation. Three nearly linear knobs can point in three different directions. Check pairwise angles in the common encoder space. A linear embedding change can still have a nonlinear, context-dependent musical effect. Test whether increasing cue strength improves the requested behavior on unseen prompts while preserving responsiveness. Include a zero cue, a reversed or mistimed cue, and matched input histories.

Source correction and comparison. In the inspected MLX model and JAX model, the two encoder branches are averaged. The twelve regular channels are averaged internally. The style levels are summed then linearly projected. Thus a change to a single regular guidance embedding enters the combined embedding with a factor of 1/24. A style-row change enters as half of its projected vector. Match perturbation norms at the combined embedding before comparing injection methods. Verify the actual runtime path.

Capacity. Twelve levels times six reserved IDs gives 72 candidate rows in the table. At k=4, retaining the first four style levels intact leaves eight masked levels, or 48 candidate rows, with one selection per level per frame. Preserve the mask row. Verify all levels, training masks, host routing, 8-bit separation and OFF parity. Test whether changing style strength or morphing a prompt unintentionally changes cue strength. A normal guidance-channel direction can lie outside the span available through the style projection.

### C. The silence flag changes the next model input

Verified in the published code. Hello A2A passes forced silence codes to the generator. The depth decoder applies overrides after sampling and saves the resulting tokens as the previous frame for the next step. Generation and state advancement continue. This supports a no-training intervention. Musical stop-time, clean absolute silence, reduced compute and reliable re-entry are separate questions.

Listening test. From a common prefix compare uninterrupted playback, an output-only fade while generation continues, and forced silence. Disable output loopback for this comparison. Repeat each with an unchanged prompt and with the same A-to-B prompt change during the gap. Ask whether the band resumes the old pocket, convincingly starts the new one, or loses phase. Measure audible cut and re-entry, clicks, residual tails, first strong attack and groove over the next two bars. A forced gap by itself supplies no advance warning for a preparatory fill.

Timing. The host header distinguishes 8 frames of token lead, 6 frames of audio content lead from input-frame start and a 5-frame live budget after collection. These are different reference points. Measure control-to-speaker timing on the rig before scheduling the gesture. Avoid adding all three numbers or blindly advancing every event by 320 ms.

### D. Frozen style still needs a clean evaluation control

Verified code and synthetic index check. In the public dataset sampler, frozen style chooses a constant same-shard window. When no disjoint option exists, it uses the farthest window, which can overlap. Even the disjoint test uses input crop boundaries. The target alignment advances the target eight frames.

Using the actual selection predicate on synthetic indices at 25 Hz, input [0,1000) and target [8,1008) admitted the style window [1000,1250). It shares eight frames, or 320 ms, with the target. This shows a possible overlap, without estimating its prevalence or impact in any previous run. The deterministic evaluation path inspected also expands the ordinary moving style windows.

Control. For the primary anticipation test, use one external fixed prompt independent of the target performance across all arms. Score moving target-derived style separately. Log actual style, input and target spans and any fallback. Keep future information deliberately supplied by the player’s section plan separate from information inferable only by hearing the future recording.

## 08 • December 31, 2026 — Carbon completes WP1, WP2 and WP3

Decision. Keep Cotter s0400 as the reference, with Spafford s0400 as a useful second band and Stock as a responsiveness control. Start the next listening test at +6 dB guitar over the harmonic bed on the model input only. Leave the player's monitor mix and the Input guidance knob unchanged. Keep +9 dB for comparison. Defer the dual-audio encoder decision until a level-controlled confirmation.

Evidence. Carbon reports local commit 1f0fed1 on f45bcea, M5 Pro, no cloud spend and 133/133 CPU tests passing. Public main still pointed to f45bcea at review time. I checked the arithmetic below from Carbon's tables. I could not verify the new code, render manifests, individual results or audio. Treat the following as project results reported by Carbon.

### WP1 • Evaluation changes to carry forward

Carbon reports broader role and track coverage in validation, separate exact resume and warm-start paths, random state persistence, control-referenced reaction metrics, paired track-level tests and leave-one-out summaries, cache manifests, shard alignment checks, upstream revision logging and full-checkpoint parity checks in the cloud scripts. Re-score the historical Pre-Swell trials with the new control-referenced metric before treating their response times as scheduling constants. Adding a corrected metric does not update historical measurements by itself.

### WP2 • Can the player change the band against a fixed bed?

Carbon reports four Real Loop beds, each at −24 dBFS RMS. A common 12-second prefix preceded a 12-second branch. Conditions included the bed alone, sustained playing, rhythmic chops and a six-second guitar rest. The two played phrases were level-matched. The score tests whether the generated rhythm favors the phrase actually played over the alternative. A small or negative score can coexist with other responses, including leaving space.

| Guitar over bed | Guitar RMS | Cotter s0400 solo onset preference | Bed chroma similarity |
| --- | --- | --- | --- |
| 0 dB | −24 dBFS | −0.0282 | 0.4252 |
| +3 dB | −21 dBFS | +0.0057 | 0.4331 |
| +6 dB | −18 dBFS | +0.0371 | 0.4419 |
| +9 dB | −15 dBFS | +0.0416 | 0.4308 |

The +6 dB setting captured 0.0653 of the 0.0698 improvement across this sweep, about 94%. The final 3 dB bought 0.0045 more preference while measured chroma fell 0.0111. This is a practical listening candidate. No uncertainty interval or +6 dB drone count was supplied.

| Model at +9 dB | Solo preference | Bed-only onset lock | Bed chroma under solo | Drone flags / 32 |
| --- | --- | --- | --- | --- |
| Stock | +0.0862 | 0.3730 | 0.4479 | 0 |
| Cotter s0400 | +0.0404 | 0.3695 | 0.4331 | 3 |
| Spafford s0400 | +0.0323 | 0.3896 | 0.4090 | 0 |
| Cotter s2400 | −0.0060 | 0.3475 | 0.4121 | 2 |

Why this changes the research plan. Cotter s0400 comes close to Stock on bed-only lock but has a much smaller measured preference for the solo rhythm. Keep those two tests separate throughout transition work. The ratio of those preference scores is not a percentage of musical responsiveness. Cotter s2400 still had 0.7039 first-codebook divergence between the two phrases. Changing the input changed the output, even though the rhythmic preference measure was near zero. Check by ear for complementary playing.

Checks before calling the result stable. The +9 dB Cotter entries differ between sweep and shootout (preference 0.0416 vs 0.0404, chroma 0.4308 vs 0.4331). The reported first-codebook divergence of 0.7483 in the shootout also appears in the sweep at +6 dB. Compare definitions, seed counts, manifests, per-bed values, aggregation and precision before combining results. A difference alone does not establish an error. Inspect where the three Cotter flags occurred and whether they were audible. The seven-frame lag is an offline alignment result. Do not add 280 ms to the live rig on that basis.

### WP3 • What changed between steps 400 and 2400?

Carbon reports two seeds on two excerpts per recording from five recordings, plus four zero-bleed chord beds, at Input 1.2. The three reference models reportedly reproduced the saved first-codebook sequences. Each comparison below uses the rounded published-in-chat values.

| Model | Zero-bleed lock | Warm lock | Full lock | Cold lock | Drones / 20 | Cotter cosine |
| --- | --- | --- | --- | --- | --- | --- |
| Stock | 0.5378 | 0.0891 | 0.0813 | 0.0721 | 0 | 0.3872 |
| s0400 | 0.5314 | 0.1157 | 0.0984 | 0.0736 | 0 | 0.6372 |
| s2400 | 0.3976 | 0.1012 | 0.0781 | 0.0511 | 1 | 0.6394 |
| Attention 400, FFN 2400 | 0.4645 | 0.0774 | 0.0751 | 0.0481 | 4 | 0.6391 |
| Attention 2400, FFN 400 | 0.4897 | 0.0938 | 0.0939 | 0.0710 | 1 | 0.6458 |
| Halfway weight blend | 0.4752 | 0.1026 | 0.0887 | 0.0862 | 2 | 0.6252 |
| Actual step 1200 | 0.4869 | 0.0804 | 0.0876 | 0.0866 | 1 | 0.6541 |

Correction to the earlier interpretation. For each score, the interaction is both late groups minus the two one-group swaps plus s0400. The result is −0.0252 for zero-bleed lock, +0.0457 for warm lock and +0.0075 for full lock. The late FFN swap alone hurt more than the attention swap alone starting at s0400. On warm lock, moving from either hybrid to both late groups improved performance. The FFN-only explanation is too strong. Keep the early checkpoint intact and park further grafts.

Cotter s0400 led on warm and full lock. Stock led on zero-bleed lock. Step 1200 led on cold lock and centroid cosine. Cotter s0400 beat Stock on warm lock on four of five tracks, with a reported exact paired p of 0.1875. Its mean advantage stayed positive when any single track was left out. This is a useful engineering choice with limited evidence for general superiority.

### Smallest useful follow-up

1. Separate balance from loudness. Repeat the 0, +6 and +9 dB conditions at the same combined input RMS. Hold gain constant across each matched A/B pair, use a common pre-edit history, preserve internal dynamics, and log actual encoder-input RMS and peaks. Raising the lead against a fixed bed can change both balance and total level.
2. Reverse the intervention. Hold the same guitar phrase fixed and change the bed under it. Score a shift toward the actual bed versus its alternative. This tests harmonic control even when the guitar itself supplies plausible chord tones.
3. Make the musical decision blind. Repeat on a reamped personal DI and fresh beds. Compare the +6 and +9 dB renders at equal playback volume. Listen for pocket, space, re-entry and audible drone flags. Estimate differences by bed and show the individual outcomes.
4. Protect the result during transitions. Repeat the phrase swap with the planned groove change disabled and enabled, especially in the approach and first bars after landing. Require both an audible change of feel and continued influence from the player. A cue that makes every take land identically could erase the very interaction the tool is meant to preserve.

## 09 • December 31, 2026 — Fable Max final report and a separate test for groove

Decision after reading the full Fable Max report. Proceed with a small local listening pilot. Keep the early Cotter checkpoint, the existing style path and the proposed short countdown. Collect continuous measurements for discovery, prompt trajectories and scoring. Defer training on those curves. Fable measured checkpoint properties and examined code. The cue, event counts, musical performance, costs and timing estimates remain untested. No corpus was processed here.

### A. The musical distinction that changes the miner

Fable §3.1 assumes the new steady state already works. That is the biggest open question for this project. A fill can land perfectly and leave the next eight bars sounding exactly like the last eight. In §§4.2 and 7.4 a fill at about the same level earns MARK whether the band returns or moves on. A sustained change at constant level without a fill can miss both the fill and unfilled-step rules. Keep the event and the resulting feel as separate observations.

| At similar loudness | Old groove continues | New groove lasts |
| --- | --- | --- |
| No obvious fill | Ordinary boundary, useful negative | Potentially the most interesting unannounced turn |
| Fill | Punctuation, useful first MARK test | Prepared change of direction |

Concrete lead. In Google’s MRT3 description, Keeping Time Inside the Model, the output clock in one example shifts to half-time while the input clock continues at its prior rate. This supports looking for that behavior on the unmodified model. It leaves deliberate scheduling, transfer to s0400 and player responsiveness open. Prioritize examples where the accompaniment changes against relatively steady guitar. Record the reverse case too.

The listening test. Start with the same repeating harmony and a recorded FM9 performance. Find two independently recognizable, level-matched reference pockets at the same tempo, ideally a tight backbeat and spacious half-time. Keep the monitor and FM9 state fixed. Try stay A, switch to B and morph to B on identical prefixes. Use a more rhythmically sparse version of the bed as a separate comparison. Log the actual prompt tokens sent. A continuous slider may visit only a few distinct token combinations. Score the setup, the impact, then bars two through five after arrival, with an eight-bar follow-up. Repeat with contrasting guitar phrases and a rest. Ask whether the new feel invites a different guitar phrase and whether the band responds when the player takes it somewhere else.

Decision rule. If the fresh references are indistinguishable, improve the prompts or try a sparser bed. If B is attainable but a live change stalls, investigate timing, prompt paths and persistence. If the transition is convincing but poorly timed, the countdown has a clear job. If MARK succeeds but no sustained change can be steered, keep MARK as punctuation and test an explicit destination for feel. Preserve the same starting state and destination while varying the approach.

### B. New measurement check on public commit 1f0fed1

I ran the isolated compute_switch_t80_sec function on synthetic numeric fixtures. The switch command was at 4 seconds and the actual edit at 8 seconds. The default 2-second windows use a 0.2-second hop and three consecutive qualifying windows. This revision defaults to 1.0 dB minimum reference separation. Log any call-site override.

| Fixture | Control-referenced loudness result | Four-bar pattern check |
| --- | --- | --- |
| Stay A | Indeterminate | Stays A |
| Change the attack pattern at identical level | Indeterminate | Sustained B |
| Double amplitude, unchanged pattern | Reached at +3.4 s relative to command | Stays A |
| One bar of B, return to A | Indeterminate | Temporary B only |

The gain-only response is timestamped 0.6 s before the actual edit because the metric dates the start of the first qualifying window. This is a convention in that test, with no universal timing correction. Use separate attack times for downbeat accuracy. Keep the level metric for slow swells.

Reproducible diagnostic. The fixtures used 20 seconds of two-channel numeric arrays at 48 kHz. Each second contained four equal 10 ms pulses of height 0.125, at eighths of a second indexed {0,2,4,6} for A and {0,1,3,7} for B. Use B as the target for both changed-pattern cases and A with doubled amplitude for the gain step. The pattern score was cosine similarity to B minus similarity to A using unit-normalized absolute sample sums in 16 slots per two-second bar. It moved from −0.75 to +0.75 on B. Only sustained B stayed positive for all four bars following the edit bar. This toy check demonstrates a distinction. Real measurements need beat-aligned, gain-normalized onset patterns, independent A and B references, a minimum similarity to B, same-prompt variability, silence handling and blind listening. A novel third pocket should be allowed to score as neither.

### C. Inspect before implementing Fable’s cue

- Start small. Test scheduled prompt changes, an input-only lead-in and forced silence versus an output fade separately. For a learned probe, prioritize MARK on a fixed external prompt. Use a bar-relative countdown over the last one or two bars first. Inspect the corpus before selecting more types. Keep the existing 40-second crops honest. At 90 BPM, 16 bars before, two after and a four-second tail require 52 seconds. At 145 BPM the hold plus tail alone requires about 4.42 bars. Validate the actual time spans for every sampled crop.
- Tier A is worth probing. Fable §2 says all 12 levels were checked. Appendix A shows only 0, 3, 4 and 11. Of the proposed slots 8–11, only 11 appears in those results. Check 8–10, mask behavior, style-depth collisions, conditioning IDs after packing, gradients and quantized export before budgeting around 19 vectors. The training packer adds seven to raw style codes. Set reserved IDs at the packed stage. The sampler can use all 12 levels. A cue in slots 8–11 needs an explicit depth policy. Verify host, training and export with a single sentinel before training. Appendix A uses uncentered SVD. Read the stated shares as squared-norm fractions until centered PCA is checked.
- Isolate anticipation. Fable §8.2 switches to a style window from the actual future recording for some labels. That can reveal the outcome. Test an independent fixed prompt first, then an independently chosen destination prompt, then the actual future window as an oracle comparison. Log target spans and use the eight-frame alignment once. A frozen same-shard window still carries the overlap risk in §07.
- Make the target move. With the same prefix, prompt, bed and seeds, compare cue off, early cue for bar N, early cue for bar N+1 and cue arriving at the landing. Use non-loop boundaries of similar harmonic function. Count hits at both times, misses and doubles over all trials. A two-beat move in 4/4 tests an off-downbeat request, so keep it as a stress test. Review preparation separately from impact. Use class-appropriate criteria for a drop, a rest or an unfilled change. A kick plus crash is only one kind of successful arrival.
- Protect the player. Masking the combined input removes both bed and guitar. Repeat WP2’s phrase swap with the bed fixed, with and without the cue, and compare paired preference differences by recording. Report uncertainty, take-level failures and blind judgments. Avoid a percentage-retention claim when the baseline is near zero. Compare cues, prompt changes, both and neither. Test each retained checkpoint in free generation. A better score with the recorded past supplied cannot establish playable control.
- Separate recovery from parity. Verify cue-off equality from an identical state, then test direct cache effects by replaying common tokens. In normal generation each new output can affect the next. A finite attention window gives no deadline for two free-running streams to become identical. Test recovery of feel, timing and responsiveness instead.

### D. WP2 source follow-up

The published probe at 1f0fed1 is now available. The sweep uses seed 42. The shootout defaults to 42 and 1337, a plausible explanation for the small differences in §08. The A, B and rest inputs share a prefix. Bed-only is a separate full-run control. The executable version uses a 32-second take with a 12–24 second edit and 20 ms crossfades. The summary reported a 12–18 second rest. Check the run artifacts before claiming a specific re-entry time. The reported RMS comparison alone cannot establish a clean rhythmic return. The code defaults to synthesized leads unless supplied with two or more dry takes. Confirm provenance and repeat with a personal DI.

Next artifact. The separate pilot handoff scopes M1 and M2 to approximately six performances and a blind listening queue before scaling. Record which of the four cells in §09A actually occur. No changes were made to either repository or Fable’s report.

## 10 • January 1, 2027 — How many changes of pocket do we actually have?

Daniel’s estimate. A Spafford performance with a lot of movement might contain five or six genuine changes of pocket. At that rate 50 comparable performances yield 250–300 potential transitions and 100 yield 500–600. These are scenarios before filtering, repeated arrangements and evaluation splits. Measure actual yield before setting collection goals. Fable’s proposed counts for drum fills do not establish a sample requirement for sustained groove changes.

Count three things separately. Stable stretches show what a destination sounds like. Unique departures that settle into a different feel show how the band changes together. Specific routes, such as a busy straight groove opening into spacious half-time, may be much rarer. Count each transition once across overlapping crops and report how many different songs and shows supply it.

Pilot addition. Annotate a few complete jams by ear, including one Daniel knows well, before revealing detector results. Where possible, mark the first audible suggestion, which instrument initiates it, when the ensemble commits and how long the new feel lasts. Keep uncertainty and gradual transitions. Pair each successful change with a similar moment from the same performance where someone suggests a change and the others stay put. That contrast could help distinguish a passing idea from an actual turn.

Collection decision. For each kind of change, report verified usable events per source hour and per performance after quality checks. Compare the same tune across shows where the jam heads somewhere different. Prioritize clean, underrepresented routes and reserve whole performances for evaluation. If Spafford has richer examples, test whether a shared transition cue transfers to Cotter s0400 against the same held-out guitar and bed. Check that Cotter’s feel and responsiveness survive.

Architecture hypothesis. Use stable passages to identify possible destinations and pool transition examples across destinations to test a shared cue for leaving the old groove. Try the same cue with two different destination prompts. If the band takes two distinct routes and settles in the intended pocket, the cue may generalize across routes that have few examples. If it plays the same fill and returns both times, the destination still needs work.

## 11 • January 1, 2027 — A sustained pad for harmony, optional rhythm for direction

Daniel’s hypothesis. A repeating guitar-and-keys bed may keep suggesting the old groove on every pass. A quiet synth pad could carry the same chords while letting the FM9 and generated band determine more of the rhythm. The number of sections limits harmonic variety. The frequency and placement of attacks may independently limit rhythmic freedom. A long arrangement full of strums could still pull the band toward a single feel.

Evidence so far. The project’s earlier probe used three synthetic electric-guitar beds and one real keys example. It reports a clear response to changes in playing density under a fixed prompt. WP2 varied lead level over recorded beds. Neither establishes a preference between recorded and synthesized sources under matched conditions. The original looper rationale explicitly values a bed that the player enjoys hearing. Assess that benefit separately from what helps the model.

Fastest check without new code. Pick a Real Loop with both stems and genuinely sustained keys. Listen to each stem first. Compare Gtr+Keys and Keys at comparable model-send levels. Keys uses the separated other stem and may contain rhythmic material. Use the independent monitor mute to hear what the band does. This screens for a difference but changes both instrumentation and rhythmic density.

Controlled experiment. Replay one FM9 take, including a rest, over the same chord schedule and tempo. Keep s0400, prompts, input gains after calibration and paired seeds fixed. First use a fixed prompt, then repeat the same prompt change. Compare the original recording, a rhythmic synthetic chord part, the same synthetic patch and voicings held across bars until the chord changes, and a held version with a subtle downbeat accent. Compare the same patch across rhythms to isolate attacks. To isolate timbre, vary only the patch on identical notes and timing. Calibrate guide level at the model input, check combined peaks and log levels. Judge the generated band alone first, then the playing experience with the guide audible. A guide can make wrong bass notes harder to hear in the full mix.

What matters. Can the band change feel and keep it for four bars, follow the next chord, answer different guitar phrases, and stay on the intended grid through rests? Test long one-chord spans and quicker changes separately. Watch for drift on sustained chords, wash or drones, and old chord tails muddying a change. If time slips, try a soft pulse before returning to a full rhythmic pattern.

Implementation option if the test works. Feed JamArrangementSpec to a native pad renderer scheduled from the transport. Preserve shared notes across changes. Keep other voices clear and release obsolete tones promptly. The ChordPulse Ghost Anchor mixer mutes bass and drums, leaving the style’s chord rhythm. Make additional accents optional. Try establishing the groove with a pattern, fading to held harmony, then introducing a new pattern briefly to suggest the next pocket. Check whether the band carries that pocket after the accents disappear. This is an untested design. No audio or repository changes were made.

## 12 • January 1, 2027 — Can a quiet hi-hat steer the band?

Daniel’s idea. Hold harmony on the pad and give Practice Studio an independent percussion send into MRT3. The player can hear the generated response with the guide muted in the monitor. This extends Fable’s brief input cue into a way to ask for a new feel at a fixed tempo. The model still hears the combined signal. The ideal send level and musical effect are unknown.

First test. Start from identical playback history on a sustained chord, with the same recorded FM9 performance, tempo, prompt and sampling settings. Branch for two bars into no guide, quiet straight eighths or the same closed hi-hat with just the offbeats delayed. Keep the number, sound and level of hits identical between the two hat conditions. Remove the guide in all cases and listen blind to the following four bars. Repeat over paired seeds and try several send levels. Include an input replay check and confirm that low-level hats change the encoded input.

What would convince us? Compare offbeat placement in the generated bass and comping as well as drums. Check tempo, harmonic stability and response to a guitar phrase swap. A change only while the guide plays could serve as a temporary pulse. A whole-band change that survives removal could let the player suggest a new pocket with one pedal tap. If timing responds, try opening the hat or moving to ride at fixed hit times to test whether cymbal color alone shifts the arrangement. This is a proposal. No renders have been made.

<a id="guide"></a>

## 13 • January 1, 2027 — Suggest and release

**Source.** Daniel’s follow-up to §§11–12 and the side conversation about programmable audio guides. The player wants to suggest a pocket, leave room for the band to develop it, then play something unexpected and hear an answer.

**The musical test.** Establish a pocket for eight bars, send a two-bar idea to MRT3, then listen for eight bars with only the harmony sustained. Hold the tempo and prompt fixed. Compare no hat, straight eighths and delayed offbeats. Listen to the generated band alone. Judge whether bass and comping move along with the drums. Score bars 1–4 and 5–8 separately. A temporary response could be a useful clock. A response that lasts could support a one-tap cue. A different-sounding take with no consistent relationship to the requested timing is inconclusive.

**Replacement is a separate question.** Compare the recorded loop, a rhythmic synthetic part and the same patch held through the same chord schedule (§11). Include long holds, chord changes, a guitar rest and a matched phrase swap. Blind the model output first. Then assess whether the player enjoys the room mix. The guitarist could keep hearing Real Loops while MRT3 receives a quieter or sparser guide.

### What reached the encoder

I loaded the local GeneralUser GS SoundFont with FluidSynth 2.6.4. The local scratch probe `research_notes/hat_visibility.py` used 48 kHz stereo, a held Am7 on Warm Pad at −24 dBFS RMS and the WP2 synthetic guitar at −18 dBFS RMS. At 120 BPM, two bars of identical closed hats started at 4 s. The offbeat moved from 250 ms to 333⅓ ms after the beat. Each level is the hat stem’s RMS over its four active seconds. The no-hat input encoded identically on replay.

| Hat RMS | Straight vs absent, first codebook | Swung vs absent, first codebook | Straight vs swung, first codebook | Straight vs swung, any of 8 levels |
| --- | ---: | ---: | ---: | ---: |
| −48 dBFS | 55 | 53 | 45 | 76 |
| −42 dBFS | 57 | 54 | 52 | 76 |
| −36 dBFS | 65 | 57 | 57 | 80 |
| −30 dBFS | 71 | 59 | 60 | 80 |

Counts are changed input frames out of 100 during the cue on one example. A quiet hat reaches the codec. The counts cannot establish perceived swing, model sensitivity or a best level. Test −36 dBFS first as a midrange example. Preserve the quieter arms for a follow-up.

### What to vary next

| Change one thing | Hold fixed | Listen for |
| --- | --- | --- |
| Closed hat → muted electric piano | Rhythm, guide RMS, harmony | Does articulation change how strongly the band follows? |
| Gradually delay offbeats | Tempo, hit count, timbre | Can the band ease into shuffle? |
| Shift sparse kick accents or try a half-time pattern | Harmony, tempo | Does the bass adopt a different foundation? |
| Syncopate short muted chord stabs | Voicing, patch, level | Do the comping and bass leave different spaces? |
| Open the hat gradually | Hit timing and level | Does the arrangement build without a gain cue? |
| Introduce the next voicing early | Chord destination and landing | Does it prepare the change or make the bass move too soon? |

Later, compare player-triggered and automatic cues. A held note might invite activity while dense playing might call for space. Keep automatic decisions off during the first comparisons. Use a fixed random seed for repeatable variations. Treat initiative and persistence as musical outcomes to measure until we have controls that predict them.

### Java design under consideration

- Use [JFugue](https://github.com/dmkoelle/jfugue) to author reusable rhythms and chord patterns. Transform the resulting note events to control swing, accents, density, displacement, syncopation and cue duration. Keep pattern randomness separate from model sampling.
- Let the Practice Studio transport own the timeline. Convert absolute beat positions to sample positions. Preserve common pad tones through changes. Render the pad and percussion separately with [FluidSynth’s buffer API](https://www.fluidsynth.org/api/group__audio__rendering.html) at 48 kHz. The local check used Python bindings. No Java integration has been tested.
- In Practice Studio, `WavSectionLooperEngine` currently sends the same dry stem mix to the monitor and A2A with independent gain. Split the sources there so a guide can be absent from the monitor. Keep the audible loop optional. Check physical routing for leakage. MRT3 still receives one combined input.
- Start with independent pad and rhythm send levels, a straight-to-swing control, a duration in bars, **Suggest next bar**, and **Release**. Keep any native Java binding in Practice Studio (Java 25). The shared MRT console targets Java 21.

### Local checks on the handoff

- The six-performance pilot now has a report in `data/transitions_pilot/pilot_report.md`. It lists 18 curated items and 4 miss checks. Its comparable-level detector counts include 13 sustained changes without fills and 1 with a fill. Those labels await listening confirmation. The selected performances cannot establish a population rate.
- The local WP2 summary agrees with the two different +9 dB values in §08. The sweep code uses seed 42 and the shootout cache includes 42 and 1337. Keep the comparisons separate. The report does not identify the lead recording. WP3’s local aggregate values agree with §08 to rounding. Keep the attention/FFN interaction in view.

<a id="release"></a>

## 14 • January 1, 2027 — First Cotter s0400 suggest-and-release renders

**Question.** Can a two-bar change of hi-hat timing influence the band after the input has returned to the same sustained chord? The player should hear a difference in the placement of the offbeats even after the percussion guide disappears.

**Local experiment.** Six fresh A2A renders with [FrontierMlxRunner.render_batch1](src/mrt3_goose/export/mlx_bench_core.py) and the installed 8-bit Cotter s0400 model. The runner directly calls the exported MLX function. This bypasses the live host, device routing and UI. The six model calls took 134.68 seconds in total, excluding input encoding and setup. No training.

- One 120 BPM, 4/4 Am7 vamp. GeneralUser GS Warm Pad at −24 dBFS RMS throughout. One WP2 synthetic guitar at −18 dBFS RMS for ten bars, then a rest. No FM9 recording. One fixed external accompaniment prompt (WP2, 28.4 s start), style codes 634, 805, 809, 565. Bass + drums + other, guidance 1.4 / 1.2 / 3.6, coherence 1.0, temperature 1.0, top-k 30.
- Eight bars with no percussion guide, two bars with no hat, straight hats or swung hats, then eight bars of pad alone. The two hat arms use the same 16 hits at −36 dBFS RMS, with only the eight offbeats moved by 4,000 samples. Model seeds 42 and 1337. A short extra tail allows for streaming latency. Each WAV is 36.96 seconds.
- Within each seed, the first 399 generated frames (15.96 s) matched exactly in both output tokens and PCM. The encoder’s one-frame lookahead accounts for a possible first difference at frame 399. The last differing input frame was 503 or earlier (zero-based). The response in bars 2–4 after release survives excluding the first bar.

**Exploratory measurement.** On the generated mix alone, sum positive spectral changes from 40 Hz to 14 kHz with 20 ms windows every 5 ms. Locate the beat from the shared prefix of each seed (235 and 230 ms modulo a 500 ms beat). Keep that clock fixed. Smooth the onset curve with a 25 ms Gaussian standard deviation. Subtract mean activity at straight offbeats from activity at triplet offbeats and divide by mean activity in the interval. Positive favors later attacks. The score is dimensionless. It can also move with phase drift, accents and arrangement. It cannot identify which instrument moved.

| Seed | Hat | During cue | Following bars 1–4 | Following bars 5–8 |
| --- | --- | ---: | ---: | ---: |
| 42 | None | −0.271 | −0.306 | −0.119 |
| 42 | Straight | −0.424 | −0.237 | −0.076 |
| 42 | Swung | +0.239 | +0.127 | +0.159 |
| 1337 | None | −0.206 | −0.173 | −0.069 |
| 1337 | Straight | −0.581 | −0.249 | −0.096 |
| 1337 | Swung | +0.173 | +0.039 | −0.044 |

**Interpretation.** For the first four bars after release, the swung-minus-straight differences were +0.364 and +0.288. Both stayed positive when shifting the clock by ±15 ms and testing smoothing widths of 15, 25 and 35 ms. The later four bars were mixed. The second seed’s late contrast crossed zero under that sensitivity check. Two seeds of one vamp justify a blind listen. They leave open whether the change is musically convincing, whether a player can override it and whether a pad can replace a Real Loop.

**Decision.** Listen blind before adding controls. Compare the chosen feel and how long it lasts, allowing “neither.” If convincing, restore the guitar over the release and swap its rhythm while keeping everything else fixed. Then compare recorded and held guides on the same moving chords. If only the cymbals sound different, try the same rhythm on muted keys. If the pulse drifts, check beat tracking before interpreting the offbeats.

**Local files.** The blind player is `data/eval/suggest_release/blind/index.html`. Takes use a constant gain per file to reach −21 LUFS. Original WAVs, all output tokens, cache manifests, setup, timing scores and blind key remain in the parent folder. These files and the scratch modules under `research_notes/` are local and gitignored.

Reproduce the pilot from the repo root on this Mac with the local SoundFont and installed MLX export.

```sh
.venv/bin/python -m research_notes.hat_visibility --bank "$HOME/Downloads/GeneralUser-GS/GeneralUser-GS.sf2" --library /opt/homebrew/lib/libfluidsynth.dylib
.venv/bin/python -u -m research_notes.suggest_release --bank "$HOME/Downloads/GeneralUser-GS/GeneralUser-GS.sf2" --library /opt/homebrew/lib/libfluidsynth.dylib --prompt data/cotter2026_prep/flac_slices/raw_flac_cotter26__2026_04_10_asheville_09_big_modern__s004 --out data/eval/suggest_release
.venv/bin/python -m research_notes.release_check
.venv/bin/python -m research_notes.release_player
```

<a id="next"></a>

## 15 • January 1, 2027 — Does it still work when the guitarist answers?

**Source.** Daniel asked how to pursue the first six renders. In §14 the guitar and cue both stopped. A change during a rest leaves open whether the band will follow the player through the change. A static Am7 chord also gives no evidence about navigating a progression.

**Listen first.** The local [36-second blind check](data/eval/suggest_release/pocket_check/index.html) contains only the generated band from 22.10–28.10 s, approximately bars 2–4 after release. That skips the cue, its immediate tail and the first bar. Each 48 kHz stereo excerpt has 5 ms edge fades and constant gain to −21 LUFS. The choices are shuffled within sets and balanced so each condition changes position across sets. Record perceived swing and the take that invites a new phrase separately. Allow no clear pick. This is a new cut of §14, with no additional model runs. A listener who has already heard the original takes may recognize them. Confirm any impression with fresh renders.

**Next local test, proposed.** Keep the pad, 120 BPM, external prompt and settings from §14. Run no hat, straight and swung over four fresh seeds. Within each seed and cue, branch at release into two equally loud guitar answers with the same notes and contrasting attacks. Keep the previous ten bars identical. This gives 24 renders. Verify matching audio, encoded inputs and generated history before each branch, allowing for encoder priming. Log peaks and actual RMS. Start with controlled guitar, then confirm on an isolated FM9 take before drawing live conclusions.

1. Compare cues with the same guitar answer. Listen for a sustained change of feel, distinguish timing from tempo drift, and check whether the ensemble moves together. Use bars 2–4 as the main window and bars 5–8 for duration.
2. Compare answers with the same cue. Use the paired guitar preference test from WP2 and listen for complementary playing or a deliberate rest. A successful cue still lets the guitar redirect the band. Keep the individual seeds visible.
3. If the band follows only while the hat plays, offer a pulse that stays on. If a strong cue overrides the guitar, lower it or shorten it. If there is no audible change, try a muted electric piano with the same attack pattern before investing in more controls.

**Separate replacement test.** Use two local chord schedules with different rates of harmonic change. Match the recorded bed, rhythmic synthetic chords and held version of the same patch by send level. Use the same guitar, prompt, seeds and monitor settings across comparisons. Check bass arrivals, drift through a rest, response to the next phrase and lingering old notes. A held guide that loses time earns a soft pulse trial. A useful percussion cue can coexist with the original loop if the pad fails.

**Smallest live prototype if listening supports it.** Inside Practice Studio, let the existing audio transport schedule a JFugue pattern and render separate FluidSynth pad and hat buffers. Put Real Loop / Pad on the model send, leave the room source independent, and offer pad level, hat level, swing, cue length, Suggest on next bar and Cancel. Save the actual event times and levels for replay. Check for monitor bleed, stop behavior, missed beats and audio dropouts before adding automatic gestures or model training.

<a id="groove-morph"></a>

## 16 • January 1, 2027 — ChordPulse as a source of playable grooves

**Source and decision.** Daniel found changing ChordPulse settings musically interesting in a live session. Repetition in Real Loops makes it harder to take the jam somewhere new. Prioritize editable guide patterns for exploration. Keep the recorded bed as a listening comparison and an optional room source. This is a player preference. The effect of instrument realism on MRT3 under matched conditions remains open.

**The instrument.** Choose A and B, give the change a duration, then use a pedal to start, hold, resume or reverse it. Any intermediate groove should work as a destination of its own. Save a good midpoint with its event choices, tempo, chord context and instrument settings. Vary the duration independently of which pattern plays at halfway.

**What we can control.** Practice Studio’s local `HarmonicBridgeService` can call `setStyle` and `setMixer`. The current `javabot-cp` interface supports an in-place same-meter style switch with tempo preservation and 13 mixer faders. It exposes no individual note scheduling. Use that switch as a baseline. Daniel can export ChordPulse MIDI. Start with two full arrangements of the same 8–16 bars at the same tempo and meter, with contrasting feels. Use Java MIDI to inspect tracks, channels, note pairs, controllers, drum mapping, pickups, fills and timing resolution. Keep original ticks and distinguish intros or endings from repeatable bars. JFugue can supply additional patterns. A separate Java planner decides how to move between them. FluidSynth renders the selected guide parts.

**Proposed algorithm.** Match nearby events by part, musical function and position in the bar, preserving order. Keep shared anchors. Interpolate the timing of corresponding subdivisions, velocity and note lengths within sensible bounds. Change incompatible patterns as complete gestures on chosen beats. For example, a backbeat on 2 and 4 can yield to one on 3 at a phrase boundary. Avoid dragging the snare through arbitrary positions or playing both patterns at full density. Keep a fixed set of choices for each transition so holding halfway repeats a coherent groove and reversing retraces the path. Preserve the chord schedule and shared tones. Avoid stuck notes, duplicate attacks and level jumps. Check that both endpoints reproduce the selected guide layers exactly.

**First audible comparison.** Hear the guide alone. Then hold the s0400 style prompt, guitar, harmony, BPM and seeds fixed. Confirm A and B produce distinguishable band performances from fresh starts. From a common A history compare staying in A, switching directly to B, and taking eight bars to reach B at the same arrival time. Start with only chord rhythm and hats feeding MRT3. Preserve other MIDI lanes for separate tests. Freeze the midpoint for a few bars in an additional take. After arrival remove rhythmic cues, keep harmony and change the guitar phrase. Listen for a convincing route, a playable midpoint, a recognizable destination and room for a new answer. If only the guide changes, revisit which parts the model hears. No A/B exports were available at the time of this note.

<a id="smooth-turn"></a>

## 17 • January 1, 2027 — Keep the pocket through the switch

**Player report.** Daniel could groove with ChordPulse, but some manual style changes were jarring. The session does not identify whether timing, simultaneous part changes, a patch or level jump, or MRT3’s reaction caused the jolt.

**Cheapest distinction.** Use a repeating chord and fixed tempo. Compare the same direct change mid-phrase and on the next phrase downbeat. Then compare that downbeat change with a prepared arrival on the exact same downbeat. Include staying in A. Match instrument patches and levels across the MIDI comparisons. Listen to the guide and generated band separately, with the same played phrase, prompt and paired seeds. If timing alone solves it, keep a simple queued switch as an option.

**Proposed four-bar approach.** Identify a short, distinctive rhythmic gesture in B. Borrow just that gesture at the end of a phrase in A, repeat it in the same place, then let another part pick it up. Leave a familiar pulse intact until the landing. Replace conflicting hits as a group so the midpoint does not double in density. Keep the new feel for several bars. If A and B share little, first thin A to the pulse and harmony they can share. Keep decisions stable while the player holds a midpoint.

**Decision.** Can Daniel keep playing a phrase through the turn without having to find beat one again, then hear a recognizably different B? Score continuity and arrival separately. A smooth take that never leaves A fails the second test. If the guide passes but MRT3 stalls or jumps, investigate guide level and cue lead before adding more pattern complexity. No new audio trial for this entry.

<a id="morph-algorithms"></a>

## 18 • January 1, 2027 — Which algorithm should move the groove?

**Source.** Daniel asked how to make a ChordPulse style change feel gradual. In [Gómez-Marín, Jordà and Herrera, §7](https://doi.org/10.1080/09298215.2020.1806887), 21 listeners compared 36 pairs of electronic drum patterns and their interpolated midpoints. On average the perceived contrast was lower for an endpoint and midpoint (1.82) than between endpoints (2.63). In 56.7% of rounds the original pair was strictly more contrasting than both shorter steps. That is evidence about perceived contrast. Whether a midpoint is fun to play over, or influences MRT3 at all, remains open.

**Two baselines.** [Rhythmorpher](https://lonce.org/home/Publications/publications/representing-and-automating-rhythmic-pattern-transformations.pdf) suggests interpolating musical parameters such as swing. [TraSe](https://computermusic.org.au/proceedings/ACMC2009-proceedings.pdf#page=68) suggests generating musical edits and choosing among them using similarity to a destination. Compare a simple staged handoff to a route chosen from alternatives.

**Proposed Java planner, untested.**

1. Keep the original MIDI ticks. Group simultaneous chord tones and related pickups. Within each instrument, use minimum-cost sequence alignment with match, insert and delete operations. Favor nearby attacks with the same function. Allow a gap when a match would distort the beat. Preserve the downbeat and account for pickups across loop boundaries.
2. Interpolate paired swing offsets, velocities and durations. Use a smoothstep curve for gradual starts and stops. For discrete changes generate candidate bars by exchanging groups of attacks. Use the weighted event count between A and B as a density target, allowing deliberate rests. Keep shared accents and reject doubled hits, orphan note-offs and incompatible chord tones.
3. For each bar position, keep a small set of possible arrangements. Use dynamic programming over those layers to choose the whole path. Fix the first and last states to A and B. Penalize large changes between adjacent bars, density spikes and loss of pulse. Prefer a gradual increase in resemblance to B. Permit a larger change on the planned landing. Keep a stable path for Hold and Reverse. For a multi-bar figure, Hold repeats the complete figure while following the live chord schedule.
4. Compare a downbeat switch, a fixed sequence of part changes and a planned path with the same landing. Listen for an uninterrupted pulse, recognizable B and a midpoint worth looping. Keep the simplest method that works. Test the guide alone before spending time on paired A2A renders. No MIDI pair or new render was evaluated for this entry.

<a id="guide-modulation"></a>

## 19 • January 1, 2027 — Keep the chords clear while the rhythmic guide changes

**Source.** Daniel wants the harmonic progression to stay dependable while drum guidance fades in and out. Treat the chord schedule and chord send gain as fixed during the first experiments. Test whether the generated bass and keys honor each change. The prior sustained Am7 trial could not answer this.

**Two independent controls.** Morph position chooses the pattern between A and B. Percussion send determines how strongly the guide is present in the audio reaching MRT3. With the send down, the pattern can change silently while the transport keeps running. Bring B in over a bar, hold for two, then fade it out over a bar. Leave the room mix and guitar alone. A remaining rhythmic chord part can still suggest A, so use the same sustained voicings across comparisons first.

**First comparison.** Keep the same chord change, guitar and seeds. Compare no hats, a two-bar rectangular cue, a one-bar rise / two-bar hold / one-bar fall, and a continuous guide. Align the two central bars and match peak send. Log total cue energy because the ramps add exposure. Compare a duration- and energy-matched constant cue if the ramps help. Judge chord arrivals, pocket after release, timing through a guitar rest and ability to redirect the band. The goal is the least intervention that preserves the intended feel.

**Modulation options.** Map a one-shot envelope to guide level, a slow bar-synced cycle to accent or swing, and a pedal to hold or release a transition. Treat density and instrument swaps as musical edits on selected beats. Later test guitar activity as a control source. First vary one parameter at a time and save reproducible settings.

**Integration check.** Practice Studio’s current `HarmonicBridgeService` re-mutes ChordPulse drums and bass while Ghost Anchor is enabled. Keep it intact for a first prototype and mix a separate, transport-synced FluidSynth percussion bus into the A2A send. Check latency and prevent duplicate percussion. No controls or renders added in this entry.

<a id="coherence"></a>

## 20 • January 1, 2027 — Does Coherence help a cue take hold or last?

**Source.** Daniel’s idea that getting the band into a pocket and keeping it there may require different settings. This is a test of live inference only. The earlier negative result for Coherence as a general guitar-following fix did not test this interaction.

**Implementation check.** At upstream revision `2adbefa`, Hello A2A’s parameter 56 maps the normalized Coherence display to a raw 0.8–1.0 range. Displayed 80% means `dad_alpha=0.96`, displayed 100% means 1.00. The local Cotter s0400 export has `signature_has_dad_alpha=true`. In `magenta_rt/mlx/transformer.py`, distance-aware weighting reduces attention to older positions as alpha drops. Restoring 100% cannot select a particular musical idea or restore an earlier state. The training recipe stays unchanged.

**24 local A2A takes.** Reused §14’s one-chord input, synthetic lead and rest, fixed prompt, levels, two seeds and three hat conditions. The guide was a two-bar step. Within each seed all branches shared the initial 399 frames at 100%. Varied Coherence independently on [399,500) and [500,924) in model-frame time. Each post-cue pair shared identical state through frame 499. The encoder still showed a few differing frames after the guide ended, so skip the first release bar. Six 100% → 100% controls reproduced all 12 output codebooks and the original PCM exactly. No full-take health flags. The 24 renders share history and represent only two independent model seeds.

**Mean timing separation between swung and straight guide arms.** Values are the dimensionless §14 offbeat scores subtracted within seed, averaged across seeds. A larger number indicates the two cues produced more different offbeat emphasis in the expected direction. This measures neither perceived quality nor chord accuracy. Use the first seven cue beats to exclude the release branch from the cue measurement.

| Coherence during cue | After cue | Cue | Bars 2–4 after | Bars 5–8 after |
| --- | --- | ---: | ---: | ---: |
| 100% | 100% | 0.700 | 0.335 | 0.144 |
| 100% | 80% | 0.700 | 0.306 | 0.239 |
| 80% | 100% | 0.776 | 0.342 | 0.079 |
| 80% | 80% | 0.776 | 0.395 | 0.238 |

Table rounds the means of the three-decimal paired differences. During the cue, lowering Coherence moved the contrast from 0.649 to 0.745 and from 0.751 to 0.807. Swung versus absent also increased in both seeds. After an 80% cue, restoring 100% changed early separation from 0.389 to 0.238 on seed 42 and from 0.401 to 0.446 on seed 1337. The apparent benefit changes direction. The late contrast weakened in both seeds when returning to 100% after an 80% cue. Differences in what the straight arm did contributed to the score.

**Decision.** Keep both settings available. No automatic lock-back rule. Listen to the blind comparisons and retest with gradual ramps, fresh seeds, moving chords and the guitar continuing after the cue. Files live in `data/eval/coherence_pilot/`. The [local player](data/eval/guide_lab/index.html) has 24 band-only 14-second excerpts at −21 LUFS. The scratch scripts are `research_notes/coherence_pilot.py`, `coherence_check.py` and `coherence_listen.py`.

<a id="guide-lab"></a>

## 21 • January 1, 2027 — Guide Lab and a search over gradual gestures

**Source.** Daniel proposed designing original patterns from musical principles and sampling complete control moves for a discovery corpus. [Toussaint’s Euclidean rhythm work](https://archive.bridgesmathart.org/2005/bridges2005-47.html) motivates spreading a chosen number of hits across a cycle. [Witek et al.](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0094446) found an intermediate amount of syncopation engaging in their listening task. Neither establishes an optimal MRT3 input. The following are original local guides.

**Playable now.** In Practice Studio choose Real Loops, Rescan, then Guide Lab • A Dorian. Six eight-bar sections at 120 BPM share an Am7 / D9 pad with common tones sustained. Pad only establishes a reference. Tight and Lilt use straight and delayed offbeats. Five over 16 evenly distributes five rim accents as closely as the grid allows. Half time moves the snare to beat three. Tide introduces the kit over one bar, increases swing to 65% by the end of bar four, and fades the kit across bars five and six. Only the pad remains for the last two bars. The local Java scanner and decoder loaded all six single-bed sections at 768,000 stereo frames each. Physical A2A routing and live response remain untested. All the Guide Lab sections use FluidSynth and GeneralUser GS with programmatic scheduling in Python. The earlier Am7 Coherence renders are a separate experiment.

**Planned controls.** Use JFugue to author reusable pattern material, Java MIDI for imported events, the Studio transport for timing and FluidSynth for audio. A dedicated panel would separate harmony level from guide level and let the player adjust feel, transition time and Coherence with one gesture. The current prototype uses the existing section player. The browser preview changes design curves only.

**Design preview.** [Guide Lab](data/eval/guide_lab/index.html) shows 32 scrambled Sobol samples (seed 3701) over kit level, target swing, rise duration, swing arrival time, fade duration, Coherence minimum and recovery start. The level is calibrated before the fade. Smoothstep curves use musical time. Hold harmony, prompt, tempo and lead fixed within comparisons. Cross a swing ramp versus straight with a Coherence dip versus fixed. The 32-point search is a dry design. No large batch ran.

**Corpus design.** Start with a small subset. Use paired model seeds per recipe. Keep exact guide events, target and applied controls, actual timestamps, input/output levels, model and prompt identifiers, guitar source, raw band-only WAVs, timing and chord scores, failure flags and blind player judgments. Group variants of the same history. Surface contrasting successful outcomes, repeated failures and unexpected third pockets. Check promising recipes on new guitar takes, seeds and chord schedules before saving a live preset. The local scratch builders are `research_notes/guide_lab.py` and `guide_preview.py`. The generated track sits under `data/eval/elevated_poc/guide_lab_v1/`, a library root already scanned by Studio. The plans live in `data/eval/guide_lab/plan.json`.

<a id="pass-the-accent"></a>

## 22 • January 1, 2027 — Can an idea move between instruments?

**Source.** Daniel asked how far JFugue could take the existing Tide experiment. [JFugue](https://github.com/dmkoelle/jfugue) can describe patterns, rhythms and harmonic material. The proposed Studio logic would remember which accents were chosen, revoice them over the current chord, and coordinate their arrival and release.

**Proposed test.** Keep the pad stable over Am7 and D9. Introduce a short syncopated accent on the hats. Repeat it, then let muted electric piano take over those accents while the hats recede. Leave pad alone for the final bars. Compare the same accent staying on hats, passing to keys, and passing to keys with a different rhythm. Keep the number and level of attacks comparable. Listen for the generated band carrying the original idea through the handoff and whether a new guitar phrase can redirect it.

**Player controls.** Lock selected parts, vary one phrase ending at a time, hold the current rhythmic idea across chord changes, or recall it on another instrument. Save the actual events and seed behind a successful variation for repeatable paired tests. The current Guide Lab mixes remain prerecorded. No JFugue integration or new test for this idea yet.

<a id="jfugue-prototype"></a>

## 23 • January 1, 2027 — Pass the accent reaches Cotter s0400

**Source and question.** Daniel asked for a working JFugue prototype. [Guide Lab](clients/java/guide-lab/README.md) implements [§22](#pass-the-accent). Does passing the same rhythm from hats to keys feel more continuous than displacing the answer by an eighth? Does the rhythm persist after both parts fade?

**Working controls.** JFugue 5.0.9 parses the hits. Java MIDI schedules them and FluidSynth renders GeneralUser GS. The standalone Java mixer lets the player hold any hat-to-piano blend, attenuate the whole rhythmic guide, trim piano and control the pad independently. The playback display follows the output device. Tempo, swing and motif are build-time choices. No live device or FM9 test yet. Studio's local scanner and decoder accepted four fixed sections in `data/eval/elevated_poc/jfugue_pass_v1/`, each 768,000 stereo frames at 48 kHz. A second build matched the WAVs byte for byte. The last two bars match Pad only exactly. A separate 99 BPM build with a new pattern and 62% swing also passed the builder checks.

**Smallest test run.** Used the [local MLX runner](scripts/probe_jfugue.py) with Cotter s0400, §14's external prompt at depth four, bass + drums + other, guidance 1.4 / 1.2 / 3.6 for style / input / role, Coherence 100%, temperature 1 and Top-K 30. Each seed (42 and 1337) covers Pad only, Hats, Pass and Shifted reply. The 120 BPM Am7 / D9 pad sits at −24 dBFS RMS. Each rhythmic lane is calibrated to −36 dBFS before its envelope. Use 58% swing throughout. The same synthetic lead at −18 dBFS before its short fade plays until 20 s. The guide section starts at 8 s. The handoff spans 12–16 s. The rhythm fades over 16–20 s, leaving the same pad to 32 s. The input mixes differ by about 0.02 dB RMS over the full take.

**Outcome.** The pad replay encoded identically. At 25 Hz, the first and last differing encoder frames were 201–496 for Hats against Pad only, 313–496 for Pass against Hats and 307–496 for Shifted reply against Hats. Pass and Shifted reply were distinguishable in the encoder. All twelve output codebooks matched through each shared input prefix within each seed. None of the eight full takes triggered the repo's drone check. In a sighted listen to 12–28 s, the timing of a drum roll stood out in one pair and the space after the lead stopped in the other. That does not establish a repeatable shift toward the requested accent pattern.

**Listen and decide.** [Blind player](data/eval/jfugue_pilot/index.html) uses whole-take matches to −21 LUFS, two separately shuffled sets, and band-only jumps at 11 and 22 s for the handoff and release. The original 31.96 s WAVs, codes and manifests are in `data/eval/jfugue_pilot/`. The local listening helper is `research_notes/jfugue_listen.py`. Times are listening landmarks, with no speaker latency correction. Both guitar and rhythm disappear together. Repeat with continuing guitar, then vary the guitar answer independently. Keep the pad-only and hats controls. Wait for listening judgments before promoting a particular handoff or building a large search.

<a id="groove-walk"></a>

## 24 • January 1, 2027 — Walk from a backbeat to half-time

**Source.** Daniel wanted a playable transition with enough continuity to answer on guitar. [Groove walk](clients/java/guide-lab/README.md) compiles editable hat, snare and kick patterns with JFugue. The Java engine plays a single attack for a shared step, staggers changes to the remaining steps and interpolates swing on each quarter. A manual slider, a timed move and a hold use the same path. Pad and kit levels remain independent. The kit can leave or return over two bars.

**Comparison.** Practice Studio's scanner and decoder accepted five 16-bar sections of 1,536,000 stereo frames at 48 kHz. At 120 BPM, Stay tight, Step and Morph share their first eight seconds. The step stays identical to the tight pattern through 16 s. Morph starts moving at 8 s. Both land on the half-time pattern at 16 s and their inputs match the fixed half-time arm from 17 s, after earlier hits decay. The kit fades from 20–24 s. All five have identical inputs from 24 s, including the pad-only control. The same synthetic lead at −18 dBFS RMS continues throughout. The half-time and tight drum patterns differ in swing, density, placement and about 1.2 dB of settled kit RMS.

**Outcome.** Ten band-only MLX renders used §23's model, fixed external prompt, guidance and seeds. The first changed input frames versus Stay tight were 218 for Morph and 406 for Step. Output codes matched up to each input divergence. No full-take drone flags. The bass and drums sound connected in the two Morph takes. The upper part gets busy and a distinct half-time destination is not obvious by ear. [Listen blind](data/eval/groove_pilot/index.html) to the two fixed pockets before deciding whether to optimize the path. Repeat with a personal DI and swap phrases before calling it steerable. The online controls are separate from these Studio renders.

<a id="tempo-walk"></a>

## 25 • January 1, 2027 — Can the pulse follow a very slow tempo walk?

**Source and test.** Daniel suggested walking tempo up or down almost imperceptibly. [TempoClock](clients/java/guide-lab/src/main/java/com/mrt3/guide/TempoClock.java) updates tempo continuously with musical time. Both 64-bar ±1 BPM unit tests reached the target within one 48 kHz sample of the calculated time. The pad loops play at their original rate while the chord and kit events follow the clock. This verifies the offline clock. Device latency remains unmeasured.

**Six local Cotter renders.** The same tight kit and pad at 120 BPM for eight seconds, then stay, slow to 119 or speed to 121 at 1 BPM per 16 bars. Same §23 settings, two seeds, no guitar or prompt changes. Each input was 44 s and all 12 output codebooks shared the first 199 frames within a seed. No full-take drone flags. [Listen blind](data/eval/tempo_walk/index.html).

**Exploratory check.** Measure the phase of the 2 Hz component of positive spectral flux from 40 Hz through 14 kHz in the 35–43 s window, relative to the matching steady run. Use a 20 ms Hann window and 5 ms hop. Positive means later. Milliseconds are circular shifts modulo 500 ms, not latencies, exact tempo estimates or separate stem measurements.

| Ramp | Guide | Band, seed 42 | Band, seed 1337 |
| --- | ---: | ---: | ---: |
| 120 → 119 | +138.2 ms | +124.2 ms | +108.9 ms |
| 120 → 121 | −127.1 ms | −126.5 ms | −142.5 ms |

**Decision.** The pulse moved in the expected direction in both seeds. Different accent patterns can also move this metric. Keep slow walks available. Test the 64-bar pace with guitar following the new clock and with guitar holding the old one. Check whether bass, kit and chord changes stay together. Local helpers are `research_notes/TempoCheck.java`, `tempo_walk.py`, `tempo_metrics.py` and `tempo_listen.py`. The audio and clock traces are under `data/eval/tempo_walk/`.

<a id="prompt-span"></a>

## 26 • January 1, 2027 — Give audio prompts another three seconds

**Source.** Daniel hears the prompt as a major influence on the band and wondered about extending interpolation. Studio's `HttpMusicCoCaSidecar.sendToA2a` omits timing fields. [Prompt Roulette](src/mrt3_goose/prompts/server.py) defaults to six seconds and at most six pushes. [The worker](src/mrt3_goose/prompts/morph.py) sends the first immediately and originally waits six divided by the number of pushes between changes. Six pushes give five seconds of waits. With fewer distinct tokens the span can be shorter still. A single destination is sent directly. The Java console's ladder and knob timers are separate.

**Working option.** [Groove walk](clients/java/guide-lab/README.md) can request a first-to-last interval for future Roulette sends. This session setting lives in the updated local sidecar. Original timing stays the default. Applying a new duration does not send a prompt, alter a running transition or override an explicit request duration. The optional schedule uses the monotonic clock and records dispatch offsets in the morph status. Bridge work can delay arrival. With a simulated bridge and six pushes, observed 5.0202 s on the original schedule and 8.0052 s for an 8 s target. No live bridge or speaker timing measurement.

**Six matched local A2A renders.** Kept §24's Stay tight guide and synthetic lead throughout the comparison. Used the existing Cotter SOS dynamic prompt ladder at depth four. Hold at index 7, or move through 8, 9, 10, 11, 12 and 14. Use the same destination at model frame 400. Dispatch the six updates at frames 275, 300, 325, 350, 375, 400 for the nominal original schedule and 200, 240, 280, 320, 360, 400 for the longer one. This isolates earlier preparation with the same route and arrival. It uses saved style tokens, without rerunning Roulette's embedding planner or the live bridge. All twelve output codebooks matched the stay control before each change in each seed. No full-take drone flags.

**What I heard.** In these two pairs the electronic keyboard lines stand out. The eight-second approach sounded more gradual in the first pair. The shorter version also made a plausible musical change in the second. The high part still competes for room. Keep 8 s as a listening option and check another prompt pair with a live guitar before changing defaults. [Listen blind](data/eval/glide_compare/index.html). The helpers are `research_notes/prompt_glide_trial.py`, `glide_compare.py` and `glide_listen.py`. All three listening sets from §§24–26 use whole-take matching to −21 LUFS. Originals and manifests remain separate in their local experiment directories.

<a id="guide-algorithms"></a>

## 27 • January 1, 2027 — Which part of the guide makes a musical suggestion stick?

**Source.** Daniel asked which algorithms to explore if Groove walk holds up in play. [GroovePath](clients/java/guide-lab/src/main/java/com/mrt3/guide/GroovePath.java) repeats a one-bar grid at a held position. In §24 the change of feel was ambiguous and several guide features moved together. In §26 the prompt changed the character of the upper part. These are proposals. No new trials or changes to playback.

**First test.** Check by ear that the fixed tight and half-time guides produce distinguishable band performances. Then keep the kick, pad, swing, prompt, guitar and paired seeds fixed. Over four bars compare keeping the original rhythm, moving the snare from beats two and four to beat three, thinning the hats alone and doing both. Hold for four bars, then remove the kit for four. Record levels and include a one-hit snare control on beat two to check whether fewer hits explain the result. Listen to the band alone for a new feel that survives release. Swap the guitar phrase after landing. If a single cue works, see how briefly and quietly it can be sent.

**Further directions.** Protect the main accents while changing just the ending every fourth bar. Compare that with equally many changes scattered through the phrase. Derive a short rhythm from recent guitar attacks and try echoing it or accenting its gaps on the following bar. Compare with a rhythm from a different phrase. Let a pedal capture two bars of accents from the isolated generated band, then use a sparse guide to suggest that feel later over fresh harmony. Check recognition against an unrelated rhythm. Start with manual capture and a single replay to avoid self-reinforcement.

**Prompt timing.** The tempo walk uses musical time while Roulette currently schedules seconds. Try placing the same six prompt steps on the moving beat grid. Hold the drum arrival fixed and have the prompt finish one bar early, together or one bar late. Log actual dispatches. Listen for a transition that feels prepared and leaves a clear opening for the player's next phrase.

<a id="studio-guide"></a>

## 28 • January 1, 2027 — Can the order of the change steer the band?

**Source and decision.** Daniel wanted to try the live controls inside Practice Studio and asked about a library of presets with interpolation modes. [Groove Lab](clients/java/guide-lab/README.md) is now a Studio tab (⌘6) backed by the Java editor in this repo. Studio owns transport, A2A send and room monitor. The live guide supplies the clock, including during a slow walk. The starting bed is two bars of Am7 and two of D9 at 120 BPM. The guide and edits last for the session. The optional prompt duration uses Studio’s managed Roulette process.

**Keep the knobs separable.** Sixteen [patterns](clients/java/guide-lab/src/main/java/com/mrt3/guide/GroovePreset.java) specify drum hits, accents and swing. Six [paths](clients/java/guide-lab/src/main/java/com/mrt3/guide/GroovePath.java) control when those hits change. Keep the pad, tempo, density, send level, prompt and Coherence fixed when testing paths. The earlier density rule could make a quiet hit louder at A if B accented that same step. Density now applies independently at each endpoint.

**Engineering checks.** The simulator loaded the local [kit and editor](data/eval/jfugue/groove_v1/studio.png). All 333 Studio and 17 Guide Lab Java tests passed. A local replay through Studio’s fake devices walked from 120 to 121 BPM over 64 bars while moving to half-time and releasing the kit. The display chord matched the renderer on every 512-frame poll through 260 beats. Muting the room left a nonzero primary send. A separate four-bar sweep rendered every ordered pair of different presets through all six paths at 120 BPM, default faders and a calculated +6 dB send. All 1,440 runs reached B at beat 16. The largest guide peak was about −2.7 dBFS before Studio’s soft clip. Local checks are in `research_notes/WalkCheck.java` and `research_notes/Presets.java`. These are guide checks. The combined guitar level, speaker timing and band response on the rig remain open.

**Listening test.** Compare Tight → Sparse half-time via Snare first, Hats first and Strip back over four bars. Both endpoints have straight timing. Does moving the backbeat first invite a different guitar line? Does thinning to the shared hits help the band find its own route? Include Stay tight. Hold the destination for four bars before fading the kit, then play a different phrase. Record whether the new feel lasts, the bass follows the next chord and the guitar can still redirect the band. Try Straight hats → Swung hats separately to isolate offbeat placement. Those patterns differ only in swing, so all six paths give the same guide for that pair. Count distinct audible outcomes before expanding the library.

<a id="guide-mix"></a>

## 29 • January 1, 2027 — How much guidance should the player hear and the band receive?

**Source.** Daniel proposed using FM9 effects to explore guide modulation, then asked whether Practice Studio could automate Ladiocast or use a purpose-built Mac mixer. [Routing notes](clients/java/guide-lab/ROUTING.md) record the saved Studio settings, disconnected-FM9 screenshot, Ladiocast scripting dictionary, FM9 USB map and candidate Java effects. The normal FM9 recording pair remains unknown. This entry records a design discussion. No hardware audition, live AppleScript call or new A2A render was performed.

**Mixer proposal.** Start with separate guitar and guide sends, source meters, a combined peak meter and an independent room monitor. Studio already holds the guide before its monitor split. A built-in mixer could add a selected FM9 pair to the model send and keep guitar capture alive when the guide stops. A standalone menu bar mixer would be useful for other apps but needs a separate guide feed to measure and control both sources. Ladiocast can set fader levels and input gain by script. It cannot confirm which device occupies a strip through that interface.

**Give me space.** Keep one prompt, Coherence, tempo, guitar recording and room mix fixed. Compare an unchanged send with a gradual guide reduction over two bars, a four-bar hold and a two-bar return. Compare a kit-only reduction with turning down the whole guide. Try the same intervention after a planned A → B landing. The player should hear more space to change the next phrase while the bass still finds the next chord. If a manual change works, try a hold-to-reduce pedal and restore the previous level on release. A separate guitar mute pedal would remove the player's influence instead.

**Balance check.** Repeat §08's phrase swap and rest with measured guitar-over-guide ratios of 0, +6 and +9 dB. Match combined input RMS across conditions over a common played passage. Keep trims fixed through each paired take, including rests. Log both source levels, summed peaks, actual timing and any dropouts. A fader position alone cannot establish a ratio. Listen blind to the band alone and record whether the new pocket persists, the bass tracks the harmony and the guitar still changes the response.

**First effect.** With the kit silent, compare a sustained pad with straight and swung eighth-note tremolo. Use the same eight-bar lead-in, two-bar suggestion and eight-bar release. Match levels, keep a little harmony under the pulse and use the same route for bypass. Listen for the rhythm in bass and comping as well as drums, especially after release. Check encoder changes separately from musical adoption. The codec's frame rate alone cannot establish either result.

**Next effects.** Compare filter opening alone, soft drive alone and both, controlling for loudness. Try dotted-eighth echoes on short stabs separately. Keep long reverb, shimmer, phaser and rotary as lower-priority hypotheses. Check for old chord tails and loss of rhythmic clarity. Use FM9 blocks for an optional listening screen and favor clocked Java processing for repeatable paired trials. Revisit a shared hardware and software control layer only if a hardware treatment adds a reproducible musical benefit.

<a id="follow-the-band"></a>

## 30 • January 1, 2027 — Can Studio follow a groove the band invents?

**Source and listening goal.** Daniel proposed fading out the guide drums, listening for a new rhythmic idea in MRT3’s response and gradually reinforcing it with a new JFugue guide. The player could press a pedal when a pocket feels worth keeping. For example, the drummer moves the backbeat from two and four to three. A quiet accent on three might help it stay there while the guitarist tries a new phrase.

**What exists.** Groove Lab can fade the kit to silence over two bars and keep the pad going. Studio Mixer’s default Give Me Space gesture reduces the drums on the model send by 12 dB, leaving some guidance. The mixer sees the audio going into Hello A2A. The local upstream source keeps generated stereo samples separately for export in `HelloA2aProcessor.mm`. I found no live band audio return in Studio. Verify an isolated, read-only capture path and measure its offset against the transport before using it. Keep returned audio out of the send.

**First probe.** Replay existing band-only renders in streaming blocks at fixed tempo. Compare the generated groove before withdrawal with the last four complete guide-free bars. Map recurring attacks in low, middle and high frequency bands onto Studio’s 16-step grid. Estimate swing separately. Treat these as clues to accents, since bass and keys can resemble drum attacks. Check by ear whether the suggested accents fit. Reject fills, silence, ambiguous phase and low-confidence changes. Leave the kit out if there is no convincing new pattern.

**Intervention.** Freeze the candidate before re-entry so the detector cannot keep reinforcing its own guide. Try one or two accents on the next downbeat-aligned bar and fade up over four bars. From identical history compare leaving the kit out, restoring the old pattern, introducing the proposed pattern and introducing a different pattern with matched hit count and level. Keep pad, guitar, prompt, tempo and Coherence fixed. Withdraw the kit again. Listen for persistence in the band alone, stable harmony and a response to a changed guitar phrase. This is an untested proposal. No new renders or hardware measurements.

<a id="follow-probe"></a>

## 31 • January 1, 2027 — Can Java turn the return into a JFugue pattern as it plays?

**Source and scope.** Daniel asked whether Studio could hear a rhythm and write its own guide. A local [Java probe](research_notes/FollowTheBand.java) read §24’s ten existing Cotter s0400 band-only WAVs in blocks of up to 512 stereo frames at 48 kHz. It assumed beat one at sample zero, 120 BPM and 4/4. It used a rolling four-bar history, kept attacks recurring in at least three bars and estimated eighth-note swing from high frequencies. Once per bar it built a new 16-step pattern directly from the attacks and passed it through Groove Lab’s JFugue compiler. Low, middle and high attacks are guesses for kick, snare and hats. Bass and keys share those ranges.

**Known rhythms.** The first algorithm heard phantom snares on the pad. A narrower midrange test using two adjacent 20 ms windows left that control empty. On 16 presets with the same kit used to tune the probe, it found 107 of 116 occupied sixteenth-note positions with no extra positions, ignoring voice and velocity. On the individual rows it found 99 of 99 hats, 14 of 26 snares and 26 of 37 kicks, with one extra on each row. It recovered 50% and 63% swing on the two hats controls. These are development checks on repeated patterns.

**Moving backbeat.** With the same hats and kick, the programmed snare moved from two and four to three at the start of bar five. The detector kept two and four through bar five, left the snare row empty after bar six, then showed three after bars seven and eight. It also proposed an extra kick after bar eight. The listener could see a new backbeat emerge over six seconds at this tempo. A single fill should be tested separately.

**Processing time.** In one warmed offline replay, the 99th percentile was 0.007 ms per full 10.67 ms input block and 0.54 ms per [pattern update](data/eval/follow_the_band/patterns.txt) including compilation over 120 updates. This excludes file reading, device I/O, live inference and scheduling. The first pattern needs eight seconds of history at this tempo. The Java probe did not connect to Studio or send a guide back.

**Next-bar check.** An [offline scorer](research_notes/follow_next_bar.py) compared the high row to increases in FFT magnitude above 6 kHz in the next complete bar. It used a 20 ms Gaussian width for proposed hits, 5 ms bins and mean-centered correlation, scoring empty predictions as zero. Across bars 6–15 of each take, [mean correlations](data/eval/follow_the_band/next_bar.txt) were 0.347 for the updated pattern, 0.302 for the pattern frozen at bar four, −0.050 for the updated pattern shifted by one eighth and 0.391 for plain offbeat eighths. The offbeat control was chosen after seeing the common timing in these takes. The frozen row was empty in one take. The runs share prefixes and only two seeds. This checks timing against the file grid. There are no drum labels for the band mixes, and the analysis includes bars with guidance still present.

**Decision.** Start with a preview that can abstain. Test contrasting guide-free pockets with independently marked backbeats and verify the return’s offset against the Studio clock. Compare with the common pulse before asking a player to lock a pattern. If a new accent stands out, let the player freeze it and ease just that accent back under the sustained harmony. Whether the band then keeps the pocket and responds to a changed guitar phrase remains open.

**Guidance experiment.** Daniel’s goal is strong steering. Save an example of the pocket the player wants to keep. Contrast the last four guide-free bars with an earlier stable four bars, looking for accents that moved, appeared or disappeared. For a move from two and four to three, try a quiet accent on three, the same sound on two, or no accent. Start each from the same history, keep the pad and prompt fixed, fade the accent in and out, and score the band alone after removal. Repeat with a hat, a muted chord and a kick separately. A different instrument may be the most effective cue for the same change. Rank the cues by whether they extend the chosen feel over silence and misplaced accents across paired seeds, then swap the guitar phrase. Save a cue as a control only if the guitarist can still redirect the band. This remains a proposed test.
