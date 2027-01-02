# MRT3 experiments with Studio Drive

**Pre-plan for Daniel, the Studio Drive team and the MRT3 research team · January 1, 2027 · Draft 1**

**First priority when Drive is ready** — Learn which combinations of guide audio and Performance controls let a guitarist invite a new groove, keep it for a few bars, then change the band's mind.

Imagine the guide drummer fading away over a sustained chord. The band plays a different backbeat. Daniel likes it and presses a pedal. Studio quietly reinforces one accent, withdraws it, and the band keeps playing in the new pocket. Daniel plays a different phrase. Does the band answer?

This plan works backward from that moment. The first deliverable is a report that can tell us when an intervention had no discernible effect, when it only made the band louder, and when it deserves a listen. The final test is playing guitar with it.

**Scope.** This is a planning document. It proposes experiments, controls and acceptance tests. It makes no changes to Studio Drive, the model, the live rig or the training recipe. No new inference, hardware test or listening judgment is claimed. Proposed settings are starting points for discovery. Keep existing live defaults.

### The first decision in one page

**Does lowering A2A Input Strength help the band leave the old groove when Studio turns down the guide drums? Does the answer depend on the audio prompt?**

| Order | What to do | What Daniel gets |
|---|---|---|
| 1 | Analyze 48 saved pilot WAVs, including six exact repeats | A trustworthy baseline for rhythm, level and timing. No generation time |
| 2 | Prove continuous capture, identical replay and a controlled routing change | Evidence of what A2A heard, with the room monitor kept separate |
| 3 | Cross drums unchanged or −12 dB with Input Strength 1.2 or 0.6. Repeat the same four arms under two fixed audio prompts and two model seeds | 16 new takes. A comparison for each prompt, including failures and reversals |
| 4 | If the answer is promising, test another prompt and swap the guitar answer. If the result is ambiguous, diagnose that first | A short blind queue and a decision about the next control worth building |

**Budget shorthand.** At 30 wall seconds per take, the 16-take screen is 8 minutes. A later 48-take sweep would be 24 minutes. The actual 29-second schedule has a generation-only estimate of about 4 minutes 41 seconds for the screen. Measure full wall time before scheduling a large batch. The first study restores the original kit. [Full release and reinforcement](#follow) gets its own longer test.

| Start here | What it answers |
|---|---|
| [First decisions and evidence](#start) | What do we know already, and what can we check without rendering? |
| [Execution and the clock](#execution) | When do we have to wait for playback? |
| [Controls to expose](#controls) | What should Drive, the guide and the Performance console each control? |
| [Performance experiments](#interactions) | How do we test the interaction between the guide and A2A? |
| [First three runs](#first-runs) | What exactly should the first agent do? |
| [Musical fingerprints](#fingerprints) | How can we measure groove, persistence, harmony and guitar response? |
| [Follow the band](#follow) | How do we detect a new rhythm, write it in JFugue and test reinforcement? |
| [Evidence and replay](#evidence) | What gets saved, and when can it be reused? |
| [Autonomy and cost](#autonomy) | How can an unattended run learn something useful within a budget? |
| [Research Director](MRT3_RESEARCH_DIRECTOR_SPEC.md) | How could a future controller run a bounded retraining campaign and bring checkpoints back for Studio evaluation? |
| [Delivery and backlog](#delivery) | What do we build first, defer, or abandon? |
| [Source map](#sources) | Which files implement the pieces today? |

<a id="start"></a>

## 1. Decide what counts as progress

Three questions need separate answers.

1. **Can the band inhabit a different feel?** Play two independent, fixed destinations against the same tempo, harmony, guitar and external prompt. At equal playback loudness, is there a repeatable difference in pulse, space or articulation?
2. **Can we steer it there?** From the same history, branch into an unchanged take and a cue. Score preparation, arrival, settling and what survives withdrawal separately. A fill can be successful punctuation while the underlying pocket stays put.
3. **Can the guitarist still lead?** Swap two matched guitar phrases after the cue. Listen for an answer, an intentional rest, or a complementary rhythm. A rigid arrangement that wins every timing score can still be a poor jam partner.

The primary deliverable for each study is a **decision**. Keep the gesture for further testing, change one part, investigate a measurement failure, or retire it with the evidence that would justify reopening it. Retain interesting third outcomes even if they missed the requested destination.

### A useful starting collection

A read-only check of local files during planning found the following stereo PCM16 renders at 48 kHz. The source recordings and render assets stay out of Git.

| Local folder under `data/eval/` | WAVs | Seconds each | First use |
|---|---:|---:|---|
| `suggest_release` | 6 | 36.96 | Reproduce the straight versus swung timing result |
| `coherence_pilot` | 24 | 36.96 | Verify duplicates and inspect cue versus release settings |
| `jfugue_pilot` | 8 | 31.96 | Compare hats, a keys handoff, a displaced answer and pad alone |
| `groove_pilot` | 10 | 31.96 | Challenge a detector with tight, half-time, step, morph and pad |

**48 files, 42 distinct decoded PCM streams.** The six Coherence 100% → 100% replays match the original six suggest-and-release WAVs sample for sample. Use them to catch inconsistent measurement and accidental double counting. Most of this collection shares two seeds, recurring inputs and a prompt. Forty-two unique signals do not supply 42 independent musical contexts. Keep the prompt glide and tempo walk collections for separate stress tests.

The saved [suggest-and-release results](RESEARCH_LOG.md#release) give a regression target. The values below are differences of the rounded full-band offbeat measurements, swung minus straight. Positive values mean relatively more attack energy near the later offbeat.

| Seed | Two cue bars | Release bars 1–4 | Release bars 5–8 |
|---|---:|---:|---:|
| 42 | +0.663 | +0.364 | +0.235 |
| 1337 | +0.754 | +0.288 | +0.052 |

The guitar stopped with the hats. A fixed Am7 cannot test chord tracking. The late contrast for 1337 was sensitive to analysis choices. Reproduce the original windows exactly, then report bars 2–4 separately to skip the immediate tail. The [Coherence pilot](RESEARCH_LOG.md#coherence) found opposite early effects across seeds when restoring full Coherence after a dip. Treat “restore Coherence to lock the pocket” as an open question.

A second warning comes from the [Java replay probe](RESEARCH_LOG.md#follow-probe). A plain offbeat pulse predicted the next bar's bright attacks better on average than the rolling estimate, 0.391 versus 0.347 correlation. The detector found a programmed backbeat change, yet it identified only 14 of 26 programmed snare positions. Beat a simple clock and a frozen pattern on fresh material before trusting automatic re-entry.

<a id="execution"></a>

## 2. Get real-time playback out of the batch loop

### Who owns what

```text
Daniel or agent chooses a question, controls, comparison and budget
    │
    ▼
Experiment runner in mrt3-goose resolves one plan and validates the time line
    ├── Studio Drive in simulation ──► actual Model Send PCM, monitor PCM, journal
    ├── Performance adapter ────────► effective knobs, roles and style by model frame
    └── matched inputs + schedules ─► local seeded MLX runner
                                         │
                                         ▼
                                 isolated generated band
                                         │
                         fingerprints, paired effects, failure flags
                                         │
                     replayable report, blind queue, next proposed test
```

Use MCP to inspect capabilities, request a bounded trial, retrieve evidence and choose the next question. Keep sample scheduling in the renderer. Drive's CLI and JUnit should be able to repeat each scenario without an LLM. Use the same resolved plan for both entry points. The experiment runner owns statistical grouping, the MLX process, search, scoring and storage. Drive owns the app controls, simulator state and mixer evidence. A fake A2A bridge can test control dispatch. It cannot generate evidence of a musical response.

| Path | Time source | Appropriate claim |
|---|---|---|
| Existing WAV analysis | File offsets | Can extract and compare features without playback |
| Drive simulator with in-memory mixer sources | `AudioProbe.advance(frames)` calls `MixEngine.renderOffline` | Can advance exact sample counts as compute allows |
| Java GrooveEngine rendered into preallocated buffers | Engine sample cursor and `TempoClock` | Can pre-render guide parts, subject to equivalence checks with Studio |
| Play in Studio, live source rings, Swing timers, real bridge | Wall clock or producer clock | Use for integration and latency tests. A fast reader can outrun a paced producer |
| MLX batch-1 inference | Sequential 25 Hz model steps run as fast as the machine allows | Measure actual throughput. No interface or speaker needed |
| Guitar playtest with Hello A2A | Device and musician | Validates the experience, drift, speaker timing, overloads and manual takeover |

### Readiness for this work

The Studio Drive plan already reserves automated experimentation for Phase 5. The Phase 2A.1 handoff at `d500bac` covers the implementation at `f643bd1` and requests another independent review before Phase 2B. Re-check the actual build at kickoff. This proposal does not assume any future MCP tool or Performance adapter has shipped.

**For a first autonomous run**, require an isolated simulated instance, discoverable versioned controls with units and limits, parameterized scenarios, retained stereo audio, a journal of applied actions, a verified end state and repeatable cleanup. Prove MCP and CLI parity on the same short case. Check disconnect, timeout, cancellation, duplicate submission and recovery with a held control. A report of “released” needs matching recovered PCM. Keep physical outputs disarmed and leave real settings, devices, MIDI, FM9 and running sessions alone.

**For a musical run**, also require a deterministic source for each lane, a continuous Model Send, a beat map and a way to represent each requested model setting in the selected export. Missing capabilities belong in the report. An offline approximation can be useful if clearly labeled and kept out of live-equivalence claims.

### Practical limits found in Drive

- At the inspected revision, one resolved request allows at most 1,440,000 aggregate frames including advances and captures, 16 named captures, 32 MiB of capture storage and 128 operations. At 48 kHz that is **30 seconds**. Validate the actual limits, wall-time deadline and retained bytes before dispatch.
- `audio.advance` consumes time without preserving samples. `measure.capture` advances time and retains samples. A series of beautifully measured one-second windows can still omit part of the music. Never join across a gap or reset a running model at a capture boundary.
- The existing mixer depth example has a one-second settling advance. Use it to validate levels. A new full-input scenario should retain every frame from its declared origin, including any pre-roll the model should hear.
- The standard simulator can load built-in source kinds. A controlled fixture that accepts a named, immutable bundle of pad, kit and guitar buffers would enable exact studies. Resolve IDs and hashes locally. Never transport unbounded PCM in an MCP response.
- The original 8 + 2 + 8 experiment used 37 seconds of input including a tail. The first compact schedule below fits today. For longer tests, propose a bounded streaming writer with continuity across chunks, or use a separately validated offline renderer. Keep one source clock, one uninterrupted codec and one model state. Do not silently shorten a slow tempo walk.

### One timeline, multiple observations

Use zero-based stereo sample-frame indices and half-open intervals `[start, stop)` in files. Show one-based bars and beats to the player. Record the origin, sample rate, meter, tempo changes, actual beat boundaries and rounding rule. At 120 BPM in 4/4 one beat is 24,000 frames, one bar is 96,000. For a walk, use the integrated transport beat trace. Rounding a succession of nominal beat lengths can drift.

For each intervention keep requested musical time, requested sample, command issue and acknowledgement, applied mixer sample, effective model-step index, first and last changed input tokens, and the observed output event with uncertainty. Leave unobserved times null. Distinguish a UI event from a model change. Store a separate wall-clock trace for performance troubleshooting.

One 25 Hz step spans 1,920 samples. Keep the containing step and sample remainder. Preserve the model's `t → t + 8` prediction relationship once at its defined alignment boundary. Feeding the ordinary runner a second pre-shifted stream would invalidate the comparison. The encoder may use a future frame when producing a token. In the old pilot the 16 s change first affected frame 399. A 37 s input produced 924 steps and 36.96 s of output. Measure lengths, priming and tail for every run.

Fit the output pulse and downbeat mapping from the common prefix or an independent calibration and freeze it across branches. Report drift relative to that map. A half-beat ambiguity, a tempo change and a different snare placement are different hypotheses. Preserve ambiguity when the pulse is weak. Never turn the model's 320 ms or a fitted offline lag into a live offset adjustment.

<a id="controls"></a>

## 3. A small set of controls with wide musical reach

**Recommendation for the first build.** Give an agent a way to set and read source trims, select a named source or pattern, schedule a gain envelope, set a Performance value, hold a specific audio prompt and recover the exact events applied. The next additions should let it mute one kit part, move one accent and vary swing without changing loudness. Save and replay the resulting schedules. A separate tool for each possible musical gesture would be difficult to test.

### Guide and mixer

| Control | State in the inspected source | First experiment or extension |
|---|---|---|
| Give Me Space | Drive IDs `mixer.space.target`, `.depth`, `.attack`, `.release` and `.hold`. Targets Drums Only, Pad Only or All Backing. UI depth −24…0 dB, attack 50…2,500 ms, recovery 100…4,000 ms | Change the target while preserving the same clock and input. Log the actual linear-in-dB ramp. The supplied depth scenario limits depth to −24…−3 dB. Use no press for the unchanged arm |
| Full drum withdrawal | Groove Lab's Fade out and Bring back currently take two bars. A −24 dB duck leaves some signal | Expose zero gain with a scheduled ramp, separate hold duration and independent return level. Verify silence on the isolated guide kit, then check the encoded mix |
| Guitar, pad, drums, Real Loops | Four standard mixer buses. Play, stop, model mute/solo and monitor toggle have Drive IDs. Trim sliders exist in Studio | Prioritize numeric model trim IDs and applied readback per bus. Test a lead trim while the pad stays fixed, then a matched total-level version. Keep monitor independent |
| Kick, snare, hats | `GrooveEngine.renderLanes` can render pad and three percussion lanes. Studio's normal split supplies pad and kit | Independently trim or remove one lane in the fixture. Dampen just the snare, keep hats steady, then return one accent on three |
| Endpoint A and B | 16 presets, three editable 16-step rows, rest/light/accent, swing 50–66% in the editor | Address a pattern by content, copy one endpoint, edit a single cell or shift one row. Rotate accents on the grid without moving the pad or the transport |
| Density and accents | Current density changes light hits and their level. The pattern and gain interact | Separate removing events from turning them down. Compare deterministic thinning, softened velocity and a level-matched full rhythm |
| Groove path | Staggered, Crossfade, Hats first, Snare first, Kick first and Strip back. Position, travel, hold, and durations of 1–64 bars in powers of two | Fix both endpoints and arrival. Compare one lane order against a step and staying put. Collapse paths that render identically |
| Harmony | Groove Lab uses sustained Am7 and D9 with shared notes. Real Loops offer recorded material | Expose chord schedule, patch, register, inversion, sustain/retrigger, release time and optional downbeat pulse independently. Save actual MIDI events or a source digest |
| Rhythmic carrier | Existing hat and keys pilot, full kit guide | Play the same times through a hat, rim, kick or short muted chord. Keep pitch content, hit count and level documented. Test instrument identity separately from rhythm |
| Tempo | Target 60–180 BPM and 1–64 bars per BPM in Groove Lab | Test ±1 BPM at fixed pace first. Compare a guitar following the walk with a guitar deliberately holding the old pulse |
| Guitar intervention | Existing matched synthetic leads, optional local DI | Switch phrase, insert a rest or delay re-entry on the same chord map. Record dry source identity, delivery level and edit span. No live pedal needed for the first trial |
| Follow the band | Local Java replay prototype | Preview, accept, reject, freeze, thin, displace and recall a candidate. Include an explicit “no reliable pattern” result |

Keep controls at the right layer. A pattern edit changes the source for all listeners. A mixer gesture can change only the model send. The Performance page's A2A Send trim can depend on the active route. First prove which path is audible to MRT3 with a known test signal. A silent Room Monitor says nothing about what reached the encoder.

### A common way to describe gestures

A recipe can express “start now”, “next bar” or an absolute beat, a duration with explicit units, a curve, a target, a hold, a return policy and the prior value to restore. Resolve that plan into an immutable event list before the run. For discrete controls use named changes. For continuous curves store their interpolation domain, update cadence, quantization and actual breakpoints. Zero gain needs an explicit mute or zero endpoint. A dB curve never reaches zero amplitude at finite dB.

Example of a **proposed experiment record** for the current instrument buses. This is data for an experiment compiler, separate from Studio Drive's scenario syntax.

```json
{
  "schema": "mrt3.experiment.gesture.v1",
  "origin": "fixture_start",
  "meter": [4, 4],
  "bpm": 120,
  "startBeat0": 32,
  "target": "mixer.space",
  "scope": "DRUMS_ONLY",
  "depthDb": -12,
  "attackMs": 500,
  "releaseBeat0": 40,
  "recoveryMs": 1000,
  "curve": "linear_db",
  "restore": "previous",
  "overlapPolicy": "reject"
}
```

Define the treatment from audible timing. Here the press lasts two bars **including** attack. The plateau lasts 3.5 seconds and recovery adds one second. A two-bar plateau would require a different plan. For holds, cancel from the current gain and confirm recovery. When two controls claim the same target, reject the trial unless it explicitly tests the application's ownership rules.

### The actual Performance page

Studio embeds `MrtConsolePanel`. Its knob deck, prompt ladder, profiles, role controls and two glide engines can all alter what the player hears. These should be experimental factors alongside audio. The table describes the Java control surface. Availability in a particular export, a simulator, the actual live host and Studio Drive must each be established.

| Performance control and bridge key | Values and behavior to preserve | Experiment priority |
|---|---|---|
| Input Strength · `input_strength` | 0–2 by 0.1. Maps to `audio` guidance on the combined input | First. Test whether a drum cue becomes more influential and whether guitar response changes with it |
| Style Strength · `style_strength` | −1…4 by 0.2. Maps to `musiccoca` guidance | First. Can a brief dip admit a new idea, and what happens when strength returns? |
| Role Strength · `role_strength` | −1…4 by 0.2. Maps to `role` guidance | Start with fixed bass + drums + other. Check Auto for sensitivity separately |
| Coherence · `coherence` | Java raw 0.800–1.000 by 0.001. Hello A2A 80% corresponds to 0.96 and 100% to 1.00 | First. Vary during suggestion and after withdrawal separately. Never send raw 0.80 intending displayed 80% |
| Auto / Bass / Drums / Keys or Other | Empty selection means Auto. Explicit combinations use canonical role order | Compare Auto and full band, then a temporary dropout. A role change alters the generation task. It cannot isolate a stem from an earlier mix |
| Input Gain · `input_gain_db` | ±24 dB by 0.5. Host gain before encoding can clamp samples | Compare against mixer balance and Input Strength in separate arms. Re-encode changed PCM and record overload |
| Temperature and Top-K | `temperature` 0–3 by 0.01, `top_k` 1–1,024 in integers | Test modest changes in the approach or after landing. Start at 1.00 and 30. Attribute each separately before sweeping combinations |
| Style Depth · `style_resolution` | 0–12 token levels. Preserve the actual post-mask vector | Compare k=4 and k=6 with one complete prompt. Check positions 5 and 6 actually contain new information |
| Prompt, preset, ladder rung and pin roles | A preset can change roles, while a prompt trajectory may reuse the same effective tokens for several steps | Pin roles for prompt experiments. Record full source tokens, reached tokens, timing and any role changes |
| Prompt Glide and Knob Glide | Separate timers, ranges, shapes, holds and smooth transitions. Knob glides quantize values and use hysteresis for discrete changes | First reproduce saved trajectories by model frame. Later vary relative phase and schedule lead/lag. Do not infer a movement from a running indicator |
| Mirror and Classic Mirror | `mirror` is a write-only alias. `mirror_mode` and `live_input_style` select behavior | Later. Test whether self-derived style reinforces the old pocket after kit removal. Apply mode before value and inspect effective state |
| Improved Mirror and style detail | `coarse_style`, `fine_style`, `coarse_fine_cutoff`, `style_linked` | Require a compatible guided export and matching host behavior. Keep out of stock batch-1 studies. Include warm-up and role handling in a dedicated protocol |
| Automatic variant drift | `auto_inc_variant`, `auto_inc_sub_variant`, `auto_inc_sub_sub_variant` and `auto_inc_interval_sec` | Disable all three in fixed-prompt comparisons. Later use a logged, replayable drift schedule |
| Output Gain and Master Volume | `output_gain_db` and `volume` | Fix during research with loopback off. A monitor-level change is a useful negative control. Loudness-match only the audition copies |
| I/O Offset | `io_offset_frames` | Hardware calibration. Exclude from sweeps, profile application and experiment restoration |

**Critical distinction.** Guitar trim changes the guitar-to-pad ratio. A2A Input Gain changes audio entering the codec. Input Strength changes the conditioning used by the generator. A stronger response to the input could mean the band follows the backing more faithfully and becomes harder to steer on guitar. Always pair a guide test with a guitar intervention before recommending the result.

**What can run offline today?** `FrontierMlxRunner.render_batch1` accepts fixed temperature, Top-K and alpha, and schedules for style tokens, roles and guidance scales. Verify support in the selected model signature. A scheduled depth can be represented by preparing each style vector with the correct masks. A changing alpha has a local research precedent in `coherence_pilot.py`. The general runner still needs an audited implementation and parity tests for alpha, temperature and Top-K schedules. Host input gain needs explicit PCM processing at the correct point. Classic/Improved Mirror, a host LFO and the live prompt mixer need separate equivalence work. Label unsupported requests and stop that comparison. Never substitute the nearest preset silently.

**Record four states.** Save what the agent requested, what the UI or bridge dispatched, what the application reported back, and what the renderer actually consumed. The knob deck coalesces pending sends. A transport acknowledgement cannot certify which values reached a model step. In simulation use a recording driver that captures console actions without contacting Hello A2A. Include fields for dropped, superseded, delayed, rejected and unobservable updates. An offline replay of the recorded trace tests the trace. A live transfer claim requires an actual live check.

<a id="interactions"></a>

## 4. How to explore a large parameter space

If ten controls each have five settings there are 9,765,625 combinations **per prompt** before counting seeds, phrases, timing or tempo. A sweep of preset names would also duplicate settings. Start with paired questions about plausible interactions. Spend the next runs only where an answer would change what we build.

### Audio prompts are part of the design

Use a **fixed prompt within a comparison** and **different prompts across comparisons**. For the same four conditions and seed, keep the prompt identical through the full take. Repeat the whole block under another prompt. The two prompt blocks can have different histories from their first frame. Make causal comparisons inside each block.

1. **Anchor A** uses the existing external prompt at k=4. The pilot's four active raw codes were `634, 805, 809, 565`. Retain the source window, encoder revision, 12-level vector when available, and the actual suffix mask. Four saved codes cannot reconstruct k=6.
2. **Contrast B** comes from a different external performance. Pick comparable loudness and compatible tempo/harmony with a different rhythmic or textural profile. Choose it before reviewing trial outcomes. Confirm that its effective k=4 codes differ. Check its unchanged take for a viable starting groove.
3. **Reserve C** from an untouched recording for confirmation. Keep related cuts, adjacent windows, gains and alternate encodings of one source together. Record selection criteria and the prompt pool, including unusable matches. Rotate reserves for future studies.
4. **Later build a small panel** of roughly six to twelve distinct prompt families. Include dense/sparse, straight/swung, percussive/sustained and keys-forward/keys-light examples. Use metadata and embeddings to narrow choices and measured baseline behavior to describe them. Test an anchor in every batch. Rotate a balanced subset of other prompts so every candidate has a comparison to the anchor.
5. **Test a moving prompt in its own experiment.** Establish fresh A and fresh B outcomes first. Compare stay A, rhythm cue only, A → B only and both. Start from identical A history. Compare step and morph with a common arrival. Use a no-change prompt dispatch as a scheduling control. Later move arrival one bar early or late.
6. **Trace the actual prompt.** Save source mix, sample span, level handling, embedding revision, any pre-quantization vector, planned and distinct sent codes, role pinning, depth, host variant settings, dispatch times and residence per state. Count effective changes. Roulette morph, the console's ladder, the optional preset Style Strength dip and Knob Glide have distinct behavior. Verify which one ran.

Never choose a primary test prompt from the future band output being scored. Keep deliberately supplied future arrangement information separate from recorded outcomes. If A and B produce indistinguishable states at fresh start, investigate prompt sensitivity, input balance or a sparser guide. Changing interpolation speed cannot establish two distinct endpoints.

### Small, interpretable experiments before an adaptive search

| Priority | Musical question | Smallest useful comparison |
|---|---|---|
| 1 | Does the effect of withdrawing drums depend on Input Strength or on the audio prompt? | Four arms under each of A and B, repeated on two seeds. Exact plan in §5 |
| 2 | Can a cue survive while the guitar keeps playing? | Straight vs delayed hats, each with two matched guitar answers. Add no-hat answers to measure baseline responsiveness |
| 3 | Does the audio prompt resist the rhythm? | Hold its tokens fixed. Cross no change vs changed rhythm with Style Strength 1.4 vs 1.0 during the cue, then restore together |
| 4 | Should Coherence change during adoption or retention? | Cross 1.00 and 0.96 during the cue with the same two values after it. Run straight and swung cues in every cell, then compare gradual ramps at the same landing |
| 5 | Does a new prompt help the guide turn the corner? | Rhythm change on/off × prompt change on/off. Test relative timing only if the individual destinations are attainable |
| 6 | Is lower sampling variability useful after landing? | Hold alpha, depth and roles fixed. Compare 1.00/30, 0.68/30, 1.00/10 and 0.68/10 after the same arrival |
| 7 | Does style detail keep the band in the old pocket? | k=4 vs k=6 with identical underlying 12 codes, same role, cue on/off. Then repeat with a second prompt |
| 8 | Does role selection affect the usefulness of a cue? | Auto vs explicit full band crossed with cue on/off. Vary Role Strength separately within each working condition |
| 9 | Does the player regain control after release? | With the guide withdrawn, restore the former guitar balance, adjust overall Input Gain, or adjust Input Strength separately. Include unchanged, matched-RMS and rest controls |
| 10 | Can cyclic automation encourage longer arcs? | Replay one recorded trajectory, the same one offset by a bar, and fixed settings. Include independent runs of each LFO before combining them |

**Groove Lock deserves a separate experiment.** In the inspected console the overlay sets Temperature 0.68, Top-K 10, Coherence 1.00, k=6 and Role Strength 3.60. From Auto it can pin the three accompaniment roles. It holds running prompt and knob glides and tries to restore saved state on exit. During active lock, a saved profile can describe the pre-lock configuration. Log live effective state independently.

Start from a fixed full-band baseline with both glides off. Compare unchanged, the sampling pair alone, depth alone, then the combined overlay. Alpha and Role Strength already equal the live baseline in this case. Confirm actual extra style codes at k=6. Separately start in Auto, then with running glides, and compare holding each glide alone with the full action. Record state restoration and guitar response under each intervention. Verify any linked tempo behavior in the active Studio source mode.

The six one-click profiles are useful **bundled** treatments. Record their resolved knobs, roles and transition paths. For example, a move from Live Default to Type-II Space changes input gain, guidance, sampling, depth, Coherence and roles together. If a profile wins a blind comparison, remove one component at a time and check the result on another prompt. Keep the original profile intact throughout.

### How to decide what to run next

- **No change in source audio or effective conditioning.** Collapse equivalent treatments, inspect routing or quantization, and record how much of the intended search was actually reachable.
- **A measured change in both prompt blocks with similar direction.** Repeat on C and fresh seeds. Estimate the smallest effective cue by reducing level or duration one at a time.
- **A reversal between prompts.** Preserve prompt-specific effects. Repeat within each family before pooling. The useful output may be “this gesture works on sparse prompts”.
- **An effect only while the guide plays.** Keep it as a temporary steering option. Test a weaker sustaining pulse and gradual release.
- **A new groove with poor guitar response or chord tracking.** Reduce the cue, restore guitar balance or change the guide texture. Re-run those paired tests before escalation.
- **Large variation or ambiguous clocks.** Add repetitions or improve the measurement. Do not open another five dimensions.
- **Reliable null.** Retain the null, its tested sensitivity and a condition for reopening. A failed attempt to reinforce a pocket can still reveal that a guide is unnecessarily strong.

<a id="first-runs"></a>

## 5. First three runs

### Run 0 — Prove the measurement before spending inference time

**Question.** Can an automated report distinguish rhythm, loudness, phase error and transient punctuation?

- Load the 48 pilot files from §1 with their native metadata. Treat legacy metadata as incomplete wherever a field cannot be recovered. Verify the six duplicate pairs, the 399 common initial output steps across the three original arms within each seed and all available codebooks. Do not infer missing control histories.
- Recompute the legacy timing table from the WAVs using the old window definitions and rounding. Compare to `timing.json`, then produce a second, independently versioned report using release bars 2–4. Plot the pulse phase, late versus straight emphasis, attack count and level per bar. Include silent and ambiguous windows.
- Run the synthetic challenges in §6. Produce one page per failure showing the expected behavior, measured response and first bar of disagreement.
- **Exit** when the old scores reproduce to their published precision, identical audio with the same clock and analysis settings gets identical features, and every deterministic challenge receives the specified treatment. Freeze that extractor revision for the first experiment. If a feature fails, keep the flag and leave that feature out of ranking.

### Run 1 — Prove the complete Studio handoff

**Question.** Can this system say exactly what changed on the model send?

1. Run the existing separated-tone depth scenario at −6 and −12 dB twice, first by CLI and then by MCP when available. Compare PCM and effective actions, ignoring run identifiers and wall times. Inspect recovery after releasing the control. The known fixture places drums on the left and pad on the right. This is a routing check only.
2. Build a continuous simulation fixture for a 120 BPM, 4/4 pad, drums and deterministic guitar. The current `GUITAR_ARPEGGIO`, `GUIDE_HARMONIC_PAD` and `DRUM_BACKBEAT` sources are useful for a smoke check. Their nominal peak labels do not specify RMS or verify musical agreement. Use an explicitly authored, compatible four-bar source bundle for the actual study. Retain individual sources and their exact alignment.
3. Capture the full timeline below twice, with a named segment for every range. Reconstruct the model and monitor streams separately using manifest sample offsets. Compare one continuous capture to a segmented version under identical automation where possible. Require no loss, duplication, unplanned gain, channel swap, clipping or monitor leakage. The primary send can be clamped, so inspect pre-clamp overload telemetry too.
4. Reconstruct the expected input independently from the sources, actual fader law, startup smoothing, gain staging and master clamp. Compare per-channel samples, peak error, RMS and first discrepancy. Compare encoded inputs. If rounding changes tokens, use Studio's verified PCM as the study source and report the discrepancy. Do not equate the two pipelines until resolved.
5. Once connected to the model, generate one unchanged reference twice without using the result cache. On the pinned deterministic stack compare all 12 codebooks and saved PCM. Change only monitor gain, repeat and expect the same encoder input. Change the actual kit send and locate the first changed token. If nothing changed, record an inaudible-to-encoder intervention at that setting.
6. **Exit** with a replayable bundle containing the baseline, a deliberate change and a negative control. Negative tests should reject a missing segment, mismatched source, repeated capture, failed cleanup and an unsupported model parameter. No music ranking yet.

### Run 2 — First guide × Performance × prompt experiment

**Question.** Does reducing the drum send free the band to change its rhythm, and does that depend on how strongly A2A follows the input or which audio prompt it hears?

**Budget.** Four arms × two fixed prompts × two paired seeds = **16 musical takes**. Use seeds 42 and 1337 for development. Add a maximum of two uncached repeats for parity if needed. Report 16 outcomes even when a condition is invalid or shows no response. Keep the repeat count separate. No new search dimensions in this batch.

**Starting sound.** Cotter s0400 8-bit, batch 1, fixed bass + drums + other, Style Strength 1.4, Input Strength 1.2, Role Strength 3.6, raw Coherence 1.00, Temperature 1.00, Top-K 30 and k=4. Mirror, drift, role changes, Pre-Swell, prompt automation, both LFOs, loopback and FM9 changes stay off. Lock tempo. Keep the same guitar going through release. Start with a sustained Am7 → D9 cycle, two bars each, and a steady backbeat. Confirm the lead fits that schedule.

Start the isolated pad at −24 dBFS RMS, guitar at −18 and kit at −30 over the same active four-bar calibration span. These are proposed levels. Check actual rendered levels and peaks, including the host gain stage. Reduce common gain for the entire comparison if needed and save it. Never normalize each treatment to erase the intended attenuation. A separate control below tests the change in total level.

| Arm | Drums at beat 32 | A2A Input Strength from 16 to 21 s | Information gained |
|---|---|---:|---|
| A | Unchanged | 1.2 | Ordinary evolution |
| B | Give Me Space −12 dB | 1.2 | Drum reduction under the usual guidance |
| C | Unchanged | 0.6 | Effect of changing the knob alone |
| D | Give Me Space −12 dB | 0.6 | Combined intervention |

The knob returns to 1.2 at 21 s in C and D. In A and B send the unchanged value on the same schedule if dispatch itself may matter. Keep the same capture segmentation in all four arms. For this first test the guidance change is a step. A later trial can compare ramps with a common arrival and steady target.

| Region | Seconds | Stereo frame range at 48 kHz | Action |
|---|---|---|---|
| Establish, bars 1–8 | 0–16 | `[0, 768000)` | Common history within prompt and seed. Fit the pulse before any divergence |
| Attack | 16–16.5 | `[768000, 792000)` | Press in B and D. Start the model guidance schedule in C and D |
| Held | 16.5–20 | `[792000, 960000)` | Keep the pad and lead unchanged. Measure verified drum reduction |
| Recovery | 20–21 | `[960000, 1008000)` | Release the hold at beat 40. Return to normal kit level over one second |
| Completion of bar 11 | 21–22 | `[1008000, 1056000)` | Restore the knob. Inspect immediate recovery separately |
| Main observation, bars 12–14 | 22–28 | `[1056000, 1344000)` | Compare three complete musical bars with a common guide and settings |
| Guard | 28–29 | `[1344000, 1392000)` | Continue input for alignment and codec tail. Exclude from the score |

Seven captures, 1,392,000 frames and 22,272,000 bytes for four float taps fit the inspected time, count and payload limits in a fresh run. Keep all seven segments. At 25 Hz the intended Input Strength schedule is `[400, 525)`. This is a model invocation schedule referenced to input time. Log the measured encoder divergence independently. Determine the longest shared prefix across audio tokens, style, role, guidance, sampling and initial state. Require equality of all output codes before the earliest effective difference. Use the measured output clock for analysis, and exclude any incomplete bar.

**Primary measurement.** For each valid output bar 12–14 compare its level-normalized full-band attack pattern with the corresponding bar of the same four-bar loop in bars 5–8. Average the three cosine distances to obtain `Y`, preserving each bar and both comparison grids. Preselect the straight 16-slot grid as primary for this backbeat study. Also show the within-take distance from bars 1–4 to 5–8 as context. Report onset density, level, timing drift and harmony separately. Declare the primary outcome unavailable if a required bar is silent or unaligned.

For each prompt and seed compute the following **before aggregating**.

```text
drum effect at 1.2       = Y(B) − Y(A)
drum effect at 0.6       = Y(D) − Y(C)
interaction              = [Y(D) − Y(C)] − [Y(B) − Y(A)]
prompt sensitivity       = interaction under prompt B − interaction under prompt A
```

Here prompt labels refer to the outer blocks. Arm letters refer to treatments inside each block. A positive interaction means a larger change by this measure when lowering Input Strength. It says nothing by itself about whether the groove is better. Show all four block results, nulls and sign reversals. Examine changes during the duck even if the band returns immediately. An interesting temporary response can justify a different product feature.

**Limits of this first experiment.** The original kit comes back. This measures recovery under renewed pressure from the original rhythm. Full withdrawal tests a different question. The three-bar observation cannot establish eight-bar persistence. The two seeds cannot establish generality. A reduction in total energy is a possible explanation. If movement appears, repeat with an unchanged balance and a fixed overall attenuation matching the lost RMS in the held window. Repeat the same targeted reduction on the pad as an additional source control. Check the guitar and harmony before developing an automatic macro.

### First confirmation budget

- **Replication** — Repeat A–D under reserved prompt C with two predetermined fresh seeds, eight takes. If prompts disagree, spend those eight on a second source from the affected family and keep C sealed for the revised hypothesis.
- **Player protection** — For the selected gesture and unchanged condition, branch each into two matched guitar answers on two fresh seeds and two contexts, 16 takes. Pair on the same history through the answer boundary within each condition. Use one held-out bed and, when available, a local personal DI. A test with synthetic guitar stays labeled synthetic.
- **Duration** — On promising cases repeat with eight clean bars after full withdrawal. Use the longer execution path in §2. Compare ordinary resumption with keeping just the pad.
- **Decision** — The initial 16 plus 8 plus 16 is a maximum of 40 planned musical takes before optional controls and duration tests. Promotion requires the controls relevant to the claim. Do not launch all stages up front.

<a id="fingerprints"></a>

## 6. Build a musical fingerprint we can challenge

A fingerprint is a time series of interpretable features plus the evidence needed to trust them. Preserve three views separately. The **input** tells us what was offered. The **band** tells us what was generated. The **paired change** estimates what the intervention contributed. Keep the room mix for routing and playability checks. Exclude it from band scoring.

### First version of the extractor

| Feature | Proposed implementation | What could fool it |
|---|---|---|
| Attack strength | 20 ms Hann windows at 48 kHz, 5 ms hop. Sum positive changes in magnitude per channel, then pool. Keep 40 Hz–14 kHz overall and 40–300, 300–3,000, 3,000–14,000 Hz bands | Bass and keys can sound percussive. Label these bands low, mid and high |
| Pattern | Accumulate soft histogram weights on straight 16-slot and triplet 12-slot 4/4 grids. Store raw energy, L2-normalized vectors and distance to grid. Preserve fine peak times and both grids | Sparse bars, swing and shifts spanning a bar line. Do not force a winner or re-align each arm to its best phase |
| Swing | Keep the old late-minus-straight statistic for reproduction. Separately estimate the weighted distribution of offbeat positions as fractions of a beat and report sample count, spread and missing beats | A syncopation or a half-time change can delete offbeats. No observed offbeats means no swing estimate |
| Pulse and stability | Track deviations from the fixed or integrated guide beat map, local drift slope, periodicity and confidence at half, nominal and double rate | A half-time backbeat can coexist with unchanged tempo. Reject beat flips and label unresolved phase |
| Density and space | Count reliably detected attacks per beat, gaps, sustained occupancy and changes in upper versus lower activity | Gain changes can cross a detector threshold. Evaluate against scaled copies and intentional rests |
| Dynamics and texture | RMS, peak, crest, a documented loudness measure, spectral centroid, band ratios and high-band flatness. Preserve unmodified outputs | Level, saturation and brightening may alter apparent novelty without a new rhythm |
| Harmonic response | Compare beat-synchronous chroma to the intended chord and plausible alternatives. Track low-register pitch confidence, arrival delay and obsolete tones across changes | Sustained pads can cover bad bass notes in the monitor. Chord inversions, shared tones and a weak fundamental can be legitimate |
| Guitar response | Paired phrase preference, change in activity after a rest, time to re-entry and independent listening for complementary playing | A shared pulse inflates correlation. Negative preference may reflect leaving space |
| Health | Silence, nonfinite samples, overload flags, phase collapse, long narrow spectral peaks and drone checks against the input and controls | A held harmony is intentional. Keep possible drones for review with their time spans |
| Style and novelty, later | Separate output-derived MusicCoCa vectors with window start/end, mix, revision and level handling. Compare against held-out references and nearest prior trials | Long windows blur fills. Reusing the conditioning prompt as the sole quality target rewards prompt resemblance |

**Mix and stem confidence.** Use the combined band for the first report. Keep unavailable instrument-level fields null. A generated drums-only role is a different performance. For instrument claims add validated stems or independent labels. The transition miner has a useful bar schema, but its stem-dependent functions cannot automatically be applied to a single stereo return. Keep source identification hashes separate from the musical fingerprint.

### Scoring rules

1. **Clock first.** Use the known transport, then estimate any constant return offset from the shared prefix. Save phase confidence and plausible alternatives. Repeat with ±15 ms shifts and 15, 25 and 35 ms smoothing for the legacy comparison. Report when the conclusion changes sign.
2. **Normalize carefully.** Store raw activity with the pattern. If an active reference or candidate has insufficient support, return a reason such as `silent`, `ambiguous_phase` or `too_few_attacks`. Never divide by an almost empty norm or fill an unavailable feature with zero.
3. **Distinguish movement from arrival.** Use `1 − cosine(current, reference A)` for departure. For targeted arrival also require sufficient absolute similarity to B and a margin `cosine(current, B) − cosine(current, A)`. Learn thresholds from independent steady A, steady B and ordinary-boundary examples, then freeze them. Allow A, B, another pocket and indeterminate as separate outcomes.
4. **Distinguish the event from the destination.** Mark the earliest credible setup, first strong landing attack, first qualifying destination bar, time the evidence was available, and longest uninterrupted run. A provisional settle rule is three consecutive valid bars. A four-bar persistence claim needs four observed bars. Record whether persistence ran beyond the clip. Preserve misses, missed early windows, doubles and one-bar returns.
5. **Use an unchanged comparison.** Report the paired difference or change from each arm's own baseline. For a target score `S` use `(S_after − S_before)_cue − (S_after − S_before)_stay`. Keep natural variation across seeds separately from exact replay checks. Count a valid failure to respond in the denominator.
6. **Protect the player.** Given generated takes X and Y for guitar answers x and y, use `0.5 × [(sim(X,x) − sim(X,y)) + (sim(Y,y) − sim(Y,x))]` with a fixed alignment policy. Contrast that preference under cue and no cue. Include a rest and a reversed intervention with guitar fixed and bed changed. Report absolute differences, especially when baseline preference is close to zero.
7. **Separate confidence and taste.** A pulse measurement can be reliable for a boring take. An unusual take can be compelling despite a low target score. Display both. Do not optimize a single aggregate “musicality” score.

### Required challenges for the scorer

| Fixture | Expected behavior |
|---|---|
| Same samples, renamed or duplicated | Same raw musical features on the same beat map. Detect duplicate evidence |
| Same pattern, gain change within headroom | Level changes, stable normalized rhythm. Near silence should abstain |
| Different attack positions at equal RMS | Rhythm moves without requiring a loudness response |
| Fill then immediate return vs sustained change | First registers as punctuation. Only the second can qualify as sustained |
| Straight, delayed eighths and a pure phase offset | Distinguish late offbeats from a whole-band time shift |
| Snare moves to three while hats stay put | Backbeat hypothesis changes without a spurious BPM halving |
| Pad alone, silence, sparse guitar, noisy transients | Quantify false hits and abstentions. Do not write a fictitious full kit |
| Same attacks, wrong harmony | Timing can pass while harmonic tracking declines |
| Half-time, third pocket, indistinguishable A/B | Permit neither or insufficient separation. Never choose B by elimination |
| Same prefix with future audio replaced | No earlier causal capture decision may change. Label analysis windows that require future samples |

Use synthetic fixtures for correctness and withheld musical excerpts for calibration. Report false alarms on unchanged takes, misses, coverage, timing error and confusion between pulse and phase. Fix thresholds using a development set. Keep a separate blinded evaluation set. If the heuristic fails to beat a simple baseline on the intended question, publish the comparison and withhold the automation.

<a id="follow"></a>

## 7. Let the band lead, then test whether reinforcement helps

The musical question is causal. A detector may recognize a pocket that would happily continue by itself. The winning guide might be a single quiet chord on the new accent even if a snare suggested it.

### First use a saved performance as a simulated live stream

1. Fade the guide kit fully out, leave the harmonic anchor and guitar alone, and mark the last measurable guide tail. Listen only to the generated stereo band. Preserve the actual tempo trace and a fixed input-to-output clock estimate.
2. Compare four complete guide-free bars against a preceding stable period. Keep accents that appeared, moved or disappeared. Require support in at least three of four bars as a starting rule. Include two-bar cycles as a later comparison. Abstain on fills, drift, low activity, insufficient contrast or ambiguous pulse.
3. Write a small set of candidates. Try one accent, two complementary accents and a sparse three-lane pattern. Encode the 16-step rows as rest/light/accent plus swing, compile with the real JFugue parser off the audio thread, and preserve each source onset's residual time error. A triplet or odd meter that cannot be represented gets a limitation flag.
4. Predict a future bar using samples available at the decision boundary. Compare against the constant offbeat, a frozen initial bar, a shifted candidate and the previous bar repeated. Evaluate held-out high, mid and low attacks separately. Add independent backbeat annotations on a small blind set. Abstentions count toward coverage.
5. Save the candidate, confidence, source span, decision time and earliest playable beat. Let a player preview or veto it. Verify the fallback leaves the kit out. Avoid coupling preview audio to the model input.

At 120 BPM, four bars are eight seconds of evidence. The old Java probe refreshed once per bar, every two seconds. The processing time for a pattern update was under a millisecond at the measured 99th percentile in warmed offline replay. Observation time, clock uncertainty and a future downbeat dominate the design. Measure load and queue latency again with live A2A.

### Then intervene from common history

Freeze the detected pattern before re-entry. Give all branches the same decision delay. Start on the same future downbeat, fade up over two bars, hold two, fade out over two, then score at least four guide-free bars. The full sequence needs the longer continuous path.

| Branch | What the model receives | What it tests |
|---|---|---|
| Leave it alone | Pad and guitar continue | How long the pocket survives naturally |
| Old guide | Original rhythm returns | Whether the original backing pulls the band back |
| Captured | Sparse reinforcement of the detected change | Whether matching the change adds persistence |
| Displaced | Same hits, sound, envelope and energy, shifted relative to the pocket | Whether timing matters |
| Simple pulse | Fixed offbeats or the original clock | Whether adaptation adds anything beyond a basic anchor |

The objective is **additional time in the chosen pocket after the second withdrawal**, compared with leaving the kit out and with displaced hits. Include chord following, tempo drift, guitar response and audible quality. If the pocket survives equally well with no guide, save it for recall and leave it alone. If only displaced hits produce an interesting third feel, preserve that as a separate discovery.

Use two passes for the first offline implementation. Generate a prefix, make a causal decision, then replay the same prefix plus each scheduled continuation. Leave enough unchanged lead time for codec context and scheduling. Confirm the regenerated prefix through the decision point in all 12 codebooks. A full-file analysis that sees the future is allowed only as a labeled diagnostic. Later optimize by reusing validated state. In live mode use an isolated, read-only return with timestamps, bounded buffers, underrun reporting and an immediate manual cancel. The raw return must never be routed into the model send by this feature.

<a id="evidence"></a>

## 8. The experiment record and its lifecycle

Use a human-readable plan, append-only evidence per attempt and a rebuildable local SQLite index. Reuse the transition pilot's approaches to provenance, opaque listening IDs and review queues. Keep experiment IDs separate from corpus performance IDs. Store media, databases, model artifacts and large reports under the ignored `data/` tree.

```text
data/eval/experiments/<study-id>/
  design.json                      frozen hypothesis, factors, thresholds, splits, budget
  trials.jsonl                     resolved comparisons and seeds
  attempts/<trial-id>/<attempt-id>/
    manifest.json                  lineage, status, timing, errors, hashes
    drive/                         verified source evidence or immutable local reference
    model-send.wav                 assembled 48 kHz stereo float32
    controls.jsonl                 requested, dispatched, reported and effective values
    beat-map.json                  time origins, samples, changes, uncertainty
    input.npy                      eight-codebook encoder output
    band.wav                       original generated stereo PCM
    output.npy                     all twelve codebooks
    features/<extractor-id>/       beat and bar series, flags, summary
  comparisons/                     per-block effects and exclusions
  blind/                           opaque loudness-matched clips and questionnaire
  private/                         local mapping key, outside reviewer access
  report.md                        conclusions, caveats, budget and next question
```

### Minimum contracts

| Record | Fields needed to reconstruct the claim |
|---|---|
| Study | ID, version, musical objective, primary comparison and window, controls, factor ranges, randomization seed, budget, stopping rule, reference and holdout assignment |
| Trial | Design row, parent trial if adaptive, group sharing history, arm, model seed, guide seed, prompt family, source and guitar IDs, tempo/meter/chords, resolved gesture list, expected sample count |
| Attempt | Unique execution ID, environment, relevant code and binary digests, Drive run, fixture generation, build and dependencies, model signature and digest, parameters, health flags, exit cause, retries, per-stage wall times |
| Audio | Tap, channel order, format, start sample, frame count, full-file and decoded PCM hashes, pre-clamp peaks, RMS, calibration region, source gain, dropout counts and one pass through the correct clock |
| Control event | Owner, parameter, unit, intended beat/sample, quantized value, command/readback times, actual effective step if observable, prior value and result |
| Fingerprint | Source digest, extractor and grid versions, usable spans, channels, raw and normalized arrays, confidence, exclusions and feature-specific missing reasons |
| Comparison | Matched pair IDs, reference provenance, individual scores, paired differences, uncertainty, censoring, technical failures, musical misses and surviving alternative explanations |
| Listening judgment | Anonymous clip ID, session, question, optional rating, “neither”, response time, repeat consistency and reveal status |

A study can produce a new analysis version without changing any audio. Keep the original score alongside the new one. Index by prompt, effective settings, control history, tempo, source, seed, outcome and failure type. The first useful query should be “find all changes that lasted at least four clean bars without a large gain increase, then show their guitar answers and matched controls.”

### Acceptance and caching

- Validate the run verdict, scenario version, parameters, source and build identity, executed steps, active fixture, cleanup, disarmed state and artifact digests. Reject missing or mismatched evidence. Bound local file access to the intended run. A failed scenario can retain WAVs. Having a WAV alone is insufficient.
- Join each tap by `startFrame` and `frames` within one generation. Require exact contiguous coverage of the intended interval, stereo at 48,000 Hz, finite samples and equal timeline lengths. Preserve actual left/right ordering and sample positions. Never fix a comparison by independently shifting one stem.
- Read WAVs with `soundfile`. Verify shape `(N, 2)` and rate. Hash the exact canonical float32 stereo encoder input, including shape and rate. The runner caches by the caller's `clip_key`. Passing `"swing"` for two different clips in one worker could accidentally reuse tokens. Include PCM identity, encoder revision, state initialization and priming policy in the key.
- Key model results by the input tokens, exact export identity, runner/build revision, effective per-step conditioning, seed and state lineage. The current file fingerprint uses size and modification time. Add a stable content digest to the experiment manifest. Verify full codebook shape `(T, 12)`, range, token and audio hashes and output length `T × 1920` on every reuse. Compare on-disk PCM with on-disk PCM.
- Classify equivalence at three levels. Identical guide events can have different rendered levels. Different PCM can encode identically. Different slider values can map to the same effective conditioning. Save every requested treatment while computing each identical effective run once. Deliberate parity checks must bypass caches.
- Keep one new attempt per retry and atomically publish a completed manifest after validation. Resume only verified stages. A missing primary bar, an inaudible cue, a model crash and a valid musical null are different outcomes. Never discard failed seeds to improve a ranking.

### Where implementation would live

| Owner | Proposed first deliverable |
|---|---|
| `mrt3-goose/src/mrt3_goose/experiments/` | Pure loaders, time mapping, fingerprint extraction, paired analysis, trial design and evidence index. CPU fixtures without MLX imports |
| `mrt3-goose/scripts/` | One CLI supporting plan validation, import, dry run, execute, resume, score, compare and blind packaging. Configurable roots, workers and backend |
| `mrt3-goose/clients/java/guide-lab/` | Deterministic guide rendering, reproducible pattern edits and a future capture preview. Keep MIDI parsing off the audio callback |
| `practice-studio/studio-drive` and `studio-app` | Scenario execution, safe fixture references, time and evidence, eventually a recording Performance adapter. Follow the existing Drive review sequence |
| `mrt3-goose/clients/java/mrt-core` and `mrt-ui` | Canonical knob metadata, profile expansion, role and glide behavior. Avoid a second hand-maintained range table in production code |

The CLI operations and experiment package above are proposed. Keep the first PR limited to importing saved evidence, synthetic challenges and a report. Before extending MLX scheduling or any model internals, audit the actual upstream implementation and propose a separate tested change.

<a id="autonomy"></a>

## 9. Run budgets, search and listening

### How long will it take?

One **take** is one condition, prompt, input and seed. One four-arm **block** shares a prompt, seed and starting context. The term “iteration” is too ambiguous for budgeting. Show counts of planned rows, unique encodes, unique model calls, repeats and cache hits before starting.

| Work | New takes | At 30 s per take | 29 s of audio per take at 1× | Estimated MLX loop alone at 1.65× |
|---|---:|---:|---:|---:|
| Re-score the 48 existing files | 0 | 0 generation | 0 generation | Analysis time only |
| Single four-arm block | 4 | 2 min | 1 min 56 s | 1 min 10 s |
| First two-prompt screen | 16 | 8 min | 7 min 44 s | 4 min 41 s |
| Screen plus a reserved prompt | 24 | 12 min | 11 min 36 s | 7 min 02 s |
| Screen, replication and guitar answers | 40 | 20 min | 19 min 20 s | 11 min 43 s |
| Example larger batch | 48 | 24 min | 23 min 12 s | 14 min 04 s |

The earlier six 36.96 s outputs took 134.68 s inside the generation loop, about 1.65 audio seconds per wall second. Estimates above use nominal input length and a rounded rate. They exclude startup, scenario setup, guide rendering, input encoding, file I/O, validation, analysis, cache effects and repeats. A wall-paced source followed by a separate offline generation pass incurs both costs. Live simultaneous generation instead pays for actual playing time. Do not extrapolate the earlier figure to a different model signature or batch mode.

**Measure first.** Time a cold run, a warm unchanged run with caches bypassed, one paired block and one fully cached replay. Save wall time per stage, first-result time, sustained unique takes per minute, peak memory and disk bytes. Compute ETA from remaining distinct work and recent warm durations. Report p50 and upper-tail duration only with adequate samples. Include the startup penalty for a fresh JVM per CLI run. An offscreen Drive run can still need a graphical session.

**Optimize in order.** Analyze saved files first. Reuse verified input audio and tokens across prompts where possible. Keep one local model worker warm and limit CPU analysis concurrency until measured. Only then share model prefix state. Require identical post-branch PCM and all codebooks against a full replay, including PRNG state and all effective schedules. Branch at the first changed conditioning step, never just the score's musical boundary. Reusing eight bars across four arms can save at most three copies of those eight bars per block. Storage, state copying and setup still cost time. Cloud scaling is a separate decision.

### A search policy that fits an evening

1. **Calibrate** with Run 0 and Run 1. No tuning against a broken detector.
2. **Screen** one two-factor question in complete matched blocks. Randomize execution order between blocks. Preserve an unchanged control, a repeated reference and the real effective values.
3. **Replicate or stop.** Inspect prompt-by-prompt effects and failures. Spend the next eight takes testing the most important uncertainty. If a pulse fools the detector, improve that test before searching more settings.
4. **Map the useful region.** With two or three active factors, try a small three-level dose comparison or a complete two-level three-factor design. Eight combinations × three development prompts × two seeds is 48 takes. Reserve fresh material outside this set. For continuous fades, start with eight balanced, space-filling recipes from the existing Sobol design, each paired with a fixed reference in its context. Budget references explicitly. Do not independently randomize a new prompt for every recipe.
5. **Refine only where warranted.** Compare recipes on movement, persistence, stability, harmony, guitar influence and cue cost. Keep alternatives where one quality improves at the expense of another. Explore a few surprising cases as well as apparent winners. Consider Bayesian optimization after a simple model can predict held-out effects better than a constant or nearest-neighbor baseline.
6. **Confirm independently.** Freeze the recipe, score version and decision rule. Use new seeds, prompt families, beds and guitar performances. When there are enough independent recordings, estimate uncertainty by resampling whole recordings and report leave-one-recording-out results. Early pilots should show individual pairs. Correlated bars and branches do not increase the independent recording count.
7. **Decide.** Distinguish findings that transfer reliably, findings specific to a prompt family, unexpected discoveries and no detectable change. Only ear-verified candidates advance to a live preset trial.

For exploratory visualization start with paired dot plots by prompt and heat maps of measured effects. Use normalized feature distances to find near-duplicates and outliers. If the collection grows, trial embeddings and clustering on steady states separately from paths. Check whether groupings survive gain, seed, prompt and instrumentation changes. A projection on a screen cannot establish musical similarity.

### Bound what an agent can do

Start each study with an explicit maximum for trials, new render seconds, retries, elapsed time, storage and concurrency. Show a dry-run estimate and the remaining budget on every decision. Start local with a single MLX worker, no cloud spend and no hardware operations. Cache hits remain visible. Add cancellation points between safe stages. A timeout with uncertain execution requires status reconciliation before retry.

Stop on lost isolation, a failed release or restore, inconsistent common history, corrupt evidence, unplanned clipping or exhausted budget. Preserve partial work. Early musical termination can bias a survey against slow changes. For the first study render complete takes, including dull ones. Later record every truncated take with its rule and last observation. No agent may silently change a frozen comparison after seeing results.

Keep personal DI and generated takes local. External listening services, cloud jobs, persistent preset changes and operation of a live rig are separate choices. The live validation step requires deliberate arming, an isolated return path, manual priority, a stop action, controlled levels and an independently checked zero-feedback route.

### Spend Daniel's listening time where it changes the decision

Prepare a short blind queue with an unchanged comparison, the strongest reproducible candidate, an unexpected third pocket, a scorer disagreement, a poor case and a hidden repeat. Shuffle order and use opaque IDs. Match playback with constant gain per excerpt or take under one declared policy, aiming for −21 LUFS where headroom permits. Preserve dynamics, record true peaks and retain originals. Keep identifying parameters and the key inaccessible to the reviewer.

First hear the band alone in the clean release bars. Then hear preparation and landing, followed by the guitar context. Ask separately which pocket emerged, whether it lasted, whether it invited a different phrase, whether the answer mattered and whether anything sounded wrong. Allow “neither” and “can't tell”. Store judgments before revealing the conditions. A small blind queue can calibrate the measurements. Daniel's experience while actually playing is the final test of playability.

<a id="delivery"></a>

## 10. Delivery sequence and research backlog

The order below is specific to this research project. The existing Studio Drive delivery and review plan remains in charge of its own milestones. Begin implementation when Daniel considers Drive ready. No live integration or new server work is required to draft the measurement design.

| Milestone | Deliverable | Demonstration that closes it |
|---|---|---|
| M0 · Fingerprint | Importer, fixtures, extractor, comparison report | Run 0, with all duplicate pairs recognized and all missing data explicit. Zero MLX calls |
| M1 · Reproducible inputs | Drive artifact reader, timeline validator, fixture and source check | Run 1, including a deliberately broken capture and verified recovery after a held action |
| M2 · Performance controls | Console metadata, recording driver, static and scheduled conditioning | Trace a change of Input Strength and an unchanged control through requested, dispatched and effective values. Reject an unsupported setting |
| M3 · First decision | Bounded runner, study plan, four-arm comparison and blind queue | Run 2 with every trial accounted for. Decide whether to repeat, change the question or stop |
| M4 · Preserve the guitarist | Independent phrase and bed substitutions, full withdrawal, longer timeline | Show apparent winners and failures with matched controls on new material. No promotion from a single vamp |
| M5 · Follow and reinforce | Causal candidate generator, preview, freeze, replay and comparison | Beat simple prediction controls, then test benefit over natural persistence and a displaced cue |
| M6 · Autonomous exploration | Budgeted batch planner, balanced prompt panel, indexed archive, follow-up selection | A repeatable batch can finish, cancel, resume, explain the next comparison and surface unexpected or null outcomes |
| M7 · Transfer to the rig | Explicit live validation protocol and proposed preset | Demonstrate musical benefit with Daniel playing and with manual cancellation. Leave presets unchanged until accepted |

### First implementation tickets

- [ ] **EXP-003a** — Read the four legacy directories and normalize their distinct layouts. Check native sample rate, shape, paired history, source labels and PCM duplicates. Preserve the six repeated takes as regression cases.
- [ ] **EXP-003b** — Produce synthetic fixtures for the challenges in §6. Include deterministic expected beat grids, exact sample boundaries and labels. Set separate tolerances per measurement.
- [ ] **EXP-003c** — Reproduce the legacy timing score and add gain-independent onset patterns, phase confidence, abstention and duration. Build a local report showing all seeds and the output clock against the guide.
- [ ] **EXP-001 / 002** — Verify CLI and MCP replay, import complete stereo captures and align them with a synthetic four-bar musical fixture. Include negative tests for metadata, loss of continuity and wrong taps.
- [ ] **EXP-004 / 005** — Persist attempts, effects, exclusions, opaque blind sets, genuine duplicates and independent user ratings. Exercise interruption and cache invalidation.
- [ ] **EXP-006a** — Compile the first Performance schedule and prove that the two requested Input Strength values reach the export and change the intended conditioning. Show that the unchanged arm is untouched.
- [ ] **EXP-006b** — Generate a dry-run matrix with the 16 unique take identities, actual prompt tokens and source checks. Run the first complete paired block before the remaining blocks. Publish a decision even if the result is null.

### Retain the broader experiment list

| Backlog | Question and first comparison | What would earn further work |
|---|---|---|
| EXP-006–007 | How much guidance, from which instrument? Compare −6, −12, −18 and −24 dB, unchanged and fully silent. Compare hat, kick, snare, shaker and muted keys at matched timing | A weaker or sparser cue works across fresh contexts |
| EXP-008–011 | Swing, half-time, duration and fade shape. Change one accent with a matched hit-count control. Compare half, one, two and four bars before trying eight | A lasting change at constant tempo with reliable arrival |
| EXP-012–013 | Can sustained harmony replace a Real Loop? Compare recorded, rhythmic synth, held version of the same patch, then a soft downbeat. Use slow and fast chord schedules | Similar harmonic and timing stability, more rhythmic freedom and a satisfying monitor mix |
| EXP-014–020 | Release, observe, capture, reinforce, challenge, recall and evolve | A captured idea survives a second release and still admits a new answer |
| Phrase resurrection (proposed after Run 2) | Find a 20–30 second phrase by ear with guides alone. Bookmark it, branch with guitar, then replay the original input from reset in a fresh process without a render cache. See `practice-studio/docs/STUDIO_DRIVE_PLAN.md` under Phase 5 | Measure time and takes to find a keeper, time to recall it, exact output token and PCM equality on recall, and whether the guitar can take it somewhere new |
| Next jam (proposed, related to EXP-028–030) | Request one guitar-free take at a time. Walk from the current jam by changing one or two compatible settings, jump further on demand, or step back and branch. Honor pinned controls and exclude sealed prompts. Catalog each take and its parent for replay. See `practice-studio/docs/STUDIO_DRIVE_PLAN.md` under Phase 5 | Compare against independent random draws at equal budgets. Measure time to first keeper, distinct keepers per session and whether small steps sound related |
| EXP-021–023 | Coherence, prompt duration and coordination. Use the same target and token route with a common landing. Test 5 vs 8 s first, then beat-relative lead/lag | A different approach improves preparation or persistence without flattening guitar response |
| EXP-024–025 | Interpolation mode and very slow tempo walks | Distinct realized trajectories, correct landing, intact chord phase and dependable partial cancellation |
| EXP-026–027 | Guitar balance, Input Gain, Input Strength, sampling and role interactions | Guitar influence survives under matched total RMS and on a second bed |
| EXP-028–030 | Small designed sweeps, novelty detection and adaptive refinement | More reproducible discoveries per unit of render time than a simple balanced screen |
| EXP-031–032 | Stable pocket groups and observed transitions | Independent recognition of destinations and evidence for routes across different performances |
| EXP-033–034 | Proposed presets and personalized ranking | Held-out blind judgments agree with the ranking and Daniel wants to use the gesture again |

### Decisions to revisit with evidence

| Open question | Starting choice | Reopen when |
|---|---|---|
| Should a cue be quiet throughout or present only briefly? | Test both against a no-cue control | A temporary cue reliably survives removal |
| Which prompt should be the default? | Keep the old anchor for replication and rotate independent contrasts | The direction of an intervention depends on the prompt family |
| Should the MCP server own musical search? | Keep search beside the seeded runner. Drive executes bounded, replayable application actions | A specific experiment needs an application observation the runner cannot obtain |
| When do we need a long-running renderer? | Use compact cases for integration, retain long studies in the backlog | Four clean bars are inadequate, the tempo slows, or the loop needs a second withdrawal |
| Do we need additional audio separation? | Keep frequency bands provisional and support abstention | Unresolved instrument attribution changes the intervention decision |
| When do we need retraining? | Keep Cotter s0400 and existing control paths as references | A specific musical goal repeatedly fails controlled audio, prompt and Performance tests despite valid measurements |
| When should a result become a knob? | Offer a reversible preview with the supported range and known failure cases | Replication, blind preference and a player-controlled live trial agree |

### What the agent should hand back

One short report should answer the following without opening a database.

- What musical question did we test, which controls moved, and did those changes reach the model?
- What happened before, during and after, against the matched untreated takes?
- Did the result survive a different prompt, guitar answer and chord schedule? Which contexts reversed it?
- Which findings depend on an uncertain clock, weak classifier, level change or instrumentation guess?
- How many runs were planned, cached, executed, failed, excluded or inconclusive? How much time did each stage use?
- Which few blind excerpts will teach Daniel the most? Where are the replay recipe, raw evidence and proposed follow-up?
- Which decision does the evidence support now, and what result would change that decision?

<a id="sources"></a>

## 11. Source map for implementation

This document was based on the local working trees on January 1, 2027. The `mrt3-goose` checkout was based on `1f0fed1` with additional local work, including Groove Lab and research notes. The sibling Studio implementation inspected was `f643bd1` with the Phase 2A.1 handoff at `d500bac`. Local upstream Magenta was `2adbefa`. These revisions identify the inspection context. Recheck capabilities and record the actual dirty-tree and binary fingerprints for each future study.

| Topic | Source to inspect |
|---|---|
| Musical goals and pilot evidence | [Research log](RESEARCH_LOG.md), [suggest and release](RESEARCH_LOG.md#release), [guitar answer](RESEARCH_LOG.md#next), [Groove Lab](RESEARCH_LOG.md#groove-walk), [prompt timing](RESEARCH_LOG.md#prompt-span), [tempo](RESEARCH_LOG.md#tempo-walk), [detector](RESEARCH_LOG.md#follow-probe) |
| Java guide | [Guide Lab](clients/java/guide-lab/README.md), [panel](clients/java/guide-lab/src/main/java/com/mrt3/guide/GroovePanel.java), [render lanes](clients/java/guide-lab/src/main/java/com/mrt3/guide/GrooveEngine.java), [paths](clients/java/guide-lab/src/main/java/com/mrt3/guide/GroovePath.java), [tempo clock](clients/java/guide-lab/src/main/java/com/mrt3/guide/TempoClock.java) |
| Console control definitions | [MrtKnob](clients/java/mrt-core/src/main/java/com/mrt3/control/model/MrtKnob.java), [profiles and interpolation](clients/java/mrt-core/src/main/java/com/mrt3/control/model/MrtProfiles.java), [console snapshot](clients/java/mrt-core/src/main/java/com/mrt3/control/model/MrtConsoleSnapshot.java), [telemetry](clients/java/mrt-core/src/main/java/com/mrt3/control/model/MrtTelemetry.java) |
| What the console sends | [Role and knob deck](clients/java/mrt-ui/src/main/java/com/mrt3/control/ui/RoleAndKnobDeck.java), [Groove Lock and preset changes](clients/java/mrt-ui/src/main/java/com/mrt3/control/ui/MrtConsolePanel.java), [A2A bridge](clients/java/mrt-core/src/main/java/com/mrt3/control/bridge/MrtBridgeServer.java), [prompt morph](src/mrt3_goose/prompts/morph.py) |
| Seeded generation and QA | [MLX runner](src/mrt3_goose/export/mlx_bench_core.py), [guide probe](scripts/probe_jfugue.py), [guitar and bed probe](scripts/probe_bed_vs_solo.py), [following metrics](src/mrt3_goose/export/following_metrics.py), [health checks](src/mrt3_goose/export/musiccoca_gates.py) |
| Existing feature and audit work | [Timebase](src/mrt3_goose/transitions/timebase.py), [bar features](src/mrt3_goose/transitions/features.py), [transition store](src/mrt3_goose/transitions/store.py), [audio invariants](AGENTS.md) |
| Local research only | `research_notes/suggest_release.py`, `release_check.py`, `coherence_pilot.py`, `guide_lab.py`, `FollowTheBand.java` and `follow_next_bar.py`. These are ignored local prototypes. Port useful checks into tested modules before relying on them in automation |

In the sibling `practice-studio` checkout start with `docs/STUDIO_DRIVE_PLAN.md` §§4, 5 and 7, `docs/STUDIO_DRIVE_PHASE2A_1_HANDOFF.md` and whichever review supersedes it. Inspect `drive/scenarios/mixer-give-me-space-depth.json`, `drive/fixtures/mixer.separated-stems.json`, `scripts/drive-run.sh` and `scripts/verify-drive-evidence.py`. The critical Java files are `AudioProbe`, `ExecutionBudget`, `DriveEngine`, `EvidenceWriter`, `MixerDriveAdapter`, `MixEngine`, `StudioMixerTabPanel`, `GiveMeSpaceEnvelope`, `StudioGuideTapSink`, `GrooveLabTabPanel` and `PerformanceCockpitPanel`.

In the ignored upstream checkout, consult `third_party/magenta-realtime/examples/hello_a2a/HelloA2aProcessor.mm` for conditioning, input gain, live style and signature-dependent guidance. Source availability does not verify the exact installed host build. For any future model change, follow the separate upstream audit and verification gates in [AGENTS.md](AGENTS.md).
