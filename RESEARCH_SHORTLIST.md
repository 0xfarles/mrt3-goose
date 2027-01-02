# Research Shortlist — Unbuilt Ideas Most Worth Checking Next

**Date:** 2026-12-30
**Scope:** a read of the research board and the nearest equivalents in the related repos, ranked by what is most worth doing next. This is an opinion document. Nothing was implemented, trained or run.

## Summary

In order, the ideas I would check first:

1. **Record the dry guitar takes that finish Bet 2.** It is 15 minutes of playing and it decides whether any further training is worth paying for.
2. **Control the loop-to-guitar level going into the model, then try the "Cruise Control" footswitch.** This is the biggest live lever that is currently uncontrolled.
3. **Ear-test the controls that are already built** (Auto role, lower Role strength, input gain). No code is needed.
4. **Build a zero-training style bank** from another band's live recordings. No cloud cost, and it reuses tools you already have.
5. **Run the offline experiment for per-section audio prompts** before wiring them in. The evidence so far is mixed.
6. **Chord-set aligner and compound meters**, only if you want many more tracks that have no chord scrape.

The training ideas on the board should stay on hold. The current evidence does not call for any of them, and two are effectively closed.

---

## 1. What I read

| Source | What it is |
| --- | --- |
| `mrt3-goose/RESEARCH_POSSIBILITIES.md` | The only file with that name in any repo under `/Users/farles/git`. |
| `mrt3-goose/USER_TODO.md`, `USER_DONE.md` | Which tests and side quests are still waiting on you. |
| `mrt3-goose/FABLE_REVIEW_1_RESPONSE.md`, `FABLE_REVIEW_3_RESPONSE.md` | Today's two finished reviews, where they bear on a board idea. |
| `jam-deck/TODO.md` | Jam Deck's Phase 2 roadmap. |
| `practice-studio/README.md` | Lists the planned later modules. |
| `javabot/javabot-cp/riff-seeds-concept.md` | A related concept with an MRT3 hand-off section. |
| `javabot/docs/backlog.md` | Headings only. It covers the Fractal editor tooling and is unrelated to this project. |

The third review (`FABLE_REVIEW_2_RESPONSE.md`: MRT3 control surface, glide and SLERP) finished after the ranking below was written. It does not change the order, but it sharpens item 3; see the note there.

How I checked "not built": the board's own status tags, plus searches of the code. The searches found no MIDI input code and no "cruise" control in `practice-studio`, no key-detection columns in the prompt index, no favourites in the roulette panel, and no dry guitar files under `data/`. Review 1 established that the section prompt files are not referenced by any code and that the chord-set aligner does not exist.

---

## 2. Ranked shortlist

### 1. Dry guitar takes to finish Bet 2

- **What:** eight takes of your guitar's direct signal through your live Fractal patch, 60 to 90 seconds each: two with a deliberate key change, two building from sparse to dense, four free. This is already on `USER_TODO.md`.
- **Why first:** the board says every following benchmark so far used guitar demixed from stage recordings, which carries drum bleed around 1 to 2 kHz. Your rig feeds the model a clean direct signal. Until this is run, the numbers describe a different input from the one you play.
- **What it gates:** two training ideas (input-robustness training, and reopening the guitar-only guidance bet) are explicitly conditional on this result.
- **Cheaper route:** the OBS multi-track item on `USER_TODO.md` gives an isolated guitar track from every normal session, so the takes come for free once that is switched on.
- **Reading the result:** no gap against the demixed-guitar numbers means the training branch can stay closed. A gap that appears only on the direct signal makes input-robustness training the first training idea worth paying for.

### 2. Loop-to-guitar level into the model, and Cruise Control

- **Board entry:** "Live Dual-Input Steering & Guitar-Send Cruise Control Gating", status Ready to Test. The hypothesis is guitar 6 to 9 dB over the chord bed.
- **New evidence from review 1:** at a send gain of 0 dB the loop bed alone sits at a median of -22.7 dBFS, which is the level of a normal training guitar input (Cotter median -20.7 dBFS). Bed level also varies by 9 dB across the library, so the same fader position gives a different balance on every track.
- **Why it ranks here:** this ratio decides how much you steer the band and how much the loop does, and nothing controls it today.
- **Cheapest next step:** the offline test review 1 describes. Encode a dry guitar take alone, then mixed with a bed at 0, -6, -12, -18 and -24 dB, using the frozen input encoder, and see where the coarse tokens still follow the guitar. Then add a per-track trim on the model send so every bed arrives at one reference level.
- **Cruise Control** (a footswitch that mutes only the guitar going to the model) is a Fractal output mapping and needs no code. Try it once the ratio is set.

### 3. Ear tests of controls that already exist

- **What:** Auto role and Role strength 1.0 to 1.5; input gain at -6, 0 and +6 dB; the knob profiles and Groove Lock. All are built and all are on `USER_TODO.md`.
- **Why:** these change how the band feels more than any training idea, and each takes about ten minutes. The board reports that a 6 dB change in input gain moves the model's predictions about 2.5 times as much as the whole Input strength range.
- **What the third review adds:**
  - Style, Input and Role Strength are binned inside the model (0.2, 0.1, 0.2), so small slider moves between bins do nothing.
  - Role Strength is probably inert in Auto, so comparing Role 1.0 against 1.5 there may show no difference.
  - Hello A2A starts with auto-increment on, which shifts the style every second. Confirm those knobs read 0 before judging anything by ear.
  - Its experiments E1 to E3 are the offline versions of these ear tests, with Groove Lock at 0.80 / 16 as the first alternative to try.

### 4. Zero-training style banks from another band

- **Board entry:** the second half of "Constrained Chord-Set Aligner & Artist-Specific Zero-Training Audio Prompt Banks", status Idea.
- **What:** demix a handful of classic live jams into drums, bass and keys, and index the windows into a small Prompt Roulette database. No training.
- **Why it ranks here:** it costs nothing in cloud time, reuses the demix pipeline and the roulette, and gives the existing adapters new pockets to play in.
- **Guards from review 1:** set one gain per album so the level matches the training range (about -17 dBFS), since style tokens shift with level. Take windows only from the bleed scorer's green bucket, because a band with two lead guitars is likely to leave guitar in the keys stem. Skip very quiet windows unless you want them as deliberate quiet rungs.
- **Needs:** lossless source recordings of the band you choose.

### 5. Per-section audio prompts for Real Loops

- **Board entry:** status Ready to Test. Ten prompt files exist for the five hit-list tracks; nothing reads them.
- **Evidence so far, from review 1:**
  - Sections of the same track are distinguishable at the style depth you use, so the idea is not dead on arrival.
  - Every section switch would send a new coarse style, even between sections the embedding considers nearly identical.
  - The ten prompts span 11 dB in level, and a 6 dB change alters the leading style tokens in 6 of 10.
  - One prompt (Meditation, quiet section) is an outlier on every measure.
- **Next step:** the offline experiment in review 1 (the section's own prompt, the same prompt at training level, one pooled prompt per track, and a known-good roulette prompt). A likely outcome is one prompt per track, with the ladder carrying the verse-to-chorus energy.
- **Order:** review 3 puts the wiring last in the Phase 2 sequence, after the restore and duplicate-push fixes.

### 6. Chord-set aligner and compound meters

- **Board entry:** the first half of the same Idea entry as item 4.
- **What:** build Real Loops from a recording plus a static chord chart, with no scrolling chord scrape. Today that is done by hand; five tracks so far.
- **Why it is only sixth:** its value scales with how many non-scraped tracks you want. With 93 tracks on disk and you about to spend time playing, it can wait.
- **If you do it:** review 1 contains a concrete decoder design (half-beat grid, bass-root and chroma emissions, bar position in the state, folding over repeats).
- **Compound meters:** storing 12/8 as four dotted-quarter beats would recover about 15 skipped tracks with almost no engine change. Whether the adapters play triplets convincingly is untested; review 1 gives a cheap offline test.

### 7. Key and mode detection per prompt window

- **Source:** `USER_TODO.md`, optional enhancement.
- **What:** add key and mode columns to the prompt index from the bass and keys stems.
- **Why it is lower:** the note on the item itself is right that the style prompt steers feel far more than pitch. Its real value is curation: same-key ladders, and finding real key-change passages to test following on.

---

## 3. Training ideas: hold

None of these looks worth cloud money on the current evidence.

| Idea | Board status | My read |
| --- | --- | --- |
| Input-robustness training | Idea, gated | Only if item 1 shows a gap on the direct signal. |
| Guidance distillation | Idea, gated on Bet 3 | Effectively closed. Bet 3 ended as a tie and was parked. |
| Depth-only adapter with stochastic `dad_alpha` | Idea | Needs an exception to `AGENTS.md`. The motivation (stability when free-running) is weaker now that the board reports 0 of 20 drone flags on the step-400 checkpoint. The zero-cost pre-check on the saved position-band diagnostics is the only part worth doing; those files exist locally for all three training sets. |
| Query-and-key-only depth adapter | Idea | It would leave the coarsest codec level identical to Stock. The board's own archive says 42.6 percent of the tone gain sits in the coarsest four levels, so this trades away tone for lock that the step-400 checkpoint already has. |
| Dual-band adapter (Spafford plus Cotter 2026) | Idea | About one dollar to try, but the board says it will not improve responsiveness, and switching adapters already works. A convenience, not an improvement. |
| Ground-truth demix test and keys-ducking relaxation | Idea | Worth doing before the next corpus is demixed or an old one is re-demixed, not before. Pairs with the six-file solo-keys ear check on `USER_TODO.md`. |

---

## 4. Small checks already queued

Each is minutes of work and already written down somewhere.

- **Glide stones in level order.** The board's next check for Bet 1. Review 1's finding that style tokens shift with level makes this more relevant, since a ladder whose stones are out of level order will not rise smoothly.
- **Resampler skew and guitar-in-prompt ear checks.** The code already matches training; these only confirm nothing audible is left.
- **Six-file ear check on solo keys and quiet prompts.** On `USER_TODO.md`.
- **Latency calibration in Hello A2A.** Worth doing after the monitor-bus fix from review 1, since both affect how tight the band feels against the loop.
- **Training housekeeping** (validation-loss knob settings, stale config defaults). The board lists this as required before any GPU run. I could not confirm whether it has been done.

---

## 5. Other projects

- **Jam Deck Phase 2.** The Fishman TriplePlay neck tracker is the same feature as Practice Studio's planned fretboard tab. Build it once, in Practice Studio; review 3 places it second in the Phase 2 order, after hardware control and together with the embellishment solver fix. The embedded console dock and the silent teleprompter playhead are already covered by Practice Studio. The Guitar Pro and MIDI export is independent and unrelated to the model.
- **Practice Studio's planned `studio-coach` module.** The README lists it as Phase 3 and it does not exist yet. It is the natural home for the recorded-playing review you described. The measurements it needs (timing against the beat grid, note choice against chord tones) share the TriplePlay input and the chord-first note classifier from review 3, so it follows the fretboard naturally.
- **Riff Seeds (javabot).** Partly built. Its open question, whether the model locks to sparse double-stops or needs fuller chords at first, is the same question as item 2 here and is largely answered by the chord-bed approach.

---

## 6. Suggested edits to the board

For the session that maintains `RESEARCH_POSSIBILITIES.md`. I did not edit it.

- **Guidance distillation:** move to Parked. Its gate (Bet 3 passing) closed.
- **Mid-jam prompt randomization and song-mapped pairing:** split the entry. One-tap random from the roulette is built; song-mapped pairing is not.
- **Per-section audio prompts:** add review 1's findings (level convention, no auto-push between near-identical sections, the pooled-prompt alternative).
- **Chord-set aligner:** link the decoder design in review 1.
- **Era-specific adapters:** the line says it moved to a Ready to Test entry "above", and no such entry exists.
- **Real Loops entry:** the counts are stale (7 tracks and 14 sections; now 93 and 194).
- **New entries from the reviews:** a per-track trim on the model send, a single level convention for style prompts, and compound meters stored as dotted-quarter beats.

---

## 7. What I did not verify

- The board's numbers. I took them as reported and did not re-run any benchmark.
- Whether the training housekeeping item is done.
- The third review's findings beyond three spot checks (the morph's cancel function has a single caller, the three strength knobs step at 0.01, and port 62422 is the project's own bridge).
- Whether dry guitar takes exist somewhere outside `data/`.
