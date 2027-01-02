# Handoff 3 of 3 — Practice Studio: chords, pins, restore, repaint

**For:** the implementing session. **Written:** 2026-12-30 by the review session.
**Source for every item:** `FABLE_REVIEW_3_RESPONSE.md` in the `mrt3-goose` repo root. Labels below (R5, "Q4.1", "test 9") refer to that file, which has the mechanism, pseudocode and tests. Part B also applies three items from `FABLE_REVIEW_2_RESPONSE.md`.
**Repo touched:** `/Users/farles/git/practice-studio`.
**Run order:** third of three.

- **Part A is independent.** It touches the chords code, pin scoping, the roulette panel and two canvases. It can run before, after or alongside handoffs 1 and 2.
- **Part B must wait for handoffs 1 and 2.** It uses the engine's event relay from handoff 1 and the bridge prompt epoch, `beginExternalPromptTakeover()` and the no-dispatch `GlideEngine` method from handoff 2.

## Ground rules

- Follow `AGENTS.md` in `mrt3-goose`.
- The review's line numbers are for `practice-studio` at `e6c4fd8`. Find sites by name if the code has moved.
- Reproduce before fixing. VERIFIED items: failing test first. INFERRED items: try to reproduce; if you cannot, leave the code alone and report it.
- One commit per numbered item or small group, with `mvn -q test` green first.
- No GPU and no model needed.
- Do not start anything listed under "Deferred".

## Part A — independent fixes

| # | What to do | Review ref | Test |
| --- | --- | --- | --- |
| A1 | `clearAllPins()` and `clearPerChordConfigsPreservingGlobals()` pass `cur.showEmbellishments()` instead of using the constructor that defaults it to on. | Finding 5 | Test 8 |
| A2 | Give `ChordViewProfileSnapshot` `with...` copy methods so no caller lists positional arguments. Hold the snapshot in an `AtomicReference` and mutate with `updateAndGet`. | Q1.1, R11 | Existing tests |
| A3 | Embellishment solver: classify each candidate against the chord first, then the key. Use the `classify` and `scaleFor` pseudocode in Q4.1, and its scoring changes: the star only on chord tones and tensions; the fourth over a major third becomes a low-ranked, unstarred `sus4` flick; sus shapes of a chord that has a third propose only that third; never spend both display slots on one pitch class. Put the classifier where the future fretboard can reuse it. | Finding 1, Q4.1 | Tests 9, 10, 11, using the corpus's chord-in-key pairs as the fixture |
| A4 | Options strip: freeze its contents while the pointer is inside it and pin against the frozen chord; when nobody is hovering, do not follow chords shorter than about 1.0 s; scale the nudge to `min(160 ms, 20 % of the chord)`; show a short "Pinned for X — Undo" message after a pin. | Finding 6, Q4.2 | Test 12 |
| A5 | Pin scoping. Give non-Real-Loops state its own scope key (R5, R6). Set the scope and write the per-track file only when the track load succeeded (R7). Flush a pending autosave before a profile load starts (R8). Remove or repair the dead save inside `loadProfile` (R10). | Finding 4 | Tests 5, 6, 7 |
| A6 | Restore the roulette year filter when a profile switches database: remember the wanted year and apply it when the combo is repopulated. | R9 | Test 13 |
| A7 | Repaint only when something painted has changed: a paint key for `HeroCanvas` and `ConveyorCanvas`, small dirty rectangles, cached fonts. Do not slow the 16 ms timer; it also detects chord changes and schedules ChordPulse section switches. | Finding 8, Q3.1 | Zero repaints while stopped |
| A8 | Log pin and session persistence failures at WARN and show them in the profile chip. | Section 3 | None |
| A9 | On profile load, look the track up in the list the Real Loops tab already holds instead of rescanning the library on the EDT. | Q3.2 | Existing tests |

Two things A3 leaves out on purpose:

- **Tonic money-note candidates** (flat sixth in Aeolian, sharp fourth in Lydian, flat second in Phrygian). The reviewer calls this a pedagogy judgement for the user.
- **A5's "profile wins" behaviour** stays as it is: loading a named profile still overwrites the track's own pins. Only the lost-edit window is closed.

## Part B — restore, prompt pushes and the session gate

Do these in order. Review refs are to review 3 unless marked.

1. **`StudioSessionGate`** in `studio-events`, as written in Q5, with a token type whose `close()` throws no checked exception.
2. **Wire the gate.**
   - `StudioProfileManager`: wrap `loadProfile` in the restore token, delete the `restoring` field, and change the `HarmonicEngineChangedEvent` subscription from `SYNC` to `EDT_ORDERED` (R1, R2; test 14).
   - `MrtLadderConductor`: return early from both handlers while a restore is open (Q2.2, pushes B and C).
   - `scheduleAutoSave`: skip while a restore is open (R3).
   - `RealLoopsTabPanel`: decode on the worker and install through `gate.execute(...)`. Do the same for the decode inside profile load (Q3.2).
3. **One prompt decision per restore** (Q2.2, invariant 2). At the end of `loadProfile`: if the profile has a preset or text prompt, the console restore is the only push and `GlideEngine` is told which preset is active through the no-dispatch method from handoff 2. Otherwise make one explicit `applySectionRung` call for the active section. Tests 1 and 2.
4. **One section event per restore** (Q2.2, invariant 3). Add an initial-section parameter to the track and arrangement load so the saved section is installed directly, not loaded as section 0 and then switched.
5. **Fix the misnamed test** (finding 9). `...WithoutDuplicatePromptPush...` must assert on the fake MRT API's call log and call `loadProfile` on the EDT.
6. **Random stops the other writers** (review 2, finding 4). The random action wrapper in `StudioApp` calls `mrtConsole.beginExternalPromptTakeover()` before the roulette send.
7. **Manual picks outrank automatic section pushes** (review 2, "One decision for the user"). `MrtLadderConductor` skips its jump while the bridge's `prompt_owner` is `roulette` or `console-preset` and that takeover is younger than 20 s. This is the review session's default; the user may reverse it.
8. **Sidecar shutdown** (review 2, R12 and silent failure 10). `HttpMusicCoCaSidecar` calls `cancel_morph` with mode `finish` and a 3 s bound before terminating the process, and `setIndexDbPath` no longer blocks the EDT.

## Deferred — do not start

- **Moving the ChordPulse section-switch trigger off the Swing timer.** Structural; do it before the MIDI footswitch work.
- **A headless "random from current filter" service** extracted from `PromptRoulettePanel`. Do it at the start of the footswitch work.
- **`-Xmx2g`.** Wait for the user's memory reading after twenty auditions.
- **Anchoring the Near BPM reference to native tempo in Match Prompt mode.** Only if the user finds the tempo wandering unwanted.
- **Phase 2 features.** The review's order is: hardware control, then the fretboard (which reuses A3's classifier), then AI Architect build history, then section audio prompts.

## Add to `USER_TODO.md`

- **GPU contention check** (Q3.1): log Hello A2A's per-chunk time for three minutes with the Performance tab showing, with the Prompt Roulette tab showing, and again with the Roulette tab, then compare.
- **Memory check** (Q3.2): audition twenty tracks in a row and read the Studio's memory in Activity Monitor.
- **Hidden-window timer check** (section 3): only matters in ChordPulse mode.
- **Decisions to confirm or change:** profile's saved preset wins over the section rung on restore; manual picks outrank automatic pushes for 20 s; a loaded profile overwrites the track's own pins; whether to add the tonic money-note candidates.

## Report back

Per item: what changed, which tests were added, any INFERRED item that did not reproduce, and anything in the review that turned out to be wrong.
