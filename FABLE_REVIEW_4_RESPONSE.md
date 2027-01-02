# Fable Review 4 — Response: Tab B, Live Chord-Synced Scale & Fretboard Overlays

**Date:** 2026-12-30
**Reviewed code:** `practice-studio` working tree: `HEAD` `90b01f5` plus the uncommitted Tab B change set (15 modified files, 1 deleted, new `fretboard/` packages in `studio-harmonic` and `studio-app`, new `FretboardViewProfileSnapshot`).
**Answers the handoff:** `practice-studio/docs/REVIEW_HANDOFF_TAB_B_FRETBOARD.md`, checked against the spec `practice-studio/docs/PREPLAN_FRETBOARD_SCALE_OVERLAY.md`.
**Scope note:** This is a review only. Nothing was implemented, committed or edited in either repo; this file is the only thing written.

## How to read this document

Every finding carries one of three tags.

- **VERIFIED** — I read the code and cite `file:line`. "harness" means I also ran throwaway code against the existing build output; "render" means I looked at an offscreen render of the real canvas.
- **INFERRED** — reasoned from the code, not demonstrated.
- **HYPOTHESIS** — depends on runtime behaviour I could not observe. Each one comes with the cheapest check that settles it.

Path shorthand used in citations:

| Shorthand | Full path |
|---|---|
| `app/` | `/Users/farles/git/practice-studio/studio-app/src/main/java/com/studio/app/` |
| `harm/` | `/Users/farles/git/practice-studio/studio-harmonic/src/main/java/com/studio/harmonic/` |
| `events/` | `/Users/farles/git/practice-studio/studio-events/src/main/java/com/studio/events/` |
| `app-test/` | `/Users/farles/git/practice-studio/studio-app/src/test/java/com/studio/app/` |

**What was run.** Six throwaway Java harnesses in the session scratchpad, compiled against the existing `target/classes` (which are newer than every source file, so they are the reviewed code). They drive `FretboardOverlaySolver` over every chord in the 93-track library at `mrt3-goose/data/real_loops` (1,511 chord occurrences; 37 major, 48 natural-minor, 3 Dorian, 3 Mixolydian, 1 Lydian, 1 Blues track), and drive the real `FretboardScaleTabPanel` and `DynamicFretboardCanvas` offscreen. I also ran the app three times in `--fake-all --fretboard --screenshot` mode (simulators only, offscreen, no session restore, no autosave) and opened one small undecorated window for half a second to test the `View ▾` popup on a real display.

**Tests.** I did not re-run `mvn test`. The surefire reports already on disk total **108 tests, 0 failures, 0 errors** (10 + 49 + 39 + 10 across the four modules), written at 18:18, after the newest source file (18:10). That matches the handoff's claim.

---

## 1. Verdict and top findings

The structure is sound: the solver is pure Java in `studio-harmonic`, steady beats cost no solve and no repaint, the static neck cache is scale-aware, old profiles load with defaults, and nothing I found is a crash or a data-loss bug in the new code. The defects are in **what gets drawn** (theory and arrows) and in **two toolbar behaviours**. Ranked by severity × return on effort:

1. **The Hybrid Blues floor draws its added note as a normal "safe" dot even when it clashes with the current chord, and the code path that should demote it can never run.** (VERIFIED, harness + render.) In major keys the added b7 is drawn as a plain dot on 515 chords, and on 325 of those (63 %) it is a half-step above a chord tone or is the wrong third or seventh for that chord. In natural-minor keys the added natural 6 clashes on 182 of 668 (27 %). Avoid rings drawn: 0. These are plain diatonic chords (IV, V, ii, vi), not altered ones. Details and fix in Item 1.

2. **Voice-leading arrows use a different definition of "guide tone" from the dots they connect, so some point at empty frets.** (VERIFIED, harness + render.) 243 arrows in the library end on a fret with no ghost ring and no chord dot, and 502 start from a dot that is not drawn as a guide tone. All involve power, sus, 6 or add9 chords. Power-chord moves produce up to 17 arrows (`F5 → E5`), which are parallel root and fifth slides, not voice leading. Details in Item 1, "Arrows".

3. **With `Voicing` on, any note of the active voicing that is not a tone of the current chord gets no outline at all.** (VERIFIED, harness.) The outline is only drawn on cells that already have a chord role (`app/fretboard/DynamicFretboardCanvas.java:566-598`). Sus colour voicings are offered for every chord with a perfect fifth, and 1,994 of 2,312 such options contain a non-chord note, so pinning one outlines only two of its three notes on the neck (the third may still appear as a floor dot, without the outline). Fix: outline every fretted note of the voicing, whatever its role.

4. **The key override in `View ▾` cannot be set in one pass, and it preselects the wrong mode.** (VERIFIED on a real display for the popup; harness for the preselect.) Opening the Tonic dropdown closes the `View ▾` menu. The mode box preselects `Major` for Natural Minor and Blues-Rock sections, so picking a tonic first applies `<tonic> Major` to the whole neck; the mode then needs a second trip through the menu. The override is also global and persisted, and survives track changes with only a `*` to show it. Details in section 3.

5. **The `Borrowed` badge makes the fretboard jump 27 px when the tab is between 698 and 760 px wide.** (VERIFIED, harness; which window widths that corresponds to is INFERRED.) The badge appears or disappears on 28.5 % of chord changes in the library. Below 698 px the toolbar is permanently two rows, which is what you get at the default 1,400 px window with the AI Architect drawer open (render). Details in section 3.

6. **In a Blues-mode key the b3 is drawn as an "avoid" ring over the I7 chord.** (VERIFIED, harness + render.) In A Blues over `A7`, the default floor has no pentatonic dots left at all: C and D are both small avoid rings. In a Blues-Rock or Mixolydian key the Hybrid floor draws the same C as a grace diamond. Details in Item 1.

7. **On the 0–12 fret range, 30 of 120 key/box combinations light a window that is not the box, still labelled "Box N".** (VERIFIED, harness.) Wider ranges are all correct. Details in Item 1, "Boxes".

8. **Every chord change solves the overlay twice and requests two repaints, the first with lookahead wrongly on.** (VERIFIED, harness.) `onChordChanged` reuses the previous chord's last "beats until change" value (about 0). The wrong result is normally overwritten before it is painted. The existing test's step 5 is commented "resets lookahead" but does not assert it. One-line fix. Details in Item 2.

9. **Note-name labels use sharps where the chord symbol uses flats.** (VERIFIED, harness.) A `Bb` chord in C major is labelled `A#`. Details in section 3.

Lower-priority notes (floor stability numbers, a JSON schema trap, the Follow Voicing spotlight, two pre-existing Chords-tab issues that surfaced here) are in section 3.

---

## 2. Answers to the four scrutiny items

### Item 1 — Hybrid Blues semantics and Box 1..5 placement

**The b3 and b5 grace diamonds are fine.** (VERIFIED, harness.) They are always drawn as hollow diamonds and never change with the chord, which is the right reading for a blue note: bend it or pass through it. Counts: b3 ◇ shown on 587 chords in major keys (183 a half-step above a chord tone), b5 ◇ on 761 in minor keys (278). When the note is itself a chord tone (a borrowed bIII, for example) the chord layer wins and it is drawn as a chord tone. No change needed.

**The added scale note is the problem.** `solveHybridBluesFloor` (`harm/fretboard/FretboardOverlaySolver.java:537-590`) adds the key's b7 in major-family keys and the natural 6 in minor-family keys. It demotes the note to an avoid ring only when the key-aware classifier returns `AVOID_FLICK`. The classifier returns `AVOID_FLICK` only for notes inside the (patched) key scale. The added note is by definition outside the key scale, so the classifier returns `REJECT` and the demotion branch is unreachable for Ionian and Aeolian keys. The only other guard is the maj7 special case the handoff mentions.

| Key family | Chords where the added note is drawn as a plain dot | Half-step above a chord tone | Wrong third or seventh for the chord | Avoid rings drawn |
|---|---|---|---|---|
| Major (Ionian) — added b7 | 515 of 593 | 242 | 83 | 0 |
| Natural minor (Aeolian) — added natural 6 | 668 of 770 | 119 | 63 | 0 |

Mixolydian and Dorian keys behave correctly, because there the note is inside the key scale and the demotion branch can run (18 avoid rings drawn across the Mixolydian tracks; no clashes in the Dorian tracks).

Most frequent cases: `Ab` over a `G` chord in B minor (38 occurrences), `G` over `D` in A major (29), `G` over `E` in A major (27), `F#` over `Dm7` in A minor (14). In a major key the b7 only sits well on the I chord: it is a half-step above a chord tone on ii, IV and vi, and it is the minor third against the V chord's major third.

**Fix.** Classify the added note against the chord alone, the way `solveChordPentatonicFloor` already does (`:592-630`):

```java
NoteClass vsChord = HarmonicNoteClassifier.classify(pc, chord.rootSemitone(), chord.quality(), null, null);
// CHORD_TONE -> the chord layer draws it
// TENSION    -> MODAL dot (or the money diamond where it is the mode's money note)
// otherwise  -> AVOID_PASSING hollow ring
```

Keep the existing maj7 suppression unless a test shows this already covers it. Whether a clashing added note should be a hollow ring or hidden is your call; a ring matches the spec's demotion rule (PREPLAN §2.2).

**Blues keys.** (VERIFIED, harness + render.) `MusicalMode.BLUES` uses the minor-pentatonic floor, and the floor demotes any pentatonic note the key-aware classifier rejects (`:485-535`). Over a dominant I chord the b3 is rejected (it is not the chord's third and not in the Mixolydian scale the mode carries), and the 4 is a half-step above the major third. Result in A Blues over `A7`: Key Pent shows no filled floor dots, only two avoid rings (C, D); Hybrid shows C and D as avoid rings, Eb as ◇ and F# as a dot. Over `E7`: C, G and A are all avoid rings. One library track is in Blues mode (7 chords), but `Blues` is also offered as a manual override. `HarmonicNoteClassifier.classify` already has a `bluesGrace` parameter that this path does not pass. Recommendation: in Blues and Blues-Rock keys, draw the b3 as the ◇ grace diamond over major-third chords and never demote the minor-pentatonic notes to avoid rings. This is partly a teaching judgement, so it is listed under decisions.

**Money note on the tonic chord.** (VERIFIED, harness.) Ionian maj7, Mixolydian b7, Dorian 6 and Blues b7 are shown; Aeolian b6 and Phrygian b2 are omitted as PREPLAN §2.3 says. **Lydian #4 is shown**, which §2.3 says is omitted. Musically it is defensible (#4 is a tension, not an avoid note, on a major chord); either change the code or change the sentence in the spec.

**Boxes.** (VERIFIED, harness; `resolvePentatonicBox` at `:735-779`, `clampWindow` at `:781-795`.)

- *Placement.* The lowest octave that fits the visible range always wins. E minor: Box 1..5 = 0–4, 2–6, 4–8, 7–11, 9–13. A minor: 5–9, 7–11, 9–13, 0–4, 2–6. G major: 2–6, 4–8, 7–11, 9–13, 0–4. On the default 0–15 range this is what a player expects, including open-position E minor Box 1.
- *0–12 range.* When neither octave of a box fits, `clampWindow` slides the window until it fits, so the lit frets are not the box. Example: C# minor Box 2 is frets 11–15 (or −1–3); the toolbar says "Box 2 (8–12)" and three of the five lit frets are wrong. This happens for 30 of 120 tonic/box combinations on 0–12 and for none on 0–15, 0–17 or 0–22. Fix: show the clipped part of the real box (for example 11–12) or disable that box on that range; never relabel a shifted window as the box.
- *0–22 range.* Only one octave is lit; the copy at the 12th fret is dimmed (render: A minor Box 1 lights 5–9 and dims 17–21). `FocusWindow` holds a single range, so the spec's "wrapping cleanly across the octave" (PREPLAN §3.2) is not implemented. Lighting both copies when both fit is a small change (a list of ranges; the dim test becomes "inside any window").
- *Major-box numbering.* Major Box 1 is the shape with the root on the 6th string, which is the relative minor's Box 2. Many players number major boxes the same as the relative minor's instead. Both conventions exist; pick the one you think in.

**Arrows.** (VERIFIED, harness + render.) `solveVoiceLeadingNudges` (`:696-731`) decides what a guide tone is with `ActiveChord.isGuideTone`, which reads `ChordQualityKind.guideIntervals`: root and fifth for power chords, the fourth for sus4, third and sixth for 6 chords. The dots and ghost rings use `chordToneRoleFor` (`:647-668`), where a guide tone is a third or seventh. The two disagree exactly where a chord has no third or seventh.

- 1,358 of 1,511 transitions are eligible for lookahead; 518 draw at least one arrow; 4,221 arrows in total; per active lookahead the median is 0, the 90th percentile 8, the maximum 17.
- 243 arrows end on an empty fret, all with a power-chord target (`A5 → E5` 28 times, `E5 → B5` 24, `F5 → E5` 24). 502 start from a dot not drawn as a guide tone.
- For an ordinary change such as `Am7 → D7` the result reads well: eight identical one-fret arrows from the b7 to the next chord's third (render). The arrow is repeated at every place the note occurs; arrows outside a focus window are dimmed (`app/fretboard/DynamicFretboardCanvas.java:506-511`).

Fix: use `chordToneRoleFor(...) == GUIDE` for both ends, draw no arrows when the next chord has no third or seventh, and add a test that every arrow starts on a guide dot and ends on a ghost ring. Optionally limit arrows in Full focus to the octave around the active voicing.

One related timing number: the lookahead lead time is under 0.5 s on 7 % of transitions (minimum 0.23 s, median 1.09 s). Ghosts shown for a quarter of a second are closer to flicker than guidance; suppressing lookahead below about 0.5 s of lead would be consistent with the existing "next chord shorter than 1.0 s" rule.

### Item 2 — Threads and event ordering

**`fireChanged()` versus `updateActiveConveyor` / `pinOption`.** (VERIFIED by reading; no race reproduced.) `fireChanged` (`app/chords/ChordVoicingService.java:1178-1204`) does a plain `get()`, re-resolves, then `set()`. `updateActiveConveyor` uses `getAndSet` (`:522`). If the two interleaved on different threads, `fireChanged` could write back the previous chord's state. Every production caller I found is on the EDT (UI clicks, profile restore, the Chords tab's `recomputeView`; the pre-solver thread only fills the cache), so this cannot happen today, and the Chords tab's own listener re-runs `updateActiveConveyor` on the next EDT cycle anyway. Recommendation: either assert EDT in both methods or make the refresh a compare-and-set loop, so a future off-EDT caller fails loudly instead of quietly.

**`D → D/F#` in `onActiveVoicingChanged()`.** (VERIFIED by reading.) The cockpit's chord handler calls the Chords tab first, then Tab B (`app/PerformanceCockpitPanel.java:240-245`). The Chords tab updates the active voicing, which notifies Tab B while Tab B still holds the old chord. The guard compares root and quality only (`app/fretboard/FretboardScaleTabPanel.java:238-250`), so for `D → D/F#` it passes and Tab B solves once with the old chord and the new voicing; then `onChordChanged` solves again correctly. Both happen in one EDT task, so only the correct result is painted. It is a wasted solve, not a visual defect. Tightening the guard to compare the canonical identity (which includes the slash bass) removes it.

**Stale "beats until change" (finding 8).** (VERIFIED, harness.) `onChordChanged` (`:166-181`) does not reset `beatsUntilChange`, so its solve uses the old chord's final value. Harness, `Am7 → D7 → G`: straight after the `D7` chord event and before any tick, the model has lookahead on, 17 ghost cells for `G` and 8 arrows; the first tick of `D7` turns it off again. So each chord change is two solves and two repaint requests (three solves for the `D → D/F#` case above).

- In the normal path the chord event and the tick are queued back to back from the same 16 ms poll, and the repaint runs after both, so the wrong model is not painted. (INFERRED from `StudioEventBus` delivery order.)
- A chord event that is not followed immediately by a tick (a section switch or track load while playing) can paint one frame of wrong ghosts. (INFERRED.)
- Fix: in `onChordChanged`, set `beatsUntilChange` to the new chord's length in beats (or `Double.NaN`) before solving.
- `app-test/CanvasRepaintGatingTest.java:238-243` asserts only a repaint count of 2 at step 5. It should assert `!lookaheadActive()` straight after the chord event and exactly one repaint through the following tick.

**Two couplings worth knowing about.** (INFERRED.)

- Tab B's active voicing is written into the service by the Chords tab panel's `recomputeView` (`app/chords/ChordVoicingsTabPanel.java:707-724`), not by the service or the cockpit. It works because that method is not gated on visibility. If the Chords tab ever skips work while hidden (a natural optimisation, and the two tabs share a slot), Tab B's voicing outline freezes with no error. Safer: have the cockpit's chord handler call `updateActiveConveyor`, with both tabs as readers.
- Tab B keeps its own copy of the section key (`app/fretboard/FretboardScaleTabPanel.java:112`, `:158-164`) and the cockpit does not forward `HarmonicEngineChangedEvent` to it (`app/PerformanceCockpitPanel.java:285`), although PREPLAN §6.2 says to subscribe. After switching engines to one with nothing loaded, Tab B keeps the old chord and key until the next chord event.

### Item 3 — Persistence

**Fretboard edit less than 1.2 s before a profile load, with the profile's Real Loop track missing.** (VERIFIED by reading; not executed.) `flushPendingAutoSaveBeforeLoad` (`app/profile/StudioProfileManager.java:666-680`) stops the timer and saves only the outgoing track's chord pins. The fretboard edit is not written. The profile's `fretboardView` is then installed and `last-profile.json` is rewritten. Net effect: the edit is discarded and the profile wins, which is consistent with how every other setting behaves on profile load. No defect.

**One residual hazard, older than Tab B, that Tab B gives a new trigger.** (INFERRED.) When the profile's track is missing, the pins in memory are the profile's while the active scope is still the old track (the scope is only set on a successful load). The next autosave writes the in-memory pins to the old track's pin file. Any fretboard toggle now schedules that autosave (`:196-200`). Fix: when the track load fails, either restore the old track's pins in memory or blank the scope until a track loads. Test: load a profile with a missing track, toggle a fretboard setting, assert the old track's pin file is unchanged.

**`restoreLastSessionAtStartup(false)`.** (VERIFIED by reading.) The panel is constructed before the manager, the restore runs inside `sessionGate.beginRestore()`, and autosave is suppressed while restoring, so restoring `fretboardView` there does not write anything back. This matches the existing startup behaviour for the chord view.

**A schema trap for the next field you add.** (VERIFIED, harness.) A `fretboardView` object that is present but missing fields deserialises the missing booleans as `false` and `customZoneStartFret` as 0, not as the defaults (`true`, `true`, `true`, 5). Today that only happens with hand-edited JSON. It will happen for every saved profile the first time a default-on boolean is added to `FretboardViewProfileSnapshot`. Fix: boxed types in the JSON creator, null means default. Separately, `StudioProfileSnapshot` keeps an 8-argument constructor that silently defaults `fretboardView`; main code uses the 9-argument form, but this is the same pattern that caused finding 5 of review 3.

### Item 4 — Pop-out readiness

**Reparenting works as written.** (VERIFIED by reading and by offscreen paints at 1× and 2×; not tested on two real monitors.)

- `paintComponent` reads the scale from the live `Graphics2D` transform on every paint and the cache key includes it (`app/fretboard/DynamicFretboardCanvas.java:254-258`, `:306-332`). Harness: two paints at 2× build the neck once; switching to 1× builds once; back to 2× builds once.
- While the canvas is detached, `setOverlay` falls through to a `repaint()` that does nothing, and Swing paints the whole component when it is shown in the new window with the current model. If it is added to a window that is not yet visible, the `dirtyWhileHidden` path covers it (`:143-149`, `:193-196`).
- The hidden-tab skip is redundant: Swing already drops repaints for components that are not showing. It is harmless and can stay.

**What to decide before building the pop-out.**

- *What moves.* The event state and the toolbar live in `FretboardScaleTabPanel`, not in the canvas. Moving the whole panel is the simple option. Moving only the canvas leaves the toolbar in the tab.
- *Resize cost.* 60 one-pixel resizes caused 59 full rebuilds of the cached neck image (VERIFIED, harness). At a pop-out size of 1,600 × 500 at 2× that is a 12.8 MB allocation per step. Whether that disturbs the monitor audio during a live resize is a **HYPOTHESIS**; cheapest check: drag-resize the stage divider for ten seconds while a Real Loop plays and look for `Monitor bus resync` lines in the log. If any appear, paint the neck directly while resizing and rebuild the cache once the size has been stable for about 150 ms.
- *Both tabs visible at once.* With a pop-out, the Chords tab and the fretboard are on screen together for the first time, so the coupling in Item 2 (voicing pushed by the Chords tab panel) becomes load-bearing.

---

## 3. Other findings

**Key override popover (finding 4).** (`app/fretboard/FretboardScaleTabPanel.java:527-559`.)

- VERIFIED on a real display with FlatLaf Dark: after `showPopup()` on the Tonic combo, the `View ▾` menu is no longer visible and the dropdown is left open on its own. I triggered it programmatically, not with the mouse, and did not test whether a pick in the orphaned dropdown is applied (the listener suggests it is).
- VERIFIED, harness: with no override, the mode box preselects `Major` for a Natural Minor section and for a Blues-Rock section, because those display names are not in `OVERRIDE_MODES` (`Minor`, `Blues Rock`). Dorian, Mixolydian and Major preselect correctly.
- VERIFIED, harness: a stored override of `C#` / `Aeolian` is applied (pill shows `Db Natural Minor*`) but the popover shows `Auto` / `Major`. The UI itself only writes values from its own lists, so this needs a hand-edited or future API-written profile.
- The override is global, saved in profiles and `last-profile.json`, and unaffected by track changes (the manager test asserts this as intended). A forgotten override puts a wrong-key floor across the whole neck on the next track, flagged only by `*` and a teal pill.
- Fix: replace the two combo boxes with `Tonic ▸` and `Mode ▸` submenus of radio items, which behave correctly inside a popup menu; build the mode list from `MusicalMode` display names; preselect the section's real mode. Decide whether loading a different track clears the override.

**Toolbar reflow (finding 5).** (`:459-463`, `ResponsiveToolbarPanel` at `:636`.)

- VERIFIED, harness: at tab widths 698–760 px, showing the badge wraps the toolbar to two rows and the canvas moves from y = 32 to y = 59 and shrinks from 284 to 257 px tall. At 762 px and above it stays one row. At 540 and 640 px it is always two rows (51 px), contrary to the spec's "strictly one row (~30 px)".
- The chord is flagged borrowed on 254 of 1,511 occurrences (16.8 %); the badge flips on 430 of 1,511 chord changes.
- INFERRED from the split formula (`app/PerformanceCockpitPanel.java:324-335`) and two renders: the tab is about 848 px wide at a 1,400 px window without the AI drawer and about 535 px with it. The jump band therefore corresponds to a window roughly 1,160–1,260 px wide without the drawer, or roughly 1,565–1,625 px with it. A maximised window on a 14-inch MacBook Pro at default scaling (1,512 px) is outside both bands, but is two rows whenever the drawer is open.
- Fix: do not toggle visibility. Reserve the badge's slot permanently, or fold "borrowed" into the key pill (an amber marker), which also frees width.

**Floor stability, as a design number rather than a defect.** (VERIFIED, harness.) The spec calls the floor steady, and also says to demote floor notes that clash with the chord. In practice, share of chords on which at least one pentatonic floor note changes from a filled dot to a small hollow ring: Mixolydian 5 %, major 18 %, natural minor 36 %, Dorian 41 %, Lydian 67 % (9 chords), Blues 57 % (7 chords). In a minor key the floor changes shape on about a third of chords. If that reads as shimmer when you play, the alternative is to keep size and position constant and mark a clash with a subtler cue (thinner outline, lower alpha).

**Note-name spelling (finding 9).** (VERIFIED, harness; `harm/fretboard/FretboardOverlaySolver.java:870-897`. Only the Note Names label mode is affected.)

- Key C major, D major or A minor with a `Bb` chord: the root is labelled `A#`. 16 library chords have a flat-root symbol while the labels use sharps.
- Blues b5 is labelled `A#` in E Blues and `D#` in A Blues.
- With no key, the code tests whether the whole symbol contains `b`, so `F#m7b5` is spelled `C E Gb A` and `C#m7b5` becomes `Db E G B`.
- Fix: take flats or sharps from the root as written in the chord symbol (its first one or two characters), and spell b3, b5 and b7 relative to the key tonic as flats.

**Follow Voicing spotlight.** (VERIFIED, harness.) The window changes on 751 of 1,511 chord changes (50 %), by a median of 1 fret and at most 3. Keeping the current window whenever the new voicing fits inside it would remove most of that movement.

**Two older Chords-tab issues that surfaced here.** Neither is in this change set (no related lines in the diff); both affect what Tab B outlines.

- (VERIFIED, harness.) A sus2 chord gets a sus4 shape by default. `Asus2` (A B E) resolves to `x-x-x-7-5-5`, which is D–E–A; `Ebsus2` resolves to `x-6-6-3-x-x`, which is Eb–Ab–Bb. The sus colour voicings generated for any chord with a fifth (`app/chords/ChordVoicingService.java:782-799`) are also what a chord that *is* sus2 picks from. 33 library chord occurrences (`Asus2` 26, `Ebsus2` 4, `C#sus2` 2, `Fsus2` 1). `Asus4` similarly defaults to the six-string `5-7-5-7-5-5`, which is A7sus4.
- (VERIFIED, harness.) The voicing shown on the NEXT card differs from the one shown when that chord becomes NOW on 573 of 1,511 transitions (38 %), because NOW is resolved without the position anchor that NEXT uses (`app/chords/ChordVoicingService.java:544-575`). The shape you prepared from the preview is not the one displayed when the chord arrives.

---

## 4. Missing tests

1. Hybrid floor, key A major: over `D`, `E`, `Bm` and `F#m` the added `G` is not a plain dot; key A minor: over `Dm` and `F` the added `F#` is not a plain dot.
2. Arrows: every arrow starts on a cell drawn as a guide tone and ends on a ghost-ring cell; `A5 → E5` yields zero arrows.
3. Chord change: after `onChordChanged` and before any tick, `lookaheadActive()` is false; exactly one repaint through the next tick.
4. Toolbar: canvas bounds are identical with the borrowed badge on and off, for every width from 540 to 900 px.
5. Voicing outline: the number of outlined cells equals the number of fretted notes for a sus colour voicing pinned on a major chord.
6. Boxes: for 12 tonics × 5 boxes × 4 ranges, the lit window is a subset of the real box, or the box is reported as unavailable.
7. Popover: the preselected mode equals the section's mode for all eight `MusicalMode` values; a stored override round-trips into the controls.
8. Blues key: A Blues over `A7` classifies C as a grace note, not an avoid ring.
9. Spelling: `Bb` in C major is labelled `Bb`; `F#m7b5` with no key is spelled `F# A C E`.
10. JSON: a `fretboardView` object with fields missing takes the defaults for those fields.
11. Profile with a missing track, then a fretboard toggle: the previous track's pin file is unchanged.

## 5. Handoff inaccuracies

- **Base commit.** The handoff says `b17366c`; `HEAD` is `90b01f5`, two README commits later. Harmless.
- **"Zero repaints on steady beats outside lookahead transitions."** True for steady beats. It leaves out that each chord change costs two solves and two repaint requests (Item 2).
- **Single-row toolbar.** It is two rows below about 698 px of tab width, which includes the default window with the AI drawer open.
- **Box "wrapping cleanly across the octave"** (spec wording). The implementation picks one octave and slides the window when neither fits.
- **Tonic money notes.** The spec says the Lydian #4 is omitted on the tonic chord; the code shows it.
- **Test count.** 108 tests, 0 failures is accurate according to the reports on disk.

## 6. Decisions for you

1. Hybrid floor: should a clashing added note be a hollow ring (recommended, matches the spec) or hidden?
2. Blues and Blues-Rock keys: draw the b3 as a grace diamond and stop demoting minor-pentatonic notes (recommended)?
3. Major-box numbering: root-on-6th-string as Box 1 (current), or the same numbering as the relative minor?
4. Box spotlight on wide ranges: one octave (current) or both copies when both fit (recommended)?
5. Key override: clear it when a different track or arrangement loads (recommended), or keep it and make the indicator louder?
6. Floor demotion: keep the filled-dot-to-ring change per chord (current, per spec), or keep shapes constant and use a subtler clash cue?

Two one-minute manual checks that would close the gaps in this review:

- Start the app with `mvn -f /Users/farles/git/practice-studio/pom.xml -pl studio-app exec:exec -Dstudio.args="--fake-all --fretboard"`, open `View ▾` and click the Tonic box. Confirm the menu closes, and whether the pick is applied.
- In the same session, narrow the window to roughly 1,200 px and watch the fretboard's top edge when `Borrowed` appears.

These six decisions and two checks are candidates for `USER_TODO.md`; I have not edited that file.

## 7. Fix list for the implementing session

Reproduce before fixing: for VERIFIED items write the failing test first; for INFERRED items try to reproduce and report back if you cannot. Line numbers are for the working tree described at the top.

| # | What to do | Section | Test |
|---|---|---|---|
| F1 | Hybrid floor: classify the added b7 / natural 6 against the chord alone; clash becomes `AVOID_PASSING` (or hidden, per decision 1). | Item 1 | 1 |
| F2 | Arrows: one guide-tone predicate (`chordToneRoleFor == GUIDE`) for both ends; none when the next chord has no third or seventh. | Item 1 | 2 |
| F3 | Voicing outline: draw it for every fretted note of the active voicing, with an interval label when the note has no chord role. | Finding 3 | 5 |
| F4 | `onChordChanged`: reset `beatsUntilChange` before solving; tighten the `onActiveVoicingChanged` guard to the canonical identity. | Item 2 | 3 |
| F5 | Borrowed badge: stop toggling visibility; reserve the slot or fold it into the key pill. | Section 3 | 4 |
| F6 | Key override: radio submenus instead of combo boxes; mode list from `MusicalMode`; correct preselect; decision 5. | Section 3 | 7 |
| F7 | Boxes: never label a shifted window as the box; light both octave copies when both fit (decision 4). | Item 1 | 6 |
| F8 | Blues keys: pass the grace flag for the b3; no avoid rings on minor-pentatonic notes (decision 2). | Item 1 | 8 |
| F9 | Spelling: flats or sharps from the chord root as written; flat degrees spelled as flats. | Section 3 | 9 |
| F10 | `FretboardViewProfileSnapshot`: missing JSON fields take defaults. | Item 3 | 10 |
| F11 | Missing-track profile load: do not leave the profile's pins in memory under the old track's scope. | Item 3 | 11 |
| F12 | Move `updateActiveConveyor` to the cockpit's chord handler; forward `HarmonicEngineChangedEvent` to Tab B; assert EDT in `fireChanged` and `updateActiveConveyor`. | Item 2 | Existing tests |

Deferred until asked: the two older Chords-tab issues in section 3 (sus2 default shape, NEXT versus NOW voicing), lookahead suppression under 0.5 s of lead, the Follow Voicing hysteresis, and the resize-time cache change (only if the hypothesis check shows resyncs).

## What I could not verify

- **Real mouse behaviour in `View ▾`.** The popup dismissal was triggered with `showPopup()`, not a click, and I did not test a pick in the orphaned dropdown.
- **A painted wrong frame from the stale lookahead.** The wrong model exists between the chord event and the next tick (harness); that it reaches the screen on a section switch is reasoned, not observed.
- **Your actual window width**, and so whether the 27 px jump band is one you hit.
- **Two real monitors.** Scale changes were exercised offscreen at 1× and 2×, not by dragging a window between displays.
- **Garbage-collection impact of live resizing** (hypothesis in Item 4).
- **The persistence scenarios in Item 3** were traced by reading; none was executed.
- **The test suite** was not re-run by me; the totals come from the existing reports.
- **How any of this feels under the fingers.** Box conventions, the blues treatment and the floor shimmer are judgement calls that need a guitar.

Renders referred to above are temporary files in the session scratchpad and may be cleared: `/private/tmp/claude-501/s/011875471879/scratchpad/h/amajor_D_hybrid.png` (finding 1), `/private/tmp/claude-501/s/011875471879/scratchpad/h/look_max.png` (finding 2, `F5 → E5`), `/private/tmp/claude-501/s/011875471879/scratchpad/h/look_am7_d7.png` (`Am7 → D7`), `/private/tmp/claude-501/s/011875471879/scratchpad/h/blues_a7_hybrid.png` (finding 6), `/private/tmp/claude-501/s/011875471879/scratchpad/h/tab_b_drawer.png` (two-row toolbar with the drawer open).
