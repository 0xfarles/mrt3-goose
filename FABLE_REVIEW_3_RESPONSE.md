# Fable Review 3 — Response: Practice Studio v2 Architecture, Chords/Embellishment Deck, Profiles, Phase 2

**Date:** 2026-12-30
**Reviewed code:** `practice-studio` at `e6c4fd8` (working tree clean), plus `mrt3-goose/clients/java` (`mrt-core`, `mrt-ui`) at `c716086`.
**Answers the dossier:** `FABLE_REVIEW_3_PRACTICE_STUDIO_ARCHITECTURE_AND_UX.md`.
**Scope note:** This is a review only. Nothing was implemented. Races among writers inside `mrt-core`, `mrt-ui` and the Python prompt server belong to the companion review; this one covers which Practice Studio components trigger pushes and in what order.

## How to read this document

Every finding carries one of three tags.

- **VERIFIED** — I read the code and cite `file:line`. For a race, the specific thread ordering is given. Where I also ran a throwaway harness against the existing build output, I say "harness".
- **INFERRED** — reasoned from the code, not demonstrated.
- **HYPOTHESIS** — depends on hardware or runtime behaviour I could not observe. Each one comes with the cheapest measurement that settles it and which result changes the recommendation.

Path shorthand used in citations:

| Shorthand | Full path |
|---|---|
| `app/` | `/Users/farles/git/practice-studio/studio-app/src/main/java/com/studio/app/` |
| `harm/` | `/Users/farles/git/practice-studio/studio-harmonic/src/main/java/com/studio/harmonic/` |
| `events/` | `/Users/farles/git/practice-studio/studio-events/src/main/java/com/studio/events/` |
| `roulette/` | `/Users/farles/git/practice-studio/studio-roulette/src/main/java/com/studio/roulette/` |
| `mrt-ui/` | `/Users/farles/git/mrt3-goose/clients/java/mrt-ui/src/main/java/com/mrt3/control/ui/` |
| `mrt-core/` | `/Users/farles/git/mrt3-goose/clients/java/mrt-core/src/main/java/com/mrt3/control/` |

What was run: three throwaway Java harnesses and one Python script in the session scratchpad, compiled against the existing `target/` output and the jars in `~/.m2` (no `mvn` invocation, no app launch, no network, no GPU). They print what `VoicingEmbellishmentSolver` emits for the dossier's chords, time `RealLoopLibraryRepository.scanTracks()` on the 93-track library, time cold voicing solves, and count corpus chords with out-of-key chord tones. The scratchpad is temporary; the numbers below are what matters. The existing unit tests were not run.

---

## 1. Top findings, ranked by severity × return on effort

1. **The embellishment solver checks the key and never the chord, so it recommends wrong thirds and sevenths and puts the ★ on avoid notes.** (VERIFIED, harness.) Examples, all chord-in-key pairs that occur in the corpus: `A` major in E Aeolian (23 occurrences) is shown `b3 = C★` — the wrong third, starred — on 20 of 45 voicings; `E7` in B Aeolian is shown `b3 = G★` on 22 of 62; `A` in E Mixolydian (the dossier's own Meditation example) gets `4 = D★` as its top hint on 22 of 45 voicings at priority up to 161, two points below the highest score the solver produced anywhere in the run (163, the correct Dorian ★6). 249 of the corpus's 1,511 chords (16.5 %, in 63 of 93 tracks) have a root, third or seventh outside the track's key scale. Fix: classify each candidate against the chord first, then the key (rule and pseudocode in Q4.1).

2. **Loading a profile sends two or three prompt pushes, and which one wins depends on whether Hello A2A is connected.** (VERIFIED by reading; not executed against a live model.) The console restore batch, the ladder push for section 0, and a second ladder push for the saved section all fire; when connected the section rung overrides the profile's saved preset within milliseconds, and when offline or model-switching the saved preset lands later and overrides the rung. With default glide settings the second ladder push can start a 6-second stepping-stone walk. Fix: one restore token that silences `MrtLadderConductor` during restore, and one explicit winner (Q2.2).

3. **Saving a named profile while a console restore is still pending writes the old model, preset, knobs and roles into that profile.** (VERIFIED.) `MrtConsolePanel.captureSnapshot()` reads `lastConnectedState`, not the pending restore. The pending restore also never expires when Hello A2A is offline and is not cancelled by later user actions, so a stale preset can be pushed minutes later on reconnect. Fix: overlay the pending snapshot in `captureSnapshot()`, expire and cancel `pendingRestore` (Q2.1 R3, R4).

4. **Per-track pin scoping loses pins on three deterministic paths.** (VERIFIED.) Pins made in ChordPulse or Jam Deck mode, whose only copy is in `last-profile.json`, are wiped by the next Real Loops load and then overwritten in that file; switching Real Loops → ChordPulse leaves the old `realloop:` scope active so ChordPulse pin edits are saved into the Real Loops track's file; loading a profile whose track is missing still sets the scope to that track and overwrites its pin file. Fix: derive the scope from the engine that is actually active, and set it only after a successful load (Q2.1 R5–R7).

5. **`clearAllPins()` and `clearPerChordConfigsPreservingGlobals()` silently turn the H/P embellishment toggle back on.** (VERIFIED.) Both use the 8-argument `ChordViewProfileSnapshot` constructor, which defaults `showEmbellishments` to `TRUE`. The second one runs on every switch to a track with no saved pins. Fix: pass `cur.showEmbellishments()` in both places (two one-line edits) and add a test.

6. **At a chord every 0.55 s the options strip is replaced under the pointer, and a click pins the tile at that position for whichever chord is now current.** (VERIFIED by reading.) Fix: freeze the strip while the pointer is inside it and pin against the frozen chord (Q4.2).

7. **`StudioProfileManager.restoring` is a plain boolean written from three threads, and its handler runs synchronously on the audio pump thread.** (VERIFIED.) The realistic races are narrow, but the handler can do JSON file I/O on the audio thread, and one thread's `finally { restoring = false; }` can cancel another thread's restore window. Fix: change that one subscription from `SYNC` to `EDT_ORDERED` so the flag becomes EDT-confined (Q2.1 R1, R2).

8. **The 60 Hz full-canvas repaints are the hero panel and the chord conveyor, and they run even when playback is stopped; the `mrt-ui` canvases named in the dossier refresh at 10 Hz or less.** (VERIFIED.) Do not fix this by slowing the 16 ms timer: that timer is also the chord-change detector and, in ChordPulse mode, the section-switch scheduler. Fix: repaint only when a painted value changes (Q3.1).

9. **The existing test named "…WithoutDuplicatePromptPush…" cannot see MRT pushes.** (VERIFIED.) It counts only `PromptSelectedEvent` from the roulette, never `FakeMrtApi.selectPreset` calls, and it calls `loadProfile` off the EDT, a path production never uses. Fix: assert on the fake MRT API's call log (Section 3).

10. **Profile load does a full library rescan and a full synchronous audio decode on the EDT, and the JVM has no heap cap.** (VERIFIED for the code paths; heap growth is HYPOTHESIS.) Neither is urgent at 93 tracks. Fix: look up tracks from the already-scanned list, decode off the EDT, add `-Xmx2g` (Q3.2).

---

## 2. Answers by dossier question

### Q1.1 — Which large classes are real coupling risks and which are layout verbosity

**`WavSectionLooperEngine` (1,698 lines) — real risk; decomposition priority only, since its concurrency audit belongs to the companion review.** It is the only large class that publishes bus events from three different threads (the caller's thread on load and `switchSectionNow`, the `studio-wav-looper` pump at Beat-1 at `harm/realloops/WavSectionLooperEngine.java:1220-1254` with publication at `:1376`, and stretch callbacks). Because `StudioEventBus` `SYNC` subscribers run on the publisher's thread, anything subscribed `SYNC` executes on the audio pump. The first cut is not a class split; it is an event outbox: the pump appends events to a queue and one non-audio thread publishes them. After that, split along the seams already visible in the file: track decode and section state, pump and play-epoch scheduling, tempo and stretch requests. Phase 2 does not need to edit this class, so the outbox is the only part worth doing before Phase 2.

**`HarmonicBridgeService` (1,107 lines) — real risk, and missing from the dossier's list.** The ChordPulse bar-quantized section switch is decided inside `pollPlayheadTick()` (`harm/HarmonicBridgeService.java:799-821`), and the only periodic caller is the Swing render timer (`app/StudioFrame.java:111`, `new Timer(16, e -> coordinator.pollPlayheadTick())`). Musical timing in ChordPulse mode therefore depends on the EDT being free. Any EDT stall delays the switch until the stall ends. This is the structural coupling most likely to bite when a MIDI footswitch and a 60 Hz fretboard arrive.

**`MrtConsolePanel` (955 lines) — real risk in one part.** The layout and hotkey code is harmless. The risk is the remote-restore state machine living inside a Swing panel: `pendingRestore`, `advancePendingRestoreOnEdt` and `applyRestoredRemoteStateOnEdt` (`mrt-ui/MrtConsolePanel.java:322-451`). It has no expiry when offline, no cancellation on user action, and `captureSnapshot()` (`:274-313`) is unaware of it. Extract it into a headless class in `mrt-core` with an injected clock so it can be unit-tested; this is where findings 2 and 3 live.

**`ChordVoicingService` (1,069 lines) — real risk in one part.** It combines four things: the immutable view snapshot and its mutators, adapters onto two upstream solvers, caches plus the pre-solve thread, and the key context. The solver adapters are long but pure. The bug magnet is the snapshot store: every mutator is an unsynchronised read-modify-write of a `volatile` field, called from the EDT and from whichever thread publishes `HarmonicEngineChangedEvent`, and mutators rebuild the snapshot with positional constructors (which is exactly how finding 5 happened). Replace the field with an `AtomicReference` and `updateAndGet`, and give `ChordViewProfileSnapshot` `with…` copy methods so no caller lists nine positional arguments. The Phase 2 fretboard will read chord tones and key context from this class, so do this before Tab B.

**`PromptRoulettePanel` (1,256 lines) — moderate.** It mixes the table UI, filter state, the SQLite worker and three dispatch paths to the sidecar. The restore path is clean (`applyFilterState` at `roulette/PromptRoulettePanel.java:943-986` never dispatches). The reason to touch it before Phase 2 is specific: the footswitch "✦ Random" action currently means calling `sendRandomFromTableToA2a`, a panel method that reads Swing table state. Extract a headless "pick from the current filter and send" service so a MIDI thread never reaches into a `JTable`.

**`PerformanceCockpitPanel` (1,129 lines) — benign.** I read it end to end. It is transport-bar construction, about fourteen bus subscriptions, and `sync…` methods that copy event fields into controls behind a `syncingControls` guard (`app/PerformanceCockpitPanel.java:587-1115`). The guard is a single boolean but the sync methods are called sequentially, not nested, so it holds. Roughly 150 lines are repeated button-styling blocks. Leave it alone; extract the styling helper only if you are in the file anyway.

**`ChordVoicingsTabPanel` (884 lines) — benign, with one behavioural problem.** It is mostly painting. The problem is the options strip pin target (Q4.2), not the structure. When Tab B is built, lift "current chord, chosen voicing, hints, key context" into a small view-model object published once per chord change so the fretboard does not recompute it.

**Small but the actual centre of the bugs: `StudioProfileManager` (462 lines).** It is under the dossier's size threshold and is where most of the VERIFIED defects in this review sit. Size was the wrong filter.

One more positional-constructor hazard: `StudioApp.persistRealLoopsAudioSettings` rebuilds a 25-argument `StudioSettings` by position. Adjacent arguments of the same type can be swapped without a compile error. Same remedy: `with…` methods.

### Q1.2 — Is there a missing coordination abstraction in `StudioApp`

Yes, but it is much smaller than a `CommandBus` or a `PerformanceSessionState`.

**What I looked for and did not find (VERIFIED by reading every subscription of the five named classes):** an automatic circular reaction. The chains are one-directional. Section change → `MrtLadderConductor` → `GlideEngine.jumpToRung` → glide snapshot → `RealLoopsTempoConductor` energy input → loop BPM → `LoopTempoStateEvent` → roulette reference BPM → table reload. Nothing at the end of that chain feeds back to the start without a user action. `PromptRoulettePanel` only pushes on user gestures. `RealLoopsTempoConductor` never pushes prompts.

**One user-paced ratchet exists (INFERRED):** with BPM mode `Match Prompt` and `Near BPM` on, the roulette's reference BPM follows the loop's target BPM (`roulette/PromptRoulettePanel.java:557-570`), the loop's target follows the last prompt's BPM, and "✦ Random" picks within the tolerance of the reference. Each Random can therefore move the reference by up to the tolerance, and successive Randoms random-walk the loop tempo away from native until the ±15 % stretch clamp stops it. If that is unwanted, anchor the Near BPM reference to native BPM whenever the mode is `Match Prompt`, the same way the code already does for Type-II Wander.

**What is actually missing is two things:**

1. **Thread confinement of session state.** Session-level reactions currently run on whichever thread published the event: the EDT, `real-loops-io`, or the audio pump. Every cross-subsystem flag (`restoring`, `activeTrackScopeKey`, `syncingControls`, `pendingRestore`) is written as if only one thread existed.
2. **A notion of "why did this event happen".** `MrtLadderConductor` cannot tell a Beat-1 section change made by the player from the `SectionChangedEvent(-1 → 0)` that a track load or a profile restore emits, so it pushes a prompt for all of them.

Both are solved by one small class, described under Q5 as the refactor to do first (`StudioSessionGate`).

### Q2.1 — Profile restore ordering and the `restoring` flag

#### What the code does

`StudioProfileManager.loadProfile` (`app/profile/StudioProfileManager.java:241-336`) is called only from the profile dialog's Load button, so it runs on the EDT. It sets `restoring = true` (`:245`), then in order: loads the chord view; loads the Real Loops track or ChordPulse arrangement; calls `mrtConsole.restoreSnapshot`; applies roulette filters; sets the active profile and track scope; resets `restoring` in `finally` (`:334`).

`onHarmonicEngineChanged` (`:105-143`) is subscribed with `DeliveryMode.SYNC` (`:94-97`), so it runs on the publishing thread. `StudioEventBus` has four delivery modes; `EDT_ORDERED` always defers through the UI dispatcher even when published from the EDT (`events/StudioEventBus.java:106-116`).

#### Every asynchronous completion, checked against the flag

| Completion | Thread it finishes on | What it publishes or calls | Effect relative to `restoring` |
|---|---|---|---|
| Real Loops decode inside `loadProfile` | EDT — it is synchronous (`harm/realloops/WavSectionLooperEngine.java:553-560`) | Engine, tempo, monitor, arrangement, section and chord events | The `SYNC` engine event is delivered inside the window and is suppressed. Safe. |
| Stretch warm-up after `setRealLoopsTargetBpm` | `studio-loop-stretch` | Only `LoopTempoStateEvent` and `TransportStateEvent` (`:399-460`) | Never reaches `onHarmonicEngineChanged`. Safe. |
| ChordPulse `submitLoad` reply | ChordPulse driver thread | `pollPlayheadTick()` → beat and transport events (`harm/HarmonicBridgeService.java:964-974`) | No engine event. Safe. |
| Console deferred restore (model switch, up to 15 s; or indefinitely while offline) | `MrtDriver` thread, then EDT | `driver.submit(...)`; later `fireSettingsChanged` when the remote state key changes (`mrt-ui/MrtConsolePanel.java:766`) | Lands after the window. Until it lands, captures read stale remote state (R3). |
| Roulette DB reload | roulette worker, then EDT | Nothing on the bus | Safe, except the year filter (R9). |
| `EDT_ORDERED` events queued during `loadProfile` | EDT, after `loadProfile` returns | `PerformanceCockpitPanel` → `voicingService.setHarmonicKeyContext` → `fireChanged` → `scheduleAutoSave`; `MrtLadderConductor` pushes | Delivered after the flag is cleared. Causes R3's autosave and Q2.2's pushes. |

#### The dossier's two suspected races

**"`restoring` clears on the EDT before async Real Loops callbacks complete, so `onHarmonicEngineChanged` clobbers the profile's pins" — REFUTED for the dialog path (VERIFIED).** There is no async Real Loops callback that publishes `HarmonicEngineChangedEvent`. The decode is synchronous, the event is `SYNC`, and both happen inside the window. After the window, later engine events (for example Beat-1 section switches) see `nextKey.equals(prevKey)` at `:115` and return, because `loadProfile` set the scope at `:321`. The clobber does occur by two other routes, R1 and R7 below.

**"`autoSaveTimer` fires a half-restored state into `last-profile.json`" — CONFIRMED, currently benign (VERIFIED).** See R3.

#### Races and defects found

**R1 — `restoring` can be cleared by another thread in the middle of a profile load. (VERIFIED ordering; low likelihood.)**
`RealLoopsTabPanel.loadSelectedTrackIntoPerformance` runs the load on the `real-loops-io` worker (`app/RealLoopsTabPanel.java:202-224`), so its engine event and `onHarmonicEngineChanged` run on that worker.
Ordering: (1) worker reaches `:125` and sets `restoring = true` for track W; (2) EDT enters `loadProfile` and sets `restoring = true` at `:245`; (3) worker reaches `:140` and sets `restoring = false`; (4) the rest of `loadProfile` runs unprotected.
Consequence: when `loadProfile` loads the profile's track P, the engine event is no longer suppressed. The handler saves the current voicing snapshot — which is now the profile's pins — into track W's pin file (`:119-121`), then replaces the in-memory pins with track P's old per-track pins or clears them (`:127-138`). The profile's pins are lost from memory and track W's file is corrupted.
It requires a tab-initiated load to be mid-decode when Load is pressed in the profile dialog, so it is rare by hand. It becomes reachable once a footswitch can trigger loads or section changes from a MIDI thread.

**R2 — The handler can do file I/O on the audio pump thread. (VERIFIED.)**
At a Beat-1 queued switch the pump publishes `HarmonicEngineChangedEvent` (`harm/realloops/WavSectionLooperEngine.java:1220-1254`, published at `:1376`). In the normal case the handler returns at `:115` after one comparison. If the scope key does not match the loaded track — which R7 produces deterministically — the handler runs a JSON read, a temp-file write with atomic move, and `voicingService.loadSnapshot` on the audio thread.

**Fix for R1 and R2:** subscribe `onHarmonicEngineChanged` with `DeliveryMode.EDT_ORDERED` instead of `SYNC`. The handler then always runs on the EDT, `restoring` becomes EDT-confined, and no audio-thread I/O is possible. The handler stays correct when deferred because it compares against `activeTrackScopeKey`, which `loadProfile` has already set by the time the queued event is delivered. Replace the boolean with the restore token from Q5 so nesting is counted rather than overwritten.

**R3 — Captures taken while a console restore is pending contain the pre-restore remote state. (VERIFIED.)**
`MrtConsolePanel.captureSnapshot()` takes model, preset or text prompt, knobs and roles from `lastConnectedState` (`mrt-ui/MrtConsolePanel.java:274-313`). `restoreSnapshot` stores the target in `pendingRestore` (`:362`) and applies it only when Hello A2A is reachable, connected and not loading, and after any model switch (`:367-409`).
Ordering for the autosave: `loadProfile` returns → queued `ArrangementLoadedEvent`/`SectionChangedEvent` are delivered → key context changes → `scheduleAutoSave` → 1.2 s later `saveLastSessionQuietly` → `captureCurrent` (`app/profile/StudioProfileManager.java:168-218`) records the profile's chord view and harmonic state together with the old remote MRT state.
Consequence today: harmless for `last-profile.json`, because startup calls `restoreLastSessionAtStartup(false)` (`app/StudioApp.java:398`) and reads only the chord view. It becomes a real bug the day that argument is flipped to `true`.
Consequence that is harmful today: pressing ⌘S (`saveNamedProfile`, `:221-230`) during that window writes a named profile with the wrong model, preset, knobs and roles. The window is up to 15 s during a model switch and unbounded while Hello A2A is offline.
Fix: in `captureSnapshot()`, when `pendingRestore != null`, take the remote fields from `pendingRestore.snapshot` instead of `lastConnectedState`.

**R4 — `pendingRestore` never expires and is never cancelled. (VERIFIED.)**
`advancePendingRestoreOnEdt` returns early while unreachable or loading (`mrt-ui/MrtConsolePanel.java:369-375`); the 15 s limit applies only after a model switch was dispatched (`:401-406`). The only thing that clears it is another `restoreSnapshot` or a successful apply.
Ordering: load a profile with Hello A2A stopped; play for ten minutes; start Hello A2A; the next 350 ms poll applies the ten-minute-old preset, knobs and roles over whatever the model started with.
Fix: expire `pendingRestore` after a bounded offline wait (60 s is plenty) with a visible status message, and clear it on any user-initiated preset, prompt, knob or role action and on any ladder rung push.

**R5 — Pins made outside Real Loops are destroyed by the next Real Loops load. (VERIFIED.)**
Pins made in ChordPulse or Jam Deck mode, or after startup before any track is loaded, live under the empty scope `""`: their only copies are in memory and in `last-profile.json`. Startup restores the chord view with `activeTrackScopeKey` still `""` (`app/profile/StudioProfileManager.java:347-356`). On the next Real Loops load, `prevKey` is blank so the outgoing pins are not saved anywhere (`:119-121`); the incoming track's pins are loaded or everything is cleared (`:127-138`). The next voicing or console change then triggers an autosave, and `last-profile.json` is overwritten without the old pins. (Pins that were made on a Real Loops track are not lost this way, because that track's own file still holds them.)
Fix: give non-Real-Loops state its own scope key (for example `chordpulse:<arrangement title slug>` or a fixed `session` key) so there is always an outgoing scope to save.

**R6 — Switching Real Loops → ChordPulse keeps the Real Loops scope. (VERIFIED.)**
`StudioHarmonicCoordinator.activateChordPulse` publishes an engine event with `isRealLoopsActive() == false`; the handler returns at `:106` before saving outgoing pins or clearing the key. Every pin edit made afterwards in ChordPulse mode is written by autosave into the previous track's file (`:397-400`). Same fix as R5.

**R7 — A profile whose track is missing or fails to decode still claims that track's scope and overwrites its pin file. (VERIFIED.)**
`:320-322` run regardless of whether `matched` was null or `loadRealLoopTrack` threw.
Consequence: (a) the missing track's pin file is replaced with the profile's pins; (b) the scope key now names a track that is not loaded, so the next engine event from the still-loaded track sees a mismatch, saves the profile's pins under the wrong key, loads the still-loaded track's pins over the profile's pins, and — if that event is a Beat-1 switch — does it on the audio thread (R2).
Fix: set the scope and write the per-track file only inside the branch where the load succeeded.

**R8 — Loading a named profile overwrites the track's own pin file. (VERIFIED; a design decision, stated so it is deliberate.)** `:322` replaces `track-chords/<track>.chords.json` with the profile's pins, and pin edits made on the outgoing track less than 1.2 s before the load are dropped because the debounce timer has not fired. If "the profile wins" is intended, flush the pending autosave before starting a load. If it is not intended, do not write the per-track file on profile load.

**R9 — The roulette year filter is silently not restored when the profile switches database. (VERIFIED.)** `applyFilterState` calls `yearBox.setSelectedItem(state.year())` before the new database's year list has been loaded by the worker (`roulette/PromptRoulettePanel.java:943-986`), so the selection is a no-op. Fix: remember the wanted year and apply it in the callback that repopulates the combo.

**R10 — `saveLastSessionQuietly()` inside `loadProfile` is dead code. (VERIFIED.)** `:326-328` call it while `restoring` is still true, and `:394` returns on that flag. `last-profile.json` is therefore not updated at profile load, only by a later autosave or at clean shutdown (`:448`). A crash after loading a profile loses the association.

**R11 — Lost updates in `ChordVoicingService`. (INFERRED; narrow.)** A pin click on the EDT and a `loadSnapshot` on `real-loops-io` are both unsynchronised read-modify-write on the same `volatile` field. Covered by the `AtomicReference` change in Q1.1.

### Q2.2 — Which components can push a prompt, and what guarantees a single push

**Nothing guarantees a single push.** The mechanisms that exist are: `LatestOnly` coalescing inside `GlideEngine` (one request in flight, the latest waiting; `mrt-core/glide/GlideEngine.java:64,125,782`), FIFO execution on the single-thread `MrtDriver`, the `preSwellAlreadyFired` flag that stops a queue-time push from repeating at Beat-1 (`app/MrtLadderConductor.java:73-76`; this one is tested), and the roulette's `syncingFilters` guard. None of them knows that a restore is in progress.

#### Every push source

| # | Component and call | Trigger | Fires on profile restore? | Fires on plain track switch? |
|---|---|---|---|---|
| A | `MrtConsolePanel.applyRestoredRemoteStateOnEdt` — one `driver.submit` doing `selectPreset` or `prompt`, then `knobs`, then `roles` (`mrt-ui/MrtConsolePanel.java:411-451`) | `restoreSnapshot`; immediate if connected and idle, otherwise deferred | Yes | No |
| A′ | `selectModel` (`:383-397`) | `restoreSnapshot` with "Switch MRT3 model" ticked | Yes, before A | No |
| B | `MrtLadderConductor.onSectionChanged` → `applySectionRung` → `GlideEngine.jumpToRung` (`app/MrtLadderConductor.java:73-96`) | Any `SectionChangedEvent` with `preSwellAlreadyFired == false`, including the load-time `(-1 → 0)` event from both engines (`harm/realloops/WavSectionLooperEngine.java:563-647`, `harm/HarmonicBridgeService.java:436`) | Yes | Yes, exactly once |
| C | Same path as B | `switchSectionNow(savedIndex)` in `loadProfile` when the saved section index is > 0 (`app/profile/StudioProfileManager.java:276-278`, `:293-295`) | Yes, when saved index > 0 | No |
| D | `MrtLadderConductor.onSectionQueued` (`:63-71`) | Pre-swell on queue | No | No |
| E | `PromptRoulettePanel` → `HttpMusicCoCaSidecar.sendToA2a` | User gestures only: ✦ Random, the R hotkey, Send Live, Keep Preset | No (VERIFIED: `applyFilterState` never dispatches) | No |
| — | `RealLoopsTempoConductor` | — | Never pushes prompts; it only changes loop BPM | Never |

Every section in the 93-track corpus carries `recommendedRung` and `recommendedEnergy`, and `resolveRungIndex` falls back to nearest energy, so B and C resolve to a rung whenever a ladder is loaded.

#### What happens on a profile restore (VERIFIED ordering from the code)

`MrtLadderConductor` subscribes `EDT_ORDERED`, so B and C are queued during `loadProfile` and run after it returns. A is submitted inside `loadProfile` when Hello A2A is connected and idle.

- **Connected, no model switch:** A is submitted first, then B, then C. All three reach the model in that order. The final prompt is the saved section's rung. The profile's saved preset is applied and overridden within one or two requests. The saved knobs and roles survive.
- **Offline, loading, or model switch pending:** B and C go first (to the old model if connected). A is applied later, when the model is ready, and overrides the rung. `GlideEngine` is not told, so its `activePresetId` and step index now describe a preset the model is no longer playing (INFERRED consequence: the ladder highlight is wrong and the next stone walk starts from the wrong step).

So the same profile produces a different final prompt depending on connection state.

#### Unwanted SLERP stepping during restore (VERIFIED conditions; whether the ladder has stones is data-dependent)

`GlideEngine.jumpToRung` starts a stepping-stone walk when `smoothTransitions && useGlideStones && steps.size() >= 3 && !activePresetId.isBlank() && |targetStep − activeStepIndex| >= 2` (`mrt-core/glide/GlideEngine.java:386-390`). `GlideConfig.DEFAULT` has both flags true and `DEFAULT_TRANSITION_SEC = 6.0` (`mrt-core/glide/GlideConfig.java:48-60`). `restoreSnapshot` clears `activePresetId` only when the ladder id changes (`GlideEngine.java:147-161`).

- If the profile uses a different ladder, B jumps directly, then C sees a non-blank `activePresetId` and walks for 6 s whenever the saved section's rung is two or more steps from section 0's rung.
- If the profile uses the same ladder that is already active, B itself walks from the current rung to section 0's rung, and C interrupts it with a second walk.

#### Other duplicate-push gaps (VERIFIED)

- `jumpToRung` has no same-preset check; it always calls `markDispatchLocked`. Loading a track whose first section resolves to the already-active preset re-sends it. Whether a same-preset select is a no-op on the server is for the companion review.
- Queueing a section with pre-swell on, then cancelling, leaves the model on the queued section's rung; the cancel publishes `SectionQueuedEvent` with a null section and nothing reverts. Re-queueing pushes again each time.
- `switchSectionNow` on the already-active section (Shift+digit) pushes again.

#### Recommended invariants

1. **During a restore, `MrtLadderConductor` pushes nothing.** Use the restore token from Q5: `if (gate.restoring()) return;` at the top of `onSectionQueued` and `onSectionChanged`.
2. **A restore ends with exactly one prompt decision, made in one place.** At the end of `loadProfile`: if the profile has a non-blank `presetId` or `textPrompt`, the console batch A is the only push, and `GlideEngine` is told which preset is active without dispatching (a small new method that sets `activePresetId` and `activeStepIndex` under the lock). Otherwise make one explicit `applySectionRung(activeSection)` call.
3. **A restore publishes one `SectionChangedEvent`, not two.** Add an initial-section parameter to the track and arrangement load so the saved section is installed directly, rather than loading section 0 and then calling `switchSectionNow`.
4. **A deferred restore must not outlive the user's intent.** See R4.
5. **Suggest to the companion review:** skip dispatch in `jumpToRung` when the target preset equals `activePresetId` and no walk is active.

### Q3.1 — What repaints, at what rate, and whether Swing's Metal pipeline can disturb Hello A2A

#### What actually repaints (VERIFIED)

| Component | Rate | Region | Source |
|---|---|---|---|
| `HarmonicHeroPanel.HeroCanvas` | Every beat tick, about 60 Hz | Full canvas (`repaint()` with no rectangle) | `app/HarmonicHeroPanel.java:194-196` |
| `ChordVoicingsTabPanel.ConveyorCanvas` | Every beat tick, about 60 Hz | Full canvas | `app/chords/ChordVoicingsTabPanel.java:221-228` |
| `SectionStripPanel` pills | Every beat tick, only while a section is queued and playing | Pill row | `app/SectionStripPanel.java:155-204` |
| Options strip canvas | On chord change and hover only | Full canvas | `app/chords/ChordVoicingsTabPanel.java:436-437` |
| `GlideArcCanvas`, `KnobGlideArcCanvas`, `MeterStrip` (in `mrt-ui`) | 10 Hz per running glide engine, plus about 3 Hz from the 350 ms status poll | Full canvas each, through `refreshAll()` | `mrt-core/glide/GlideEngine.java:877`, `mrt-ui/MrtConsolePanel.java` `refreshAll` |

Three facts the dossier's framing misses:

- **The beat tick is published even when playback is stopped.** In Real Loops mode `pollPlayheadTick` builds a `BeatTickEvent` on every call whenever a track is loaded (`harm/realloops/WavSectionLooperEngine.java:1083-1165`); it does not check `playing`. The hero and conveyor therefore repaint at 60 Hz while nothing on screen changes.
- **The `mrt-ui` canvases are not part of the 60 Hz load.** They already run at the 10–20 Hz the dossier proposes throttling them to.
- **No component uses dirty rectangles.** Both 60 Hz canvases repaint everything, and both allocate fonts (`deriveFont`, `new Font`) and format strings in `paintComponent`.

What changes continuously inside those two canvases is small: the "NEXT x.x b" countdown text (changes every 0.1 beat, about 18 times a second at 110 BPM), a countdown bar during the final two beats, a pulse dot whose alpha follows the beat fraction, the beat lamps (once per beat), and the 160 ms nudge after a chord change.

#### Do not throttle the timer (VERIFIED)

The 16 ms Swing timer is not only a render clock. `pollPlayheadTick` is where both engines detect chord changes, and where ChordPulse decides bar-quantized section switches (`harm/HarmonicBridgeService.java:799-821`). Slowing the timer to 20 Hz would add up to 50 ms of jitter to ChordPulse section switches and to chord-change display. Throttle the repaints, not the tick.

#### Recommendation that is safe regardless of the contention question

Give each of the two canvases a "paint key" and repaint only when it changes:

```
// in ConveyorCanvas.onBeatTick (same idea for HeroCanvas)
int tenths      = (int) Math.round(beatsUntilChange * 10);
int pulseBucket = playing ? (int) (beatFraction * 8) : 0;
boolean sliding = slideStartNanos > 0;
long key = hash(playing, nowIndex, barIndex, beatInBar, tenths, pulseBucket, audiationHidden);
if (sliding) { repaint(); return; }              // 60 Hz only during the 160 ms nudge
if (key != lastPaintKey) {
    lastPaintKey = key;
    repaint(countdownRect.union(pulseDotRect).union(urgencyBarRect));   // small rectangles
}
```

Result: zero repaints while stopped, at most about 20 small-rectangle repaints a second while playing, and 60 Hz only for 160 ms after each chord change. Also cache the derived fonts in fields. This is perhaps forty lines and removes the question for the idle case entirely.

Separately, `MeterStrip`'s peak-hold decays by a fixed factor per `setTelemetry` call, so the decay speed depends on how many refresh sources are running (about 3 Hz idle, 13–23 Hz with glide engines). Make it time-based if the meters matter.

#### Metal versus MLX contention — HYPOTHESIS

I could not measure this, and I do not think the code can settle it. My expectation is that the effect on Hello A2A is small: Swing's Metal pipeline rasterises antialiased shapes on the CPU and uses the GPU for texture uploads and one window-layer present per repainted frame, which is a fraction of a millisecond of GPU work per frame against a 9.6 ms headroom per 40 ms chunk. Contention is more likely to appear as UI stutter caused by MLX than as audio resyncs caused by Swing. That is an expectation, not evidence. (That Metal is the default Java2D pipeline on macOS since JDK 19 is from memory of the JDK release notes; I did not look it up.)

**Cheapest measurement, no code change needed:** log Hello A2A's per-chunk generation time (the source of the dossier's 30.4 ms figure) on the Hello A2A side for three minutes in each of three conditions, with the same loop playing and the same model:

1. Studio running, Performance tab showing.
2. Studio running, Prompt Roulette tab selected. The hero and conveyor are then not showing, so their `repaint()` calls do nothing, while the timer, the bus and the audio pump run exactly as before.
3. Run condition 2 a second time, to learn the run-to-run spread.

Compare the 99th-percentile chunk time and the number of chunks over 40 ms. The 350 ms status poll in the Studio is too coarse for this; use Hello A2A's own log. For a system-wide GPU view alongside it, run `sudo powermetrics --samplers gpu_power -i 1000 -n 180` in a terminal during each condition.

**Which result changes the recommendation:**

- Condition 1 is within the spread of conditions 2 and 3 → the hypothesis is rejected. Do the paint-key change for hygiene and stop there.
- Condition 1 is clearly worse than 2 and 3 → painting matters. Do the paint-key change and re-measure; if still worse, move the hero and conveyor to 15 Hz.
- Conditions 2 and 3 are themselves worse than Hello A2A running with the Studio quit → it is not painting. Look at stretch renders on `studio-loop-stretch` and JVM memory pressure coinciding with the overruns.

### Q3.2 — Library scale from 93 to 1,000+ tracks

#### Startup scan

`RealLoopLibraryRepository.scanTracks()` walks the root to depth 6, parses every `track.json`, dedupes and sorts, with no cache, under a `synchronized` lock (VERIFIED).

Measured on the existing library (93 manifests, 491 files, harness, warm file cache): 44 ms for the first call in a fresh JVM, 7–12 ms for later calls. Linear extrapolation (INFERRED): about 0.1 s warm and about 0.5 s for a first call at 1,000 tracks; about 0.15 s and 0.7 s at 1,500. A cold file cache after reboot will add something I did not measure; on this class of SSD I would expect a few hundred milliseconds at most.

At startup the scan runs on a worker (`RealLoopsTabPanel.rescanAsync`), so the window is not delayed. **Startup latency is not a problem at 1,500 tracks.**

The scan does run on the EDT in one place: `StudioProfileManager.findRealLoopTrack` rescans the whole library on every profile load (`app/profile/StudioProfileManager.java:422-432`), and blocks on the `synchronized` lock if a background rescan is running. It is followed by a synchronous decode of the whole track on the EDT. At 1,000 tracks that is roughly 0.1 s of scan plus the decode time (not measured; an average track is 28 MB of WAV). Fix: look the id up in the list the tab already holds, or cache the last scan in the repository; decode on the worker and install on the EDT (`loadPreDecodedTrack` at `harm/realloops/WavSectionLooperEngine.java:563-647` already exists for this).

#### Memory

Buffers are interleaved stereo `float[]` per stem per section (`RealLoopAudioDecoder.LoadedSectionAudio`), 4 bytes per sample against 2 in the 16-bit source, so the heap cost is twice the WAV size, plus a transient `byte[]` the size of one file during `readAllBytes` (VERIFIED from the decoder).

Measured corpus: WAV bytes per track average 28.3 MB, 90th percentile 40.7 MB, maximum 63.2 MB. So decoded: about 57 MB average, 81 MB at the 90th percentile, 126 MB maximum.

**Library size does not affect heap.** Only two tracks are ever resident: the performance track and one preview track. Manifests are small.

**Twenty auditions in a row (INFERRED from the code):** `toggleAudition` decodes the entire track to audition any part of it (`app/RealLoopsTabPanel.java:610-650`) and keeps it until the next audition replaces it; stopping does not release it. Peak live heap is the performance track, the old preview and the new preview together: about 170 MB typical, about 380 MB if all three are worst-case tracks. Nothing accumulates. Allocation churn is about 57 MB of `float[]` plus 28 MB of transient bytes per audition, so about 1.7 GB of short-lived garbage over twenty auditions.

**Stretch cache:** `LoopStretchManager.MAX_CACHE_ENTRIES = 12` section entries, each two stems of about 13 MB, so about 320 MB typical and up to about 800 MB with the largest sections; cleared on track change.

**Resident memory — HYPOTHESIS.** The launch path sets no `-Xmx` (`scripts/run-studio.sh`, pom exec args), so the default maximum heap is a quarter of RAM, about 6 GB on the 24 GB machine. The collector is free to let the heap grow toward that under 1.7 GB of churn, and by default the JVM does not hand committed heap back promptly. On a machine shared with the MLX model that is memory the model may want. Measurement: audition twenty tracks, then read the Studio's memory in Activity Monitor. If it sits above about 1.5 GB, add `-Xmx2g` to the exec arguments (2 GB covers the worst case above: 0.8 GB cache plus three worst-case tracks). If it stays under 1 GB, leave it. Either way, releasing the preview buffers on stop and decoding only the auditioned section are cheap improvements.

#### Per-track pin storage

`StudioProfileStore` loads `track-chords/<slug>.chords.json` by direct path, never by listing the directory (VERIFIED), so cost per track switch is constant at any library size. A file is created for every track ever loaded, including tracks with no pins; 1,500 small files is fine. `slugify` lowercases and collapses punctuation, so two ids differing only in case or in `-` versus `_` would share a file; with YouTube-style ids that is possible in principle and negligible in practice. Disk is the real scaling cost: the library is 2.5 GB at 93 tracks, so about 27 GB at 1,000.

### Q4.1 — Music-theory audit of `VoicingEmbellishmentSolver` and `HarmonicKeyContext`

#### How the filter works (VERIFIED)

For each sounding string the solver looks at the note's interval from the chord root and proposes fixed moves (`app/chords/VoicingEmbellishmentSolver.java:93-173`). Each proposal passes through `tryOffer`, whose only harmonic test is `ctx.mode().containsPitch(ctx.tonic(), candidate)` (`:263-267`): is the candidate in the key's scale. The chord's own third and seventh are never consulted. Priority is the move's base score, plus 45 if the candidate is the key's money note, plus `(6 − string) × 4`, plus 6 for a hammer-on (`:270-274`). `HarmonicKeyContext` holds one tonic and mode for the whole section.

Hint notation below: `H[e 4→5 4=A p=116]` means a hammer-on on the high-e string from fret 4 to fret 5, landing on the chord's 4th (the note A), priority 116. `P` is a pull-off. `★` marks the money-note flag. "Shown" means the hint is in the top two that the conveyor displays; "best-per-string" means it won its string but may have been cut by the two-hint cap.

#### The dossier's three songs (harness, VERIFIED)

**E Mixolydian — `E | Dsus2 | A | E | G | Bm | E` (Meditation).**
Only `G` is borrowed. `Bm` is the diatonic v chord of E Mixolydian.

| Chord | What is shown | Verdict |
|---|---|---|
| `E` (tonic) | `6=C#` on 34 of 44 voicings, `b7=D★` on 26, `9=F#` on 14, `4=A` on 8 (priority 104–116; best-per-string on 19) | The avoid note gets through. It is kept out of the top two mostly because the ★ b7 and the 6 outrank it, not because anything recognises it. |
| `G` (borrowed bIII) | `6=E` on 40 of 45, `9=A` on 31, `7=F#` pull-off on 5. Rejected: `4=C`, `b7=F` | Nothing valid is suppressed. Both rejections are right for a bIII in this context (G Lydian colour). This is luck: the key scale happens to agree. |
| `Bm` (v) | `6=G#` on 31 of 39, `4=E` on 13, `b3=D★` on 16 | Fine. |
| `Dsus2` (bVII) | `6=B` on 28 of 30, `9=E` on 18, `3=F#` on 13 | Fine. |
| `A` (IV) | **`4=D★` on 22 of 45, priority up to 161**, e.g. `H[e 9→10 4=D★ p=161]` on `x-x-x-9-10-9` | **Wrong.** D is a half step above A's third. It is the top hint because D is the key's money note. Only the correct Dorian ★6 scored higher anywhere in the run (163). |

**C# Aeolian — `C#m7 | Aadd9 | E`, chorus `Badd11 | C#m7 | Aadd9 | Badd11 | C#m7 | F#m11` (Slow Dancing).**
`Badd11` is not a secondary dominant; B–D#–F# plus E is the diatonic bVII with every tone in the key. `F#m11` is the diatonic iv.

| Chord | What is shown | Verdict |
|---|---|---|
| `C#m7` (tonic) | `4=F#`, `9=D#`, `R`, `b3`, `b7`. No ★ on any of 60 voicings | Nothing wrong is shown, but the mode's money note (b6 = A) is unreachable: no rule proposes b6 from the 5th. |
| `Aadd9` (bVI) | `6=F#` on 42 of 45, `9=B` on 32 | Fine. |
| `E` (bIII) | **`4=A★` on 22 of 44, priority up to 161** | **Wrong**, same pattern as `A` above. |
| `Badd11` | `b7=A★` on 24 of 39, `6=G#` on 27, `4=E` on 8 (E is the chord's own 11th) | Acceptable. Nothing valid suppressed. |
| `F#m11` | `6=D#` on 42 of 58, `b3=A★` on 29, `4=B` on 23 (the chord's own 11th) | Correct. C# Aeolian is F# Dorian, so the natural 6 is right. |

**A Dorian — `Am9 | Bm7 | Am7 | Am9 | D6` (Elizabeth Reed).**

| Chord | What is shown | Verdict |
|---|---|---|
| `Am9`, `Am7` | `6=F#★` on 49 of 64 and 52 of 64 | Exactly the pedagogical target. Three `Am9` voicings spend both slots on F# (a hammer and a pull-off to the same pitch class). |
| `Bm7` | `4=E` on 30 of 56, `R`, `b7=A`. Rejected: `6=G#`, `9=C#`. 5 voicings show nothing | Correct. B Phrygian inside A Dorian has neither. |
| `D6` | `6=B` on 35 of 46, `3=F#★` on 20, `4=G` on 18 (priority about 100–116), `b7=C` pull-off on 3 | The 4th over D's major third gets through unstarred. |

#### Where the filter lets a wrong note through

**W1 — The major 7th is offered against a chord that has a b7, and the reverse. (VERIFIED, harness.)** With a key known, the root rule proposes both the `b7` and the `7` pull-off whatever the chord's own seventh is (`:122-141`). `Em7` in E Ionian: `P[B 5→4 7=D#★ p=133]` shown on 30 of 63 voicings, starred. `A7` in E Blues: `7=G#` is best-per-string on 12 of 62 voicings and shown on 2. `Em7` in E Ionian is a constructed probe to show the mechanism; the corpus has 10 dominant-family chords whose major 7th is in the key, so this one is rarer in practice than W2 and W4.

**W2 — Sus shapes resolve to whichever third the key contains, not the chord's third. (VERIFIED, harness.)** `:158-169` propose both `3` and `b3` and let the key filter choose. `E7` in A Aeolian (V7 in a minor key): the chord's own G# is rejected because A Aeolian has G natural, and `b3=G` is shown on 22 of 62 voicings. `Em` in E Mixolydian: `3=G#` is shown. Chord-in-key pairs taken from the corpus behave the same way: `A` major in E Aeolian (23 occurrences) shows `b3=C★` on 20 of 45 voicings, starred because C is the key's money note; `E7` in B Aeolian shows `b3=G★` on 22 of 62; `E9` in A Aeolian shows `b3=G` on 27 of 62. In the corpus, 148 chords have a third outside the key scale, and every one of them is exposed to this whenever a sus voicing is displayed, which is the default. Chords where only the root is outside the key (`C` in D Ionian, `G` in A Ionian) came out clean.

**W3 — With no key at all, minor chords are told to resolve to the major third. (VERIFIED, harness.)** `Am` with no key context: a move to `C#` is shown on 21 of 46 voicings (11 hammer-ons such as `H[B 0→2 3=C# p=107]` and 10 pull-offs from sus4 shapes), because base 85 for `3` beats base 82 for `b3` and nothing checks chord quality. This affects any section whose key or mode label is missing or unrecognised; `HarmonicKeyContext.parse` returns no mode for anything outside its alias list (harmonic minor and Locrian, for example).

**W4 — The 4th over a major third is treated as an ordinary diatonic tone, and it earns the ★ when it happens to be the key's money note. (VERIFIED, harness.)** Base score 90 (`:95-96`); only the 5→6 hammer (92) and the pure-blues grace (94) have a higher base. 609 of the corpus's 930 major-third chords have a diatonic 4th; for 98 of them that 4th is the key's money note and takes the top slot at priority up to 161. On `E7` in A Aeolian, 57 of 62 voicings show the avoid 4th or the wrong third (W2) among their two displayed hints.

#### Where the filter wrongly suppresses

**S1 — A chord's own tones are rejected when the chord is not diatonic (the mirror of W2).** `G#` on `E7` in A minor; `C#` on `A` major in E minor.

**S2 — The money note is unreachable on the tonic chord in three modes. (VERIFIED.)** No rule produces b6 (Aeolian), #4 (Lydian) or b2 (Phrygian). Aeolian is the most common mode in the corpus: 48 of 93 tracks, 189 minor tonic chords, none of which can ever show a ★. In those tracks the ★ appears only on other chords, and there it is often the avoid 4th (W4). In the most common mode the star is wrong more often than it is right.

**S3 — Blues is filtered as Mixolydian.** `MusicalMode.BLUES` and `BLUES_ROCK` use the Mixolydian pitch set, so the blue third and flat fifth exist only through the single `b3→3` grace rule, which the pull-off anchor guard rejects on almost every voicing (shown on 1 or 2 of 62 for `E7` and `A7` in E Blues). One Blues track in the corpus; low priority.

#### Is the 4th over a major third actually wrong?

Held, yes. As a quick hammer that returns to the third it is one of the most idiomatic rhythm-guitar moves there is (the sus4 flick). So the right treatment is not to delete it but to stop presenting it as a destination: no ★, lower rank, and a label that says what it is.

#### Proposed rule change: classify against the chord first, then the key

Replace the single key test in `tryOffer` with a classification. `rel` is the candidate's interval above the chord root, 0–11.

```
enum NoteClass { CHORD_TONE, TENSION, AVOID_FLICK, REJECT }

NoteClass classify(int rel, int candPc, ChordIdentity chord, HarmonicKeyContext ctx, Kind kind):
    third   = chord has major 3rd ? 4 : chord has minor 3rd ? 3 : NONE      // from ChordQualityKind
    seventh = chord has b7 ? 10 : chord has maj7 ? 11 : NONE
    fifth   = diminished ? 6 : augmented ? 8 : 7
    tones   = {0, third, fifth, seventh} + the chord's stated extensions (9, 11, 6 ...)

    // 1. A chord's own tone is always allowed, whatever the key says.          (fixes S1, W2)
    if rel in tones: return CHORD_TONE

    // 2. Never contradict a tone the chord defines.                             (fixes W1, W2, W3)
    if third == 4   and rel == 3 and kind != BLUES_GRACE: return REJECT
    if third == 3   and rel == 4:  return REJECT
    if seventh == 10 and rel == 11: return REJECT
    if seventh == 11 and rel == 10: return REJECT

    // 3. A half step above the chord's third, fifth or root is an avoid note.   (fixes W4)
    if (rel - 1) mod 12 in {third, fifth, 0}: 
        return ctx.hasKeyAndMode() && !scaleFor(chord, ctx).contains(candPc) ? REJECT : AVOID_FLICK

    // 4. Otherwise it must be in the scale that fits this chord in this key.
    if !ctx.hasKeyAndMode(): return TENSION          // existing chord-intrinsic fallbacks still apply
    return scaleFor(chord, ctx).contains(candPc) ? TENSION : REJECT

// The key scale, patched so it agrees with the chord when the chord is borrowed.
Set<Integer> scaleFor(chord, ctx):
    scale = key scale pitch classes
    if chord third not in scale:   remove the other third   (root+3 <-> root+4), add the chord's third
    if chord seventh not in scale: remove the other seventh (root+10 <-> root+11), add the chord's seventh
    if chord root not in scale:    remove root+1 if present, else root-1; add the root
    if chord fifth not in scale:   remove fifth+1 if present, else fifth-1; add the fifth
    return scale
```

Worked checks of `scaleFor`: `G` in E Mixolydian replaces G# with G (G Lydian; `4=C` and `b7=F` stay rejected, as now). `E7` in A Aeolian replaces G with G# (A harmonic minor; `9=F#` and `6=C#` stay rejected, the third becomes G#). `A` major in E Aeolian replaces C with C# (E Dorian). `C` in D Ionian replaces C# with C (C Lydian).

Scoring changes:

- **★ only on `CHORD_TONE` or `TENSION`.** The money bonus never applies to `AVOID_FLICK`.
- **`AVOID_FLICK` gets base 60, is never starred, and is cut before any non-avoid hint when the two-hint cap applies.** Label it `sus4` rather than `4` so the diagram says what the move is.
- **For sus voicings of a chord that has a third, propose only that chord's third.** Keep the both-thirds-then-filter behaviour only for genuinely sus chords, where the key decides.
- **Do not spend both display slots on the same pitch class** (the `Am9` case).

To make the money note reachable on the tonic (S2), add three candidates, each subject to the key filter and offered only when the chord root is the key tonic: 5th → b6 at +1 fret (Aeolian, Phrygian), major 3rd → #4 at +2 frets (Lydian), root → b2 at +1 fret (Phrygian). By rule 3 these are half-step-above tones, so they are the one case where an avoid-class note should keep its ★: mark them as the mode's characteristic neighbour tone. This last point is a pedagogy judgement call for the user, not a correctness fix.

Expected effect on the examples above: `A` in E Mixolydian leads with `6=F#` and `9=B`; `Em7` in E Ionian loses the `D#`; `E7` in A minor resolves to `G#`; `Am` with no key resolves to `C`.

### Q4.2 — Conveyor and options strip at a chord every 0.55 s

#### What the code does (VERIFIED)

- `SLIDE_ANIM_NANOS` is 160 ms. The animation is a 32-pixel ease-out offset of the whole row, not a slot-to-slot glide, and runs only when the chord index advanced while playing.
- Every chord change runs `recomputeView()` (`app/chords/ChordVoicingsTabPanel.java:407-438`): it rebuilds the conveyor sequence and the options list, changes the options canvas's preferred size (a revalidate) and repaints both canvases.
- The strip's click handler is `mousePressed` → `service.pinOption(currentNowIdentity, currentOptions.get(idx))` (`:762-774`). `currentNowIdentity` and `currentOptions` are replaced together, so a click can never pair one chord's identity with another chord's shape. There is no freeze, no hover hold and no undo. The scroll position is kept across chord changes.

#### Behaviour on the Elizabeth Reed vamp at 110 BPM

`Am9` 1.09 s, `Bm7` 0.55 s, `Am7` 0.55 s, `Am9` 1.09 s, `D6` 1.09 s. The strip's contents are replaced five times in 4.4 s, each time with a different list of 38 to 56 tiles (harness count), so the tile under a stationary pointer changes shape and often category. The nudge occupies 29 % of each one-beat chord. Cost is not the issue: a cold voicing solve measured 0.4–5 ms per chord and a cached lookup is microseconds (harness).

**The mis-pin is real.** Aiming at a tile and pressing takes roughly half a second, about the length of a one-beat chord, so a press aimed during `Am9` frequently lands during `Bm7`. The result is a valid but unintended pin: the tile at that screen position for the chord that just became current. It then forces that grip into conveyor slot 1 on every pass of the vamp, and the user has to catch the same 0.55 s chord again to undo it.

#### Recommendation

1. **Freeze on hover (the fix that matters).** When the pointer enters the options canvas, capture the current identity and options list as "held". While held, chord changes update the conveyor but not the strip, and the header reads, for example, "Options for Am9 — held while pointer is here". A press pins against the held identity. Release 300–400 ms after the pointer leaves, or on Escape.

   ```
   mouseEntered:  held = new Held(currentNowIdentity, currentOptions)
   recomputeView: if (held == null) { replace strip contents } else { update conveyor only }
   mousePressed:  target = (held != null) ? held : current;  service.pinOption(target.identity, target.options.get(idx))
   mouseExited:   start 350 ms timer -> held = null; recomputeView()
   ```

2. **Do not let the strip follow very short chords when nobody is hovering.** Use seconds, not beats: skip chords shorter than about 1.0 s (`ActiveChord.durationBeats() × 60 / bpm`). Two beats at 180 BPM is as unusable as one beat at 110, and one beat at 50 BPM is fine. At 110 BPM this follows `Am9` and `D6` and skips `Bm7` and `Am7`; at 68 BPM it skips the 0.88 s `Aadd9`. A passing chord stays reachable by clicking its conveyor card, which already opens the popup that locks to one chord.

3. **Scale the nudge.** Use `min(160 ms, 20 % of the incoming chord's duration)`.

4. **Make a wrong pin cheap to undo.** After a pin, show "Pinned ★ for Bm7 — Undo" for a few seconds.

5. **Optional:** hide H/P diamonds on chords shorter than about 1 s. Nobody can execute a hammer-on hint on a 0.55 s chord, and it reduces flicker.

### Q5 — Phase 2 ordering and the one refactor to do first

#### The refactor to do first: `StudioSessionGate`

A class of roughly 80 lines in `studio-events` (no Swing), constructed with the same UI dispatcher the bus already receives.

```
public final class StudioSessionGate {
    private final Consumer<Runnable> ui;       // SwingUtilities::invokeLater in production
    private final BooleanSupplier onUi;        // SwingUtilities::isEventDispatchThread
    private int restoreDepth;                  // touched on the UI thread only

    /** Run a state-changing command on the UI thread, from any thread (hotkey, MIDI, worker). */
    public void execute(Runnable command) { if (onUi.getAsBoolean()) command.run(); else ui.accept(command); }

    /** Open a restore window. Must be called on the UI thread. */
    public AutoCloseable beginRestore() {
        restoreDepth++;
        return () -> ui.accept(() -> restoreDepth--);     // deferred on purpose
    }
    public boolean restoring() { return restoreDepth > 0; }
}
```

(In real code return a small token interface whose `close()` declares no checked exception, so `try (var t = gate.beginRestore())` needs no `catch`.)

The deferred decrement is the point of the design. `EDT_ORDERED` events published during the restore are already in the UI queue ahead of the decrement, so they are delivered while `restoring()` is still true. That closes the gap that today lets load-time section events reach `MrtLadderConductor` and the autosave after `loadProfile` has cleared its flag.

Wiring, all small:

- `StudioProfileManager`: wrap `loadProfile` in `try (var t = gate.beginRestore())`; delete the `restoring` field; change the `HarmonicEngineChangedEvent` subscription to `EDT_ORDERED` (fixes R1, R2).
- `MrtLadderConductor`: return early from both handlers when `gate.restoring()` (fixes Q2.2 pushes B and C).
- `scheduleAutoSave`: skip while `gate.restoring()` (fixes R3's autosave).
- `RealLoopsTabPanel` track loads: decode on the worker, install through `gate.execute(...)`.

Why this one: each of the four roadmap items adds a new entry point that changes session state from somewhere other than a button on the EDT — a MIDI receiver thread, a history "Load" that is a restore in everything but name, a new prompt writer. With the gate in place each of them is one call. Without it each of them re-creates the races in Q2.

#### Order

1. **Hardware live control (footswitch, then expression pedal).** First because it is the smallest item, its seams already exist (`ConductorTriggerTarget` in `harm/ConductorTriggerTarget.java`, `TriggerTarget.onTrigger` and `TriggerEvent.energy` in `mrt-core/spi/`), and it is the first feature whose input arrives on a non-EDT thread, so it proves the gate on a simple case. It also builds the MIDI device layer (open, hot-plug, reconnect) that the TriplePlay input needs later. Two prerequisites: extract the headless "random from current filter" action from `PromptRoulettePanel` (Q1.1), and coalesce expression-pedal controller messages to the engines' existing 10 Hz tick rather than forwarding each one.

2. **Solver rule change from Q4.1, then Tab B (fretboard and TriplePlay viewport).** The fretboard is the largest piece of UI work and it needs exactly the note classification that Q4.1 introduces — chord tone, tension, avoid, money note — to colour the neck. Build the classifier once and let both the chord boxes and the fretboard use it; building the fretboard on today's key-only filter would paint the same wrong notes across the whole neck. It reuses the MIDI layer from step 1. Build its canvas with the paint-key pattern from Q3.1 from the start, and do the `ChordVoicingService` snapshot-store change (Q1.1) first.

3. **AI Architect per-chat build history and song-mapped ChordPulse.** Third because it is independent of MIDI and of Real Loops, touches only `AiProgressionDrawer`, `JamArchitectSession` and the ChordPulse load path, and unblocks nothing else. Its "Load" must go through `gate.beginRestore()` so that loading a past build does not fire a ladder push for its first section. It can be pulled earlier without harm if the user wants it sooner; it should not be interleaved with step 2.

4. **Real Loops section audio prompts.** Last for three reasons. It is gated on an ear test that has not passed. It adds another writer to the prompt path, which is the area the companion review is auditing for concurrency; it should land after those fixes. And it is the feature most damaged by today's duplicate pushes: every restore would send the audio prompt two or three times. It needs the restore gate, the single-winner rule from Q2.2 and a same-prompt dedupe in place first.

---

## 3. Silent failure modes and missing tests the dossier did not ask about

### Silent failures

- **A failed preset restore is reported as success. (VERIFIED.)** In `applyRestoredRemoteStateOnEdt` the reply from `selectPreset` is overwritten by the replies from `knobs` and `roles` (`mrt-ui/MrtConsolePanel.java:426-446`). If the preset no longer exists but the knob call succeeds, no message is shown. Keep the first failing reply.
- **Pin and session persistence errors are logged at DEBUG. (VERIFIED.)** `app/profile/StudioProfileManager.java:407` and `:418`. A full disk or a permissions problem loses pins with nothing visible. Log at WARN and surface it in the profile chip.
- **A profile with a missing track reports "not found" and then damages pin state anyway** (R7).
- **The H/P toggle switches itself back on** (finding 5). `app/chords/ChordVoicingService.java:283-313`.
- **The roulette year filter is dropped on a database switch** (R9).
- **A stale restore fires on reconnect** (R4).
- **In ChordPulse mode, anything that blocks the EDT delays a queued section switch. (VERIFIED mechanism.)** The profile load's synchronous decode, the profile dialog's `listProfiles()` parse and any future long handler all qualify. The longer-term fix is to move the ChordPulse trigger check to a small scheduler thread inside `studio-harmonic`.
- **HYPOTHESIS: when the Studio window is fully hidden, macOS may throttle the 16 ms Swing timer**, which in ChordPulse mode (where the Studio process itself makes no sound) would also delay section switches. Measurement: log the interval between `renderClock` ticks with the window hidden for a minute. If intervals stay near 16 ms, ignore this. If they stretch to hundreds of milliseconds, the trigger must leave the Swing timer.
- **`RealLoopsTempoConductor.onEngineChanged` issues a stretch request during profile load before the saved BPM mode and target are applied** (when the outgoing mode was `Match Prompt`). It is superseded a few lines later, so the effect is one wasted render. (VERIFIED by reading; low impact.)
- **The restore batch sends roles twice** — once inside `selectPreset(preset, roles)` and again through `roles(...)` (`mrt-ui/MrtConsolePanel.java:428-441`). Harmless unless the companion review finds role writes are not idempotent.

### Missing tests

Existing coverage in `studio-app/src/test`: one profile test, four solver tests, and tests for the ladder conductor, tempo conductor, voicing service, tab panel and app smoke. The profile test (`StudioProfileManagerTest.profileSavesAndRestoresPinnedChordsWithoutDuplicatePromptPushAndScopesPinsPerTrack`) counts only roulette `PromptSelectedEvent`s and calls `loadProfile` from the test thread.

Tests worth adding, each tied to a finding above:

1. **Restore sends one prompt.** After `loadProfile` on the EDT with a connected `FakeMrtApi`, assert exactly one `selectPreset` or `prompt` call and assert which preset is final. Repeat with the fake offline during the load and connected afterwards. (Q2.2)
2. **Saved section index > 0 does not start a stone walk on restore.** Assert `GlideEngine`'s snapshot shows no active rung walk after the load. (Q2.2)
3. **`saveNamedProfile` during a pending restore round-trips the profile's preset, knobs and roles.** (R3)
4. **A pending restore expires and is cancelled by a user preset change.** Needs the injected clock from the extraction in Q1.1. (R4)
5. **Pins made before any Real Loops load survive loading a Real Loops track and come back.** (R5)
6. **Real Loops → ChordPulse: a pin made in ChordPulse mode does not appear in the Real Loops track's file.** (R6)
7. **Profile with a missing track: scope unchanged, that track's pin file untouched.** (R7)
8. **`clearAllPins()` and `clearPerChordConfigsPreservingGlobals()` preserve `showEmbellishments == false`.** (Finding 5)
9. **Solver property test over a chord and key table** (the corpus's distinct chord-in-key pairs make a ready fixture): no hint is a minor third on a major-third chord or the reverse outside the blues grace; no hint is a major 7th on a b7 chord or the reverse; no starred hint is a half step above the chord's third. (Q4.1 W1, W2, W4)
10. **`Am` with no key context resolves sus2 to C, not C#.** (W3)
11. **`E7` in A Aeolian resolves sus shapes to G#.** (W2, S1)
12. **Options strip: after a chord change while the pointer is inside the strip, a press pins the held chord.** (Q4.2)
13. **Roulette: year filter is restored when the profile's database differs from the current one.** (R9)
14. **`onHarmonicEngineChanged` runs on the UI thread** when the event is published from a non-UI thread, using the bus's injectable dispatcher. (R1, R2)

---

## 4. Dossier inaccuracies

1. **Event bus delivery modes.** The dossier says `DeliveryMode.SYNC` / `EDT`. There are four: `SYNC`, `ASYNC_WORKER`, `EDT_ORDERED`, `EDT_COALESCED` (`events/DeliveryMode.java`). The difference matters: `EDT_ORDERED` defers even when published from the EDT, which is what orders the pushes in Q2.2.
2. **"All repainting at 60 Hz."** `GlideArcCanvas`, `KnobGlideArcCanvas` and `MeterStrip` refresh at 10 Hz per running engine plus about 3 Hz from polling. The 60 Hz full repaints are `HeroCanvas` and `ConveyorCanvas`, and they also run while stopped.
3. **"160 ms ease-out glide" on the conveyor.** It is a 32-pixel nudge of the whole row, not a slide from slot to slot.
4. **"Pre-warms all distinct chords of a loaded track … 0 ms Beat-1 lookup."** `preSolveAsync` is called only with the active form's chords (`app/chords/ChordVoicingsTabPanel.java:215,250`), and a cache miss is solved synchronously on the EDT. The practical impact is nil: a cold solve measured 0.4–5 ms.
5. **"Persist complete cockpit states … debounced `last-profile.json`."** Autosave is triggered only by voicing and MRT-console changes; the save inside `loadProfile` is dead code (R10); and at startup only the chord view is read back (`restoreLastSessionAtStartup(false)`).
6. **"Suppressed while `restoring == true` … so named profile pins win."** True for the EDT dialog path only. It does not hold when the track is missing (R7) or when another thread resets the flag (R1).
7. **"Four asynchronous subsystems simultaneously."** The Real Loops decode in `loadProfile` is synchronous on the EDT; the roulette reload is asynchronous but feeds nothing back; ChordPulse's load reply publishes only beat and transport events. Only the MRT console restore is asynchronous in a way that matters.
8. **Hotspot list.** It says five classes and lists six; `HarmonicBridgeService` (1,107 lines) is over the threshold and omitted.
9. **"Borrowed `G → Bm`" in E Mixolydian.** Only `G` is borrowed. `Bm` is the diatonic v chord.
10. **"Secondary dominant `Badd11` / `F#m11`" in C# Aeolian.** `Badd11` is the diatonic bVII with every tone in the key; `F#m11` is the diatonic iv. Neither is a secondary dominant.
11. **"`score=90` hammer-ons."** 90 is the base. Actual priority for the unstarred 4th on the tonic is 104–116 where it is displayed (after the hammer and string bonuses), and up to 161 when the 4th is the key's money note.
12. **Test name.** `…WithoutDuplicatePromptPush…` asserts only that the roulette published no `PromptSelectedEvent`. It does not observe MRT pushes.

Confirmed as stated: all line counts; `Bm7` and `Am7` lasting one beat at 110 BPM in the Elizabeth Reed vamp manifest (the groove variant is 115 BPM); `Aadd9` lasting one beat at 68 BPM in Slow Dancing; the 15 s model-switch wait; the 1,200 ms autosave debounce; and that roulette filter restore sends nothing to Hello A2A.

---

## What I could not verify

- **Anything against a running Hello A2A.** The push orderings in Q2.2 are derived from the code's queueing rules, not observed on the wire.
- **Whether the active ladders contain glide stones**, which decides whether the stone walk in Q2.2 actually occurs. That is preset data, not code.
- **Metal versus MLX contention, resident memory after many auditions, and timer throttling when the window is hidden.** Each is tagged HYPOTHESIS with its measurement.
- **Track decode time and cold-cache scan time.** The scan was timed warm only.
- **The existing unit tests' current pass state.** I did not run `mvn -q test`.
- **`toChordType` and `toJamDeckQuality` mappings for `m11` and `add11`** against the upstream `javabot-jamhunter` definitions. The harness showed `Badd11` and `F#m11` full grips that do contain the 11th, but I did not audit the mapping tables.
- **The inside of `WavSectionLooperEngine`'s locking**, by agreement with the companion review.
