# Fable Review Dossier 3 of 3 — Practice Studio v2 Architecture, Live Chords/Embellishment Deck, Studio Profiles & Phase 2 Roadmap

**Date:** 2026-12-30  
**Target Scope:** Full-stack desktop architecture of `/Users/farles/git/practice-studio` (`HEAD = e6c4fd8`, 4 Maven modules: `studio-events`, `studio-harmonic`, `studio-roulette`, `studio-app` + embedded `com.mrt3:mrt-core/mrt-ui`, `com.jamdeck:jam-core`, `com.javabot:javabot-jamhunter`), focusing on the newly built Lower-Left Chords & Embellishment Deck, Full Studio Profile Snapshots, cross-module boundaries, and upcoming Phase 2 features.  
**Companion Dossiers:**
- [FABLE_REVIEW_1_REAL_LOOPS_AND_HARMONIC_DSP.md](FABLE_REVIEW_1_REAL_LOOPS_AND_HARMONIC_DSP.md) (Real Loops Pipeline, Beat-1 DSP, Live Time-Stretch & Section Audio Prompts)
- [FABLE_REVIEW_2_MRT3_CONTROL_GLIDE_AND_SLERP.md](FABLE_REVIEW_2_MRT3_CONTROL_GLIDE_AND_SLERP.md) (MRT3 Live Control Surface, Dual-LFO Modulation, Smooth Switch & 768-d MusicCoCa SLERP)

**How to Review This Document:** Please critique like a principal desktop/Swing systems architect and guitar pedagogy designer. Hunt for god-class creep, cross-subsystem state synchronization races (especially during Profile Restore and track switching), EDT/repaint performance traps at 60 Hz, music-theory edge cases in our voicing & H/P embellishment solvers, and architectural debt we should pay down *before* wiring Phase 2 (Dynamic Fretboard + Fishman TriplePlay MIDI + footswitches + AI Architect build history).

---

## 1. Repository & Module Map (`practice-studio`, `HEAD = e6c4fd8`)

Four Maven modules with strict automated classpath & zero-Swing guardrails (`StudioEventsHasNoSwingTest`, `StudioClasspathHygieneTest`):

1. **`studio-events` (Pure Java — Zero Swing/AWT):**
   - `StudioEventBus` (`DeliveryMode.SYNC` / `EDT`), `StudioEvent` sealed records (`ArrangementLoadedEvent`, `SectionQueuedEvent`, `SectionChangedEvent`, `ChordChangedEvent`, `BeatTickEvent`, `TransportStateEvent`, `HarmonicEngineChangedEvent`, etc.), `ActiveChord`, `ChordQualityKind`, `HarmonicSource` (`CHORDPULSE`, `JAM_DECK`, `REAL_STEM_LOOPER`), `StudioSettings`, plus immutable JSON voicing contracts `ChordVoicingConfig` and `ChordViewProfileSnapshot`.
2. **`studio-harmonic` (Headless Engines — Zero Swing/AWT):**
   - `HarmonicBridgeService` (ChordPulse MIDI/Ghost Anchor bridge + `JamArrangementSpec`), `AudiationController` (`4+4` silent-bar ear-training blanking), `StudioHarmonicCoordinator` (`414` lines — enforces strict mutual exclusion between ChordPulse and Real Loops and suppresses ChordPulse background polling while Real Loops is active), and `realloops/` (`WavSectionLooperEngine` `1,698` lines, `MonitorBusPumper` `510` lines, `LoopStretchManager` `233` lines, `RealLoopLibraryRepository` `156` lines).
3. **`studio-roulette` (Sidecar Client & Table UI):**
   - `PromptIndexRepository` (SQLite reader for `prompt_index.sqlite` / `prompt_index_spafford.sqlite`), `HttpMusicCoCaSidecar` (`:8766` bridge), `PromptRoulettePanel` (`1,256` lines — filterable table + **`Near BPM`** live tolerance filter synced to active harmonic BPM + 1-click `✦ Random -> A2A` strictly respecting active table filters!).
4. **`studio-app` (Main Cockpit, Chords Deck, Profiles & Conductors):**
   - `StudioApp` (`731` lines), `StudioFrame` (`177` lines — Tabs: `Performance` | `Prompt Roulette` | `Real Loops` | `Jam Deck`), `StudioMenuBar` (`401` lines — Profile chip + `⌘S`/`⌘O`), `PerformanceCockpitPanel` (`1,129` lines), `HarmonicHeroPanel` (`382` lines), `SectionStripPanel` (`297` lines), `RealLoopsTabPanel` (`775` lines), `RealLoopsTempoConductor` (`510` lines), `MrtLadderConductor` (`302` lines), `AiProgressionDrawer` (`485` lines), `JamArchitectSession` (`427` lines).
   - `chords/` (`~3,400` lines across 8 classes) + `profile/` (`~960` lines across 4 classes).

### Recent Commits (`e6c4fd8`)
- `6b64fe3` — Initial Practice Studio v2: Cockpit, Ghost Anchor, Prompt Roulette, Real Loops Phase 2
- `154fc22` — Add `Near BPM` filter to Prompt Roulette with persisted tolerance and live harmonic BPM sync
- `24e3aff` — Add Lower-Left Chords Deck (Triads/Shells/Sus) & Studio Profile Snapshots
- `e6c4fd8` — Add chord-box H/P embellishment diamonds with key/mode diatonic filtering

---

## 2. Lower-Left Tabbed Practice Deck (`chords/` + `LowerStageDeckPanel`)

Replaces the lower-left `fretboardSlot` placeholder inside `PerformanceCockpitPanel` with an extensible `LowerStageDeckPanel` (`92` lines: Tab A **`Chords`** active by default, Tab B **`Fretboard`** Phase 2 mount slot).

### 2.1 Voicing Engine (`ChordVoicingService.java`, `1,069` lines)
Combines two reused upstream Java engines (zero upstream edits):
- `com.jamdeck:jam-core` (`TriadSolver`, `TriadShape`, `StringSet`)
- `com.javabot:javabot-jamhunter` (`VoicingSolver`, `VoicingValidation`, `ChordSymbols`, `ChordFormulas`, `Fretboard`)

Produces unified 6-string `VoicingOption` candidates across 5 musical categories:
1. **Shells (`R–3–7`)** — `SHELL_6` (E-D-G), `SHELL_5` (A-D-G), `SHELL_R37` (preserves actual 7th on 7th chords!).
2. **Upper-Structure Rootless Triads (`3–5–7`)** — solves the upper triad (`G#m` for `Emaj7`, `G` for `Em7`, `C#dim` for `A7`, `Dm` for `Bm7b5`) across G-B-e, D-G-B, A-D-G so the player gets rich 7th voicings over MRT3's bass.
3. **Core Triads (`R–3–5`)** — closed 3-string shapes across all 4 string sets (Root / 1st / 2nd inv), highlighting bass-matching inversions for slash chords (`F#/A#`).
4. **Sus Color (`Sus2` / `Sus4` / `7sus4`)** — toggled via `+Sus` (default ON) for any chord with a perfect 5th.
5. **Full Grips** — `FULL` + `COMPACT_CORE` (including `add11`, `m11`, `7#9`, open/barre grips).

- **Background Pre-Solver (`studio-voicing-solver` daemon):** Pre-warms all distinct chords of a loaded track/arrangement off-EDT for `0 ms` Beat-1 lookup.
- **Auto Voice-Leading:** Pinned chords (`★`) always render their exact pinned grip in slot 1 of the conveyor; unpinned chords pick the candidate minimizing `|centerFret - previousAnchorFret|`.
- **Per-Chord Non-Modal Popup (`ChordVoicingConfigPopup.java`, `526` lines):** Locks to the clicked chord while playback rolls underneath; supports per-chord mode/string-set/fret-zone/`+Sus` overrides, shape hiding, and custom fret entry (`x-x-10-9-8-7`) validated via `VoicingValidation` (with `trustedPhysicalOverride` for wide stretches).

### 2.2 Diatonic H/P Embellishment Solver (`VoicingEmbellishmentSolver.java`, `291` lines — `e6c4fd8`)
4-layer deterministic solver painting 1–2 fret hammer-on, pull-off, and blues grace-note diamond hints directly onto sounding strings inside `StudioChordBoxPainter` (`284` lines):
1. **Guitar-Native Anchors:** `3↔4`, `b3↔4`, `5↔6` (Hendrix/Dorian 6th), `R↔9`, `R→b7/7`, shell/upper-triad `b7/7→6`, sus resolutions, and contextual `b3→3` blues grace hammers (gated to `DOM7` or tonic in Blues/Mixolydian).
2. **Biomechanics & 5-Fret Window:** `span <= 4`, pull-off anchor guard, no unison collisions, dense 5–6 string barres restricted to treble strings `G, B, e`, max fret `17`.
3. **Live Key/Mode Diatonic Filter (`HarmonicKeyContext`):** Rejects out-of-mode clashes (e.g., rejects natural `D` over `A` in `B Mixolydian`) and highlights `★ Money Note` targets.
4. **Anti-Clutter Cap:** Max 1 fill/string, max 2/box on conveyor/strip (3 in popup), prioritizing Money Notes & top strings.

### 2.3 Live Conveyor UI (`ChordVoicingsTabPanel.java`, `884` lines)
- **Top Row:** Right-to-left progression conveyor (`NOW` + next 2–3 upcoming chords, `160 ms` ease-out glide on Beat 1, beat countdown on `NEXT`, respects `AudiationController` blanking).
- **Bottom Row:** Collapsible horizontal scrollable options gallery for the `NOW` chord (1-click `★ Pin` into top conveyor & active profile; collapse to expand conveyor diagrams to ~185 px tall).

---

## 3. Full Studio Profile Snapshots & Per-Track Scoping (`profile/`)

`StudioProfileManager` (`462` lines) + `StudioProfileStore` (`198` lines) + `StudioProfileSnapshot` (`89` lines) persist complete cockpit states atomically to `~/.practice-studio/profiles/<slug>.profile.json` + debounced (`1200 ms`) `~/.practice-studio/last-profile.json`:
1. **`ChordViewProfileSnapshot`** (global view mode, string set, `+Sus`, dot labels, auto voice-lead, expanded state, conveyor count, and every chord's `★` pin / per-chord overrides / hidden shapes).
2. **`HarmonicProfileState`** (Real Loops track ID + section + BPM + BPM mode + stem mix + monitor mute/gain, OR ChordPulse multi-section `JamArrangementSpec` + style + BPM + Ghost Anchor + Pre-Swell + Audiation).
3. **`MrtConsoleSnapshot`** (direct reuse of `mrt-core`; optional `"Switch MRT3 model"` checkbox; never overwrites `I/O Offset`).
4. **`RouletteProfileState`** (DB filename + source/vibe/year/keysOnly/`Near BPM` enabled & tolerance/search query).
5. **Per-Track Chord Pin Scoping (`onHarmonicEngineChanged`):** Automatically saves outgoing Real Loop track pins under `realloop:<trackId>` and restores the incoming track's pins (suppressed while `restoring == true` during a named Profile load so named profile pins win!).

---

## 4. Specific Questions for Fable to Critique

### Q1. Complexity Hotspots & Architectural Boundaries
Across `practice-studio` + `mrt-ui`, five classes have crossed or neared the 1,000-line mark as features stacked rapidly over 48 hours:
- `WavSectionLooperEngine.java` (`1,698` lines)
- `PromptRoulettePanel.java` (`1,256` lines)
- `PerformanceCockpitPanel.java` (`1,129` lines)
- `ChordVoicingService.java` (`1,069` lines)
- `MrtConsolePanel.java` (`955` lines) + `ChordVoicingsTabPanel.java` (`884` lines)

1. Which of these represent **real structural coupling / bug-magnet risk** (needs decomposition *before* Phase 2 Fretboard & MIDI) vs. benign UI layout verbosity?
2. `StudioApp` (`731` lines) manually wires 12+ managers/panels/conductors together. Is there a single missing coordination abstraction (e.g., a unified `PerformanceSessionState` / `CommandBus`) that would prevent subtle circular reactions between `StudioProfileManager`, `RealLoopsTempoConductor`, `MrtLadderConductor`, `PromptRoulettePanel` (`Near BPM`), and `ChordVoicingService`?

### Q2. Cross-Subsystem State Races During Profile Restore & Live Switching
1. **Profile Restore Ordering:** Loading a `StudioProfileSnapshot` touches four asynchronous subsystems simultaneously (Real Loops disk decode + stretch warmup, ChordPulse bridge, `MrtConsolePanel` async model switch up to `15 s` + preset/knobs/roles, and Prompt Roulette SQLite reload + `Near BPM` filter). What race conditions lurk here (e.g., `restoring` boolean clearing on EDT before async Real Loops / MRT3 callbacks complete, causing `onHarmonicEngineChanged` to clobber the profile's chord pins, or `autoSaveTimer` firing a partial half-restored state into `last-profile.json`)?
2. **Duplicate / Conflicting A2A Pushes:** When restoring a Profile OR switching Real Loops tracks while `MrtLadderConductor` (Pre-Swell/Beat-1) + `RealLoopsTempoConductor` (`Match Prompt`) + `PromptRoulettePanel` are all wired to `StudioEventBus`, what invariants guarantee we never double-fire a Hello A2A prompt push or trigger an unwanted SLERP morph during restore?

### Q3. Live Performance UI Ergonomics, 60 Hz EDT Hygiene & Scaling to 1,000+ Real Loops
1. **60 Hz Paint Budget on macOS Retina (2× HiDPI):** With `HarmonicHeroPanel` beat lamps + `ChordVoicingsTabPanel` `160 ms` conveyor slide + `StudioChordBoxPainter` diamond overlays + `GlideArcCanvas` + `KnobGlideArcCanvas` + `MeterStrip` all repainting inside one `1400×840` Swing frame while Hello A2A consumes `30.4 ms / 40 ms` on the M5 GPU — could Swing/Metal UI compositing (`sun.java2d.metal`) contend with Hello A2A's MLX Metal queue and cause audio resyncs? Should we throttle non-essential canvas repaints (`15–20 Hz` on LFO arcs/meters, dirty-region repaints on conveyor only during active transitions)?
2. **Library Scale (`93` → `1,000+` Real Loops):** `RealLoopLibraryRepository` scans `track.json` manifests recursively; what happens to startup latency, RAM (especially if a user previews 20 tracks in a row in `RealLoopsTabPanel`), and `StudioProfileStore` per-track pin storage at 500–1,500 tracks?

### Q4. Music-Theory & Guitar Pedagogy Audit (`ChordVoicingService` + `VoicingEmbellishmentSolver`)
1. **Modal Interchange & Borrowed Chords (`VoicingEmbellishmentSolver`):** Suppose a song is tagged `E Mixolydian` (like *Cory Wong — Meditation*) and has a borrowed `G → Bm` bar, OR `C# Aeolian` (*Slow Dancing*) with a secondary dominant `Badd11` / `F#m11`, OR `A Dorian` (*Elizabeth Reed*) with `Am9 | Bm7 | Am7 | D6`. Does strict key/mode diatonic filtering (`HarmonicKeyContext`) accidentally suppress valid chord-local embellishments on borrowed chords, or let avoid notes (`4` over Major 3rd on tonic `I`!) slip through as high-priority `score=90` hammer-ons?
2. **Fast `1 + 3` Beat Chords (`Slow Dancing`, `Elizabeth Reed`):** On *Slow Dancing* (`68 BPM`: `Aadd9` lasts `1` beat = `0.88 s`) and *Elizabeth Reed* (`110 BPM`: `Bm7` lasts `1` beat = `0.55 s`, `Am7` lasts `1` beat = `0.55 s`), how will the `160 ms` conveyor animation + `NOW` options strip behave when chords flip every `0.55 s`? Should the bottom options strip debounce/pin or pause live-churning on `< 2`-beat passing chords so a player clicking `★ Pin` doesn't accidentally pin the wrong chord mid-click?

### Q5. Phase 2 Roadmap Sequencing & Cleanest Integration Seams
Looking at our next queued Practice Studio capabilities:
1. **Phase 2 Tab B:** Minimalist Dynamic Fretboard + Fishman TriplePlay floating viewport (using `LowerStageDeckPanel`).
2. **Hardware Live Control:** Physical MIDI footswitch (`ConductorTriggerTarget` section queue, `Groove Lock`, `✦ Random`, Guitar-to-AI "Cruise Control" visual state) + Fractal expression pedal → `KnobGlideEngine.onTrigger(SET_ENERGY)`.
3. **AI Architect Per-Chat Build History:** Sub-selector dropdown + `Load` button in `AiProgressionDrawer` over already-persisted `EventStore` `JamArrangementSpec` records, plus **Song-Mapped ChordPulse** injecting active ladder/song context into AI Architect prompts.
4. **Optional Real Loops Section Audio Prompts:** Wiring `accomp_prompt_10s.wav` (`[✓] Section Audio Prompt`) into `RealLoopsTabPanel` / `MrtLadderConductor` (gated on live ear-test passing!).

In what exact order should we tackle these — and what single small refactor right now would pay the biggest dividend across all four?
