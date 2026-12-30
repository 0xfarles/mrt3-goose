# Pre-Plan: Real-Audio Demixed WAV Section Looper ("Real Loops") in `practice-studio`

> **Purpose:** Architectural handoff brief for a fresh planning/implementation session in `/Users/farles/git/practice-studio`.  
> **Context repo:** `/Users/farles/git/mrt3-goose` (demixing pipeline, MRT3 fine-tuned MLX models, `com.mrt3:mrt-core` & `mrt-ui`).  
> **Target repo:** `/Users/farles/git/practice-studio` (`studio-events`, `studio-harmonic`, `studio-roulette`, `studio-app`).

---

## 1. Mission & Why This Matters

Replace (or complement) ChordPulse's synthetic MIDI backing with a **native, sample-accurate 48 kHz WAV Section Looper** driven by **real demixed studio jam tracks** (e.g., Elevated Jam Tracks, *Before The Dawn*, or manually prepared favorites) where **`bass` and `drums` have been stripped** via `mrt3-demix`, leaving clean, real-played **rhythm guitar (`guitar.wav`) and/or keys/pads (`other.wav`)**.

Unlike ChordPulse (where robotic MIDI chords are muted from the player's speakers as a hidden Ghost Anchor), these demixed studio chord stems sound **genuinely musical** — so the player can leave them **audible in their speakers/headphones** *while simultaneously* feeding them alongside live Fractal FM9 lead guitar into **Hello A2A**, letting our fine-tuned Goose (`Cotter s0400`) and Spafford (`s0400`/`s2400`) adapters improvise a live, responsive jam-band rhythm section (`bass`, `drums`, complementary `keys`) around real human harmony.

### Empirically Verified POC (Already On Disk!)
We ran a full end-to-end proof-of-concept on `yFio_dOM1d4.mkv` (*"Deep Gliding Groove in B"*, B Ionian, `115.0 BPM`, Elevated Jam Tracks) in `/Users/farles/git/mrt3-goose/data/eval/elevated_poc/yFio_dOM1d4/`:
- **Demixing (`mrt3-demix --profile standard --device mps`):** Stripped `bass` & `drums` cleanly; isolated `guitar.wav` (`-22.0 dBFS`, studio-clean shimmering arpeggios, zero drum smear) and `other.wav` (`-25.5 dBFS`, lush Rhodes/pad).
- **Exact seamless seams:** Beat-1 snapped from isolated kick transients (`0.1 ms` drift across 32 bars) + `20 ms` equal-power tail-wrap crossfade → invisible Bar-8 → Bar-1 loop seam.
- **8-bit MLX Ear-Audit (`demo.html`, 12/12 renders, `0/12` drones, `max_repeat_run = 4–6`):**
  - **`guitar + keys` (A → B pivot @ `16.7 s`):** Warm onset lock jumped ~50% across all three fine-tunes, nearly doubling Stock (`+0.178`): **Spafford `s0400 +0.314`**, **Goose Cotter `s0400 +0.306`** (full `+0.315`), **Spafford `s2400 +0.292`** (chroma `0.452`). Zero keys collision — sounds like a pro-mastered record.
  - **`guitar_only` (rhythm guitar solo):** Super tight (`Cotter s0400 +0.217`, `Spafford s0400 +0.189`, chroma `0.411`) with full keys/bass/drums lane open to MRT3.
- **Live verified fixture ready for Day-1 testing:**  
  `/Users/farles/git/mrt3-goose/data/eval/elevated_poc/yFio_dOM1d4/loops/track.json` (plus `secA_8bar__{guitar_only,other_only}.wav` and `secB_16bar__{guitar_only,other_only}.wav`).

---

## 2. User Experience Goals

1. **Dedicated Browser Tab (`Real Loops` — sibling to `Prompt Roulette`):**
   - Giant filterable `JTable` listing all prepared tracks discovered across one or more local library folders (scales cleanly from 2 manually prepared test tracks up to 1,700+ overnight-processed tracks).
   - Filters: free-text search (title/tags/source), Key, Mode, BPM band, Source/Channel, Favorites-only toggle, plus `↻ Rescan`.
   - Top hero preview card for the selected row: Title, Key/Mode, BPM, section summaries (`A Section`, `B Section`, ...), stem-mix preview (`Guitar + Keys` / `Guitar Only` / `Keys Only`), local **`▶ Audition`** toggle, and **`Load into Performance`** button (loads into the Performance tab's Chord View & switches to Tab 1).
2. **Seamless Performance Tab Integration (Zero Duplicate Chord UI):**
   - Loading a track populates the **exact same Performance View**:
     - **`SectionStripPanel`:** Shows clickable section pills (`1: A Section · Groove`, `2: B Section · Peak`, ...) with **`Pre-Swell on Queue`** and pulsing amber **`QUEUED (X.Xb)`** countdowns.
     - **`HarmonicHeroPanel`:** Shows giant synced live chord symbol (`Emaj7`), chord tones, guide tones, money note, `UP NEXT` preview (`G#m`), and 4-beat bar indicator.
     - **`MrtLadderConductor`:** Fires Pre-Swell on queue or Beat-1 ladder rung jumps automatically.
     - **Existing hotkeys work unchanged:** `1..8` / `[` / `]` / `Alt+1..8` queue sections on Beat 1; `Shift+1..8` cuts immediately; Phase 2 Fretboard & MIDI footswitches inherit this automatically via `StudioEventBus`.
   - **Loop each section independently (identical to ChordPulse Section Strip):** Active section loops seamlessly forever until the user clicks/queues/triggers another section, switching cleanly on the **exact sample boundary of Beat 1** (`0 ms` jitter, zero CrossOver/ChordPulse bridge latency!).
   - **Live Stem-Mix & Output Routing Controls (Performance transport bar when Real Loops mode is active):**
     - Instant real-time stem mix buttons/sliders without stopping playback: **`Guitar + Keys`** (default), **`Guitar Only`**, **`Keys Only`**, plus trim gain (`-12` to `+6 dB`).
     - Dedicated **Audio Output Device** selector (e.g., BlackHole 2ch / Loopback / Multi-Output Device / Speakers) persisted in `StudioSettings` so the player can feed Hello A2A + monitor cleanly without feedback.
3. **Dead-Simple Manual Track Authoring (for immediate testing):**
   - A user can drop a folder with `track.json` + 48 kHz stereo `.wav` (or `.flac` if supported) files anywhere under the configured library root, click `↻ Rescan`, and load it immediately.

---

## 3. Canonical On-Disk Track Bundle Schema (`track.json`)

Each prepared track lives in its own directory containing `track.json` and 48 kHz stereo PCM audio files (all stems within a section MUST share exact sample rate `48000 Hz`, 2 channels, and identical frame counts):

```text
<real-loops-root>/
└── yFio_dOM1d4/
    ├── track.json
    ├── secA_8bar__guitar_only.wav
    ├── secA_8bar__other_only.wav
    ├── secB_16bar__guitar_only.wav
    └── secB_16bar__other_only.wav
```

### `track.json` Schema (v1 — Human-Editable & Batch-Friendly)
```json
{
  "schemaVersion": 1,
  "id": "yFio_dOM1d4",
  "title": "Deep Gliding Groove in B",
  "source": "Elevated Jam Tracks",
  "videoId": "yFio_dOM1d4",
  "key": "B",
  "mode": "Ionian",
  "bpm": 115.0,
  "beatsPerBar": 4,
  "tags": ["groove", "modern", "gliding"],
  "defaultStemMix": "guitar_plus_keys",
  "favorite": false,
  "notes": "Optional description",
  "sections": [
    {
      "id": "A",
      "name": "A Section",
      "bars": 8,
      "recommendedRung": "groove",
      "recommendedEnergy": 0.45,
      "stems": {
        "guitar": "secA_8bar__guitar_only.wav",
        "other": "secA_8bar__other_only.wav"
      },
      "chords": [
        { "bar": 0, "beat": 0, "beats": 8, "symbol": "Emaj7" },
        { "bar": 2, "beat": 0, "beats": 4, "symbol": "G#m" },
        { "bar": 3, "beat": 0, "beats": 4, "symbol": "F#add11" },
        { "bar": 4, "beat": 0, "beats": 8, "symbol": "Emaj7" },
        { "bar": 6, "beat": 0, "beats": 4, "symbol": "G#m" },
        { "bar": 7, "beat": 0, "beats": 4, "symbol": "F#/A#" }
      ]
    }
  ]
}
```

### Schema Flexibility Rules
- **Flexible stems per section:** A section may supply `{ "guitar": "...", "other": "..." }` (enabling live `Guitar + Keys` / `Guitar Only` / `Keys Only` switching), OR just `{ "other": "..." }` (like *Before The Dawn*, which has no rhythm guitar — only keys/Rhodes), OR `{ "bed": "..." }` (single pre-mixed chord bed). When only one stem exists, unavailable mix modes disable cleanly rather than failing.
- **Exact bar-locked loop length:** `expectedFrames = round(bars * beatsPerBar * (60.0 / bpm) * 48000.0)`. Validate loaded WAVs are 48 kHz stereo and derive exact `framePerBeat = totalFrames / (bars * beatsPerBar)` from actual buffer length so visual beats/chords NEVER drift from the audio loop even after 1,000 passes!
- **Optional `favorite` persistence:** Store user favorites separately in `~/.practice-studio/real-loops-favorites.json` (keyed by track `id`) so `track.json` inside read-only/regenerated media folders doesn't need to be mutated.

---

## 4. Architecture & Integration Seams in `practice-studio`

Check existing modules & guardrails first (`StudioEventsHasNoSwingTest`, `StudioClasspathHygieneTest`):

### A. `studio-events` (Pure Java — Zero Swing!)
1. **`HarmonicSource.java`:** Add enum constant:
   ```java
   /** Real demixed studio WAV section looper with bar-synced chords. */
   REAL_STEM_LOOPER
   ```
2. **`StudioSettings.java`:** Add optional persisted fields (backward-compatible defaults when absent from `studio.json`):
   - `String realLoopsDir` (default: `~/git/mrt3-goose/data/real_loops` — plus allow adding/scanning extra folders or pointing directly at `data/eval/elevated_poc` for immediate testing!).
   - `String realLoopsAudioDevice` (default `""` = system default mixer; lets user select e.g. `"BlackHole 2ch"` or `"Loopback Audio"`).
   - `String realLoopsDefaultStemMix` (default `"guitar_plus_keys"`).
   - `double realLoopsGainDb` (default `0.0`).
3. **Optional `StudioEvent` additions** (only if needed — check if existing events suffice!):
   - Existing `ArrangementLoadedEvent`, `SectionQueuedEvent`, `SectionChangedEvent`, `ChordChangedEvent`, `BeatTickEvent`, `TransportStateEvent` ALREADY carry 95% of everything!
   - Optional `StemMixChangedEvent(String mixMode, double gainDb, String outputDevice, long timestampNanos)` if UI badges/coach need it.

### B. `studio-harmonic` (Headless Engine — Zero Swing!)
1. **Domain & Loader:**
   - `RealLoopTrack`, `RealLoopSection`, `RealLoopChord`, `StemMixMode` (`GUITAR_PLUS_KEYS`, `GUITAR_ONLY`, `KEYS_ONLY`).
   - `RealLoopLibraryRepository`: recursively scans `realLoopsDir` (plus any extra configured test paths) for `track.json` files off-EDT, validates metadata gracefully (logging bad manifests without crashing the table), and merges favorites.
   - Reuse existing chord-symbol parsing (`HarmonicAdapters` / `ActiveChord.of(...)`) to map chord strings like `"Emaj7"`, `"G#m"`, `"F#add11"`, `"F#/A#"`, `"Badd11"`, `"G#m11"` into canonical `ActiveChord` pitch classes, guide tones, slash bass, and mode money notes! *(Verify `add11` / `m11` / slash-chord parsing in existing `HarmonicAdapters` and add unit tests covering `yFio_dOM1d4`'s exact symbols!)*
2. **Sample-Accurate PCM Engine (`WavSectionLooperEngine`):**
   - Pre-loads all sections of the currently loaded `RealLoopTrack` into stereo interleaved `float[]` (or `double`-precision gain-scaled `short[]`/`byte[]`) buffers in memory (~15–25 MB for a 2-section 48 kHz stereo track).
   - **Audio output abstraction (`PcmAudioSink`):**
     - Production: `JavaSoundPcmSink` wrapping `javax.sound.sampled.SourceDataLine` (`48000 Hz, 16-bit signed LE, 2ch`, buffer ~`1024–2048` frames ≈ `21–42 ms`), selectable by `Mixer.Info` name (`listOutputDevices()`).
     - Test / `--fake-all` / `--screenshot`: `FakePcmAudioSink` driven by injected `LongSupplier nanoClock` so unit tests and headless renders run deterministically with zero OS audio hardware!
   - **Playback Thread & Seamless Section Switching:**
     - Single high-priority daemon audio pump thread writing `512`-frame chunks (`10.67 ms` per chunk).
     - Maintains exact `long sectionFramePos` (`0 <= sectionFramePos < activeSection.frameCount()`).
     - **Live Stem Mixing:** On each 512-frame chunk, computes `out = masterGain * (guitarGain * guitar[i] + otherGain * other[i])` with 1-pole or linear `10 ms` gain ramping when the user clicks `Guitar + Keys` ↔ `Guitar Only` ↔ `Keys Only` (zero clicks or zipper noise!). Soft-clips / clamps safely at `±0.99`.
     - **Bar-Quantized Section Switch (exact Beat 1!):**
       - `queueSection(idx)` records `queuedSectionIndex` and immediately publishes `SectionQueuedEvent` (with exact `beatsRemaining` and `preSwellEnabled`, triggering `MrtLadderConductor` Pre-Swell!).
       - When `sectionFramePos` reaches `activeSection.frameCount()`:
         - If `queuedSectionIndex != null`, atomically switches `activeSection = sections.get(queuedSectionIndex)`, sets `sectionFramePos = 0`, applies a short `10 ms` micro-crossfade across the boundary (blending the final frames of outgoing section if available or fading smoothly into frame 0 of incoming section), clears `queuedSectionIndex`, and publishes `SectionChangedEvent`!
         - Otherwise wraps cleanly to `sectionFramePos = 0` (the WAV itself already has a `20 ms` tail-wrap crossfade baked in, so `A → A` wrap is bit-perfect!).
     - **Immediate Cut (`switchSectionNow(idx)`):** Crossfades (`15 ms`) directly to frame `0` of `sections.get(idx)` and publishes `SectionChangedEvent(immediateCut = true)`.
     - **Transport:** `play()`, `playFromStart()`, `stop()`, `syncPlayheadToTop()` (jumps cleanly to frame 0), `nudgePlayheadBeats(±1)` (shifts `sectionFramePos` modulo `frameCount` by `±framesPerBeat`).
   - **60 Hz Playhead & Chord Publisher (`pollPlayheadTick()`):**
     - Reads the **actual audible frame position** (written frames minus queued audio-buffer latency, or exact `line.getLongFramePosition()` anchored to section start — critical so on-screen chord flips align visually with what hits the speakers, not 30 ms early!).
     - Emits `BeatTickEvent` (normalized to `PlayheadClock.TICKS_PER_BEAT` so `SectionStripPanel` countdowns and `HarmonicHeroPanel` beat lamps work with ZERO changes!) and emits `ChordChangedEvent` strictly on chord-index changes (respecting `AudiationController`!).
3. **Unified Harmonic Router (`StudioHarmonicCoordinator` — implements `ConductorTriggerTarget`):**
   - Owns BOTH `HarmonicBridgeService` (ChordPulse) and `WavSectionLooperEngine` (Real Loops) and tracks `enum ActiveEngine { CHORDPULSE, REAL_LOOPER }`.
   - **Strict mutual exclusion:**
     - Loading a Real Loop stops ChordPulse (`harmonicService.stop()`) and switches `activeEngine = REAL_LOOPER`, emitting `ArrangementLoadedEvent`, initial `ChordChangedEvent(HarmonicSource.REAL_STEM_LOOPER)`, and `TransportStateEvent`.
     - Loading a ChordPulse progression (via AI Architect or Jam Deck) stops `wavLooper.stop()` and switches `activeEngine = CHORDPULSE`!
   - Delegates `play/stop/fromStart/sync/nudge`, `ConductorTriggerTarget` (`queueSection`, `queueNext/Prev`, `switchSectionNow`, `setPreSwellOnQueue`), `pollPlayheadTick()`, and `activeChords()` cleanly to whichever engine is active!
   - Also ensures ChordPulse background polling (`onDriverReply`) does **NOT** clobber `HarmonicHeroPanel` or `TransportStateEvent` while `activeEngine == REAL_LOOPER`! *(CRITICAL INVARIANT — easy bug to avoid up front!)*

### C. `studio-app` (UI Wiring)
1. **New Tab in `StudioFrame`:**
   - Tabs: `Performance` | `Prompt Roulette` | **`Real Loops`** | `Jam Deck`.
2. **`RealLoopsTabPanel` (mirrors `PromptRoulettePanel`'s polished FlatDarkLaf card layout):**
   - Top filter bar: Search, Key, Mode, BPM band, Source, Favorites-only, `↻ Rescan`, Library path indicator.
   - Selected-track preview card: Title, Key/Mode/BPM badge, clickable section pills previewing chord progressions, stem availability badges (`Guitar`, `Keys/Other`), quick in-tab **`▶ Audition`** button (using a local preview player or short loop), **`★ Favorite`**, and prominent **`Load into Performance`** CTA.
   - Giant sortable/filterable `JTable`: `Title | Key | Mode | BPM | Sections | Stems | Source | ★`.
   - Double-clicking a row (or pressing Enter) loads it into Performance & switches to Tab 1.
3. **`PerformanceCockpitPanel` Top Bar Adaptation:**
   - Keep transport buttons (`Play`, `From Start`, `Stop`, `Sync`, `-1b`, `+1b`) unified!
   - Use a small `CardLayout` slot in the middle/right of the transport bar:
     - **ChordPulse mode:** existing `CpStyle` dropdown + `Keep BPM` + `BPM` spinner + `Ghost Anchor` toggle.
     - **Real Loops mode:** fixed native track BPM pill (`115 BPM`) + **Stem Mix segmented selector (`Gtr+Keys` / `Guitar` / `Keys`)** + **Trim dB spinner/slider** + **Audio Out device dropdown** (e.g., `BlackHole 2ch`, `MacBook Pro Speakers`, `External Headphones`) + `REAL AUDIO` teal pill!
   - Keep `Audiation 4+4` and `AI Architect` always accessible (clicking AI Architect's `Build Sections` cleanly hands control back to ChordPulse!).
4. **`MrtLadderConductor.buildStudioContext(...)`:**
   - When `activeEngine == REAL_LOOPER`, report active Real Loop track title/key/BPM/sections cleanly instead of claiming ChordPulse is active.

---

## 5. Audio Routing Note (macOS — Audible Chords + Hello A2A, Zero Feedback!)

Because the user wants to **hear** the real demixed guitar/keys **AND** feed them into Hello A2A:
- **Recommended macOS routing (zero feedback loop):**
  - Set `Real Loops` **Audio Out** → **BlackHole 2ch** (or a Rogue Amoeba Loopback virtual bus).
  - Route **Fractal FM9 Guitar DI + BlackHole 2ch** → **Hello A2A Input** (and monitor BlackHole 2ch directly to speakers/headphones).
  - Route **Hello A2A Output** → **Klipsch / Headphones** strictly downstream (never looped back into BlackHole 2ch).
- Exposing a clean **Audio Output Device** dropdown directly in `practice-studio` (backed by `AudioSystem.getMixerInfo()` filtered to mixers supporting `SourceDataLine`) makes switching between Speakers (for quick solo auditioning) and BlackHole 2ch (for live Hello A2A jamming) a 1-click toggle!

---

## 6. Recommended Phased Implementation Plan

- **Phase 1 — Headless Core (`studio-events` + `studio-harmonic`):**
  1. Add `HarmonicSource.REAL_STEM_LOOPER` + `StudioSettings` fields (`realLoopsDir`, `realLoopsAudioDevice`, `realLoopsDefaultStemMix`, `realLoopsGainDb`).
  2. Build `RealLoopTrack` / `track.json` codec, `RealLoopLibraryRepository`, and chord-symbol parser coverage for extended chords (`Emaj7`, `F#add11`, `G#m11`, `F#/A#`).
  3. Build `WavSectionLooperEngine` + `PcmAudioSink` (`JavaSoundPcmSink` + deterministic `FakePcmAudioSink`) with exact sample-accurate looping, live stem-mix ramping, Beat-1 queued switching + Pre-Swell events, and audible-latency-compensated 60 Hz playhead publishing.
  4. Build `StudioHarmonicCoordinator` enforcing strict mutual exclusion between ChordPulse and Real Loops (verifying ChordPulse polling never stomps active Real Loops UI!).
  5. Full headless JUnit suite (including zero-Swing check, exact wrap/queue/cut event ordering, `yFio_dOM1d4` real `track.json` load test).
- **Phase 2 — UI Integration (`studio-app`):**
  1. Build `RealLoopsTabPanel` (filterable `JTable`, preview card, audition, favorites, `Load into Performance`).
  2. Wire `StudioHarmonicCoordinator` into `StudioApp`, `StudioFrame` (Tab 3: `Real Loops`), `PerformanceCockpitPanel` (`CardLayout` mode strip for Stem Mix + Gain + Output Device), `HarmonicHeroPanel`, and `MrtLadderConductor`.
  3. Add `--tab realloops` screenshot support + smoke tests verifying switching `ChordPulse -> Real Loops -> ChordPulse` cleanly without leaks or stale events.
- **Phase 3 — First 2 Real Tracks Loaded & Live-Tested:**
  1. Point `realLoopsDir` (or preload copy) at `yFio_dOM1d4` (*Deep Gliding Groove in B*) + a 2nd user-selected favorite track (manually authored `track.json` + demixed WAVs from `mrt3-goose`) and playtest live with Fractal FM9 + Hello A2A!
  2. *(Later, in `mrt3-goose`):* Build the resumable overnight batch CLI (`~44 tracks/hr` on M5 MPS, `~7 MB/track` FLAC loops) to populate hundreds of Elevated Jam Tracks automatically.

---

## 7. Quick Decisions to Align On in `/plan` Mode

1. **Audio file formats:** Support `.wav` natively via JavaSound first, or also decode `.flac` on load (e.g., via `ffmpeg` pipe or Java FLAC library) so overnight batch libraries can stay compact (`~7 MB/track` FLAC vs `~25 MB/track` WAV)? *(Recommendation: support `.wav` natively + transparent `ffmpeg` PCM-pipe fallback for `.flac` so both work effortlessly!)*
2. **Looping behavior:** Default to **loop current section indefinitely** until user queues another section (matching ChordPulse Section Strip), plus optional future `Auto-Follow Form` toggle?
3. **Default library root:** Point `realLoopsDir` at `/Users/farles/git/mrt3-goose/data/real_loops` (symlink/copy `yFio_dOM1d4` there for immediate testing) or `~/.practice-studio/real_loops`?
4. **Live tempo stretch:** Keep **native BPM only** in v1 (zero time-stretch DSP artifacts — preserves pristine studio tone and `0 ms` latency).

---

## 8. Phase 2 Roadmap Additions (Validated from Live Playtest)

### 8.1 Dual-Bus Routing: Steady A2A Send vs. Independent Room Monitor Fader
Live playtesting confirmed the absolute sonic sweet spot is playing the Real Loop **lower in your speakers/headphones** (`-9` to `-18 dB`, or `0%` pure Ghost Anchor when comping your own chords) while keeping the **A2A Send bus steady at `0 dB`** so MRT3's freshly generated drums/bass/keys dominate the room mix with full harmonic/rhythmic lock.
- Add an optional secondary `PcmAudioSink` (or channel-split bus) with an independent **`Monitor` gain fader + 1-click `Ghost Anchor` mute** separate from the steady `A2A Send` bus (with `10 ms` click-free gain ramping and persisted `StudioSettings` device/level).

### 8.2 Background-Thread Live BPM Time-Stretch & `Type-II BPM Wander`
On Apple Silicon M5, pitch-locked time-stretching of a stereo 15–30 s loop runs at **~15–40× real-time (`~0.6–1.5 s` on 1 CPU core, `0%` Metal GPU)** — completely transparent within **`±12–15%`** BPM, especially when tucked lower in the room mix under MRT3.

- **Stretcher backend (plug-in interface `LoopTimeStretcher`):**
  - **Primary:** **`rubberband` R3 (`rubberband-r3` or `rubberband -3`, installed via `brew install rubberband`)** invoked off-thread on 48 kHz stereo PCM (preserving electric guitar transients cleanly with minimal phase smear).
  - **Automatic fallback:** `/opt/homebrew/bin/ffmpeg` `atempo` filter if `rubberband` is not installed.
  - **Clamp safely to `±15%`** of `track.bpm` (warn/disable beyond `±15%` to prevent SpectroStream artifacts).

- **Padded-Wrap Stretching (Mandatory Seam-Click Guardrail):**
  - **Never** pass a bare `N`-sample seamless loop straight into Rubber Band or `atempo` — edge analysis windows see silence before `t=0` and after `t=end`, causing an audible volume dip/click at the loop wrap seam.
  - Instead, build a padded buffer **`[last 1.0 s of loop | full loop | first 1.0 s of loop]`** (`N + 96,000` frames @ 48 kHz), time-stretch that padded buffer at exact ratio `nativeBpm / targetBpm`, then extract the exact interior **`targetFrames = round(bars * beatsPerBar * 60.0 / targetBpm * 48000)`** starting at the stretched `1.0 s` offset and apply a **`20 ms` equal-power tail-wrap crossfade** (taking the extra `20 ms` directly from the stretched trailing pad!).
  - **Exact stem parity (`AGENTS.md` §3):** Stretch `guitar` and `other` with identical ratio and assert `guitarStretched.length == otherStretched.length == targetFrames * 2` (interleaved stereo) before publishing to the audio engine.

- **Multi-Section LRU Cache & Beat-1 Seamless Swap:**
  - Key cache entries by **`(trackId, sectionId, quantizedBpm)`** (quantized to `0.5` or `1.0 BPM`, LRU cap e.g. `8–12` stretched section sets in RAM; evict on track unload).
  - Whenever `targetBpm` changes, stretch the **currently playing section first** (highest priority), then immediately pre-stretch the **remaining sections of the loaded track** to the same `targetBpm` in the background so queuing Section B on Beat 1 never snaps back to native BPM!
  - Audio thread swaps atomically on **Beat 1 of the next bar** (`currentBarIndex` mapped directly into the new buffer with a **`15–20 ms` equal-power crossfade**). Because bar count never changes, on-screen chords, guide tones, Pre-Swell, and Phase 2 fretboard stay **100% sample-locked** automatically.

- **Controls in Real Loops transport bar:**
  - **`BPM` spinner** (`nativeBpm ± 15%`), **`↺ Native`** reset chip, and a subtle amber **`Stretching…`** indicator during background render.
  - **`BPM Mode`** selector:
    1. **`Locked` (default):** Fixed at native or manual target BPM (also supports footswitch nudges like `-2 / +2 BPM`).
    2. **`Type-II Wander`:** Slow organic live-drummer breathing — nudges `targetBpm` by **`±1 to ±2 BPM` only every `4–8 bars`** within a gentle corridor (default **`±5%`**, configurable up to `±12%`), **pre-rendering the next tempo `2–3 bars` ahead** so every Beat-1 swap is instantaneous (`0 ms` stall). Automatically freezes whenever **`Groove Lock` (`L`)** is engaged!
    3. **`Follow Peak`:** Couples live BPM smoothly to Prompt Glide / Ladder energy (`Quiet = -5%`, `Groove = 0%`, `Peak = +6%`), stepping phrase-quantized every 4 bars so climaxes naturally push forward and valleys settle back.
    4. **`Match Prompt` (1-click):** Reads the active Prompt Roulette window's indexed BPM and stretches the loaded Real Loop to match (clamped safely within `±15%`).
