# Groove Lab, guitar and Hello A2A on macOS

*January 1, 2027 · Rig notes and proposed experiments*

## Play with the guide today

Practice Studio can send the guide straight to BlackHole. Ladiocast can add the guitar to the same stereo pair. Hello A2A listens to that pair. The band's output goes to your headphones or speakers.

```text
Groove Lab or Real Loops ── Studio A2A send ──┐
                                             ├─ BlackHole 2ch ── Hello A2A ── listening device
Guitar ── FM9 USB ── Ladiocast Main ──────────┘

Guide ── Studio room monitor ── listening device (optional)
```

**With the FM9 disconnected**, turn off Main for the MacBook microphone in Ladiocast or quit Ladiocast. The screenshot showed that mic active on Input 1, with channel 1 on both sides. Select BlackHole 2ch as Studio’s send and Hello A2A’s input at 48 kHz stereo. Keep the A2A output off BlackHole. Open [Groove Lab](README.md) with ⌘6, press **Play in Studio**, then **Mute room**. The A2A input meter should still move. Stop the guide and check that the meter falls quiet.

**With the FM9 connected**, select the intended FM9 recording pair in Ladiocast and route it to Main → BlackHole 2ch. The screenshot leaves the usual guitar pair unknown. The [FM9 USB recording table](https://www.fractalaudio.com/downloads/manuals/FM9/FM9-Owners-Manual.pdf#page=30) lists 1/2 for Out 1, 3/4 for Out 2 and 5/6 for the instrument DI. Verify by playing with the guide stopped. Check guitar alone, guide alone and both together at the A2A input. Keep only one feed per source and leave peak headroom.

**Avoid feedback.** Keep BlackHole out of Ladiocast’s inputs while Main feeds that same BlackHole device. Keep the generated band out of the guitar return. If muting the room also silences the A2A meter, trace the two sends before judging the music.

The saved Studio settings at inspection were BlackHole 2ch at +6 dB and the FM9 room monitor at −2 dB, unmuted. These are fader settings. The +6 dB **guitar over bed** candidate in [research log §08](../../../RESEARCH_LOG.md) compares measured source levels at the model input. Raising Studio’s send boosts the guide and moves that ratio in the opposite direction.

## What Ladiocast exposes

The installed `/Applications/Ladiocast.app/Contents/Resources/Ladiocast.sdef` and its Mixer and AppleScript help describe four input faders and four output faders (0–1), plus input gain (integer 0–9 in 6 dB steps). A zero fader silences that strip. Its previous value is needed to restore the mix. The interface omits device selection, channel mapping, Main/Aux assignments and signal meters. Saved configuration files contain streamer settings and omit the mixer.

These [AppleScript](https://apps.apple.com/us/app/ladiocast/id411213048?mt=12) queries use [osascript](https://developer.apple.com/library/archive/documentation/OpenSource/Conceptual/ShellScripting/AdvancedTechniques/AdvancedTechniques.html). They read fader positions and gain settings. No live commands were run during this review.

```sh
osascript -e 'tell application "Ladiocast" to get level of every audio input of mixer'
osascript -e 'tell application "Ladiocast" to get gain of every audio input of mixer'
osascript -e 'tell application "Ladiocast" to get level of every audio output of mixer'
```

A Java client could call `osascript` from a worker for occasional changes. Inside `tell mixer`, the command `set level of audio input 1 to 0.0` silences Input 1 on every bus it feeds. Check the strip by hand first. After a disconnect it may contain the laptop mic. This approach cannot verify the source by reading the fader. Keep timed fades in the audio engine.

## Proposed two-source Mac mixer

**Goal.** Change how strongly the guitar and guide reach the model while the player hears a stable monitor mix. Keep BlackHole as the handoff to Hello A2A. Leave the existing Ladiocast route available for comparison.

```text
FM9 selected USB pair ── guitar trim ──────────┐
                                             ├─ stereo sum ── peak meter ── BlackHole 2ch ── A2A
Studio guide ── optional pad FX ── guide trim ─┘
             └─ independent room monitor
```

| Control | What the player hears or changes |
| --- | --- |
| Guitar and Guide | Separate model sends with mute, RMS and peak readings. Show the selected source and pair. |
| Balance | Move between two calibrated guitar/guide gain pairs with a smooth ramp. Check the combined level during the move. |
| Give me space | Hold a pedal to ease the guide down to a chosen floor. Release to restore the starting level. Try keeping the pad while thinning just the kit. |
| Room | Keep Studio’s existing guide monitor. Leave direct guitar monitoring on the FM9 to avoid doubling it. |

**First design to test.** Put the controls in Studio. It already has the guide samples and the monitor branch. Capture the selected FM9 pair through a small macOS Core Audio input component. Mix in floating point after the monitor split and before the existing soft clip and PCM conversion in `WavSectionLooperEngine.pumpOneChunk`. Apply the existing guide gain once. The current pump stops with the guide. Let the new mixer keep writing guitar frames while the guide is stopped. Mute the old Ladiocast guitar route when testing this path.

**Standalone option.** A small Swift menu bar app could take over just Ladiocast’s job. Pick the FM9 by device ID and channel pair, provide a meter, trim and mute, and send the guitar to BlackHole. Studio keeps its current guide output and could control the helper over a local connection. This version needs no second virtual device. A standalone mixer that owns both faders and measures the sum needs a separate guide input, such as a dedicated virtual device or a direct stream from Studio. Feeding both sources to BlackHole first loses that separation.

**Technical check.** Verify input permission, device identity and channel mapping. Keep the guitar silent on disconnect and show the missing device. Never silently select the built-in mic. Treat the FM9 and BlackHole as separate clocks. Use a bounded buffer, measure drift and monitor underflows. Compare capture latency and drift against the current route during ten minutes of playing. Check that room mute leaves the sum unchanged and that a stopped guide leaves the guitar audible to A2A. See [Apple’s Core Audio input and channel mapping notes](https://developer.apple.com/library/archive/technotes/tn2091/).

## Try effects before building them

**FM9 audition, unverified on hardware.** Use a copy of a preset. Start with **Pad only** so effects on Studio’s stereo output process only the harmony. Keep the guitar on its own path. Choose one feed into the FM9.

- **USB** — Route the guide to FM9 playback 7/8 → IN USB → tremolo → Out 2. Studio currently selects a stereo device. Ladiocast exposes channel selection on inputs. Neither provides a verified direct send to playback 7/8. A [REAPER hardware send](https://dlz.reaper.fm/userguide/ReaperUserGuide734e.pdf#page=46) can select the pair if available. If BlackHole carries the dry guide into REAPER, take A2A input from the FM9’s mixed Out 2 on USB 3/4 and disable Ladiocast’s BlackHole send for this test. Keep the REAPER track’s master send off.
- **Analog** — With a 3.5 mm stereo to dual ¼-inch cable, direct Studio’s guide to the Mac headphone jack → FM9 analog Input 2 L/R → tremolo → Out 2. Start low. Select the processed return on USB 3/4 in Ladiocast and send it to BlackHole with the guitar. If Out 2 already contains guitar, use that mix alone. Keep the band output off the headphone jack.

Compare bypass and active effects through the same route. Mute the FM9 guide branch with the guitar silent and confirm the A2A input falls quiet. This detects a duplicate dry guide. Match levels and check timing before attributing a change to the effect. Restore Studio’s direct BlackHole send and the original guitar route afterward. See the [FM9 digital input guide](https://www.fractalaudio.com/downloads/manuals/FM9/FM9-Owners-Manual.pdf#page=122).

**Java candidate.** [GrooveEngine](src/main/java/com/mrt3/guide/GrooveEngine.java) plays prepared FluidSynth buffers. Process the pad before adding drums. Drive tremolo depth, phase and subdivision from [TempoClock](src/main/java/com/mrt3/guide/TempoClock.java). Try a 16-step envelope for volume or cutoff later. The sibling `javabot-jamhunter` package `com.javabot.jamhunter.band.fx` includes `Biquad`, `Saturator`, `TempoDelay` and `FxChain`. A sweep must preserve filter state and a walking tempo needs an adjustable delay time. Both are fixed at construction today.

The [listening plan](../../../RESEARCH_LOG.md#guide-mix) covers pedal timing, effects, control takes and what to log.
