# Standalone Mac mixer for guitar and Groove Lab

January 1, 2027 · New project brief for Daniel · Hardware tests pending

## Paste into a fresh session

> Build a standalone macOS mixer in its own workspace. Use `/Users/farles/git/jam-mixer` as the proposed project directory. Read `/Users/farles/git/mrt3-goose/HANDOFF_MAC_MIXER.md` for the brief. Start implementing milestone 1 now, including the working UI, audio engine, automated tests and local launch instructions. The FM9 is disconnected. Use the local WAVs and simulated inputs so we can exercise both strips today. Keep the other projects read-only. Leave system audio defaults, existing routes and drivers alone. Show what you built, what you verified, and which listening or hardware checks remain.

## What Daniel wants to play

Daniel plays guitar through a Fractal FM9. Practice Studio’s Groove Lab generates a guide with harmony and optional rhythm. Hello A2A takes stereo audio as input and generates a band. The mixer should let Daniel decide how much guitar and guide the band hears while his own listening mix stays steady.

The first useful gesture is **Give me space**. Hold a button to ease the guide down while the guitar stays present. Release to recover the previous blend smoothly. Can Daniel pull the band toward his phrasing, then bring back the harmonic support without a jarring jump?

This is an independent Mac app. Start with SwiftUI and Core Audio on Apple Silicon. A small resizable window is enough. Keep the mix engine testable without a window or attached hardware. Practice Studio, Ladiocast and model training are outside the first build.

## Understand the signal path first

Today Studio can send its guide to BlackHole 2ch and Ladiocast can add the FM9 to that same device. Hello A2A listens there. The last screenshot showed Ladiocast sending the laptop mic to BlackHole while the FM9 was unplugged. The usual guitar channel pair is unknown.

**Both faders need separate sources.** Once guitar and guide reach the same stereo pair, the mixer cannot independently trim or meter them. Keep BlackHole 2ch as the final destination. Never feed it back into a mixer that writes to it.

```text
FM9 recording pair or test file ── Guitar trim / mute ──┐
                                                      ├── Master ── BlackHole 2ch ── Hello A2A
Isolated guide or local WAV ────── Guide trim / mute ───┘                                 │
                                                                                         ▼
Guitar direct monitor + optional Studio room guide ────────────────────────────── headphones
```

Keep A2A playback out of the model input. Leave direct guitar monitoring on the FM9. Studio can own room monitoring when it supplies the guide. Start with the app’s own monitoring off. Each source should reach each destination once.

## Milestone 1 · A mixer we can use today

1. **Give each strip a file source.** Accept independently selected 48 kHz stereo PCM WAVs, with play, stop and loop. Decode outside the audio callback. Make an empty or stopped strip silent while the other continues. Start with output disarmed. Allow explicit selection of BlackHole 2ch. Keep an offline test path when no output is available.
2. **Show the whole mix at a glance.** Guitar and Guide each get a source label, dB trim, mute, RMS and peak meters. Show master trim, stereo peaks, a latched overload indicator and a large mute. Measure the sum before any clipping protection. Smooth gain changes over samples. Leave headroom and preserve dynamics.
3. **Implement Give me space.** Apply a temporary gain offset to Guide. Try −12 dB over 500 ms and a one-second release as editable starting values. Releasing midway should reverse from the current gain. Keep the underlying fader and mute intact. Clear a held gesture on focus loss. Start with seconds until a beat clock is available.
4. **Deliver a runnable app.** Include build, launch and test commands, a short routing checklist and a screenshot if possible. Keep local recordings and render files out of version control. Do not require Studio, an FM9, a second virtual device or a running model to run tests.

### Fixtures and proof

The local directory `/Users/farles/git/mrt3-goose/data/eval/elevated_poc/jfugue_walk_v1/` contains `pad.wav`, `half.wav`, `stay.wav`, `step.wav` and `morph.wav`. Their headers indicate 48 kHz stereo 16-bit PCM. Try `pad.wav` on Guide and `half.wav` on Guitar as a routing stand-in. Both are guide renders. A real guitar response test needs a DI or the FM9.

| Check | Passing result |
| --- | --- |
| Deterministic left-only and right-only test buffers | Known per-channel sums, gains and peak flags match across different callback sizes. |
| Mute, stop or restart either source | The other source continues at the same gain and sample position. Both muted yields silence after ramps. |
| Press, release early, press again, lose focus | Guide ramps continuously back to its saved level. Guitar is unchanged. A muted guide stays muted. |
| Missing or invalid device or file | Clear status, silent affected path, no automatic microphone or speaker substitution. |
| Optional A2A check | With Ladiocast Main and Studio’s direct send off, check each strip alone, both, then neither on the A2A **input** meter. The band may continue after input falls quiet. |

## Milestone 2 · Live guitar

Add a Core Audio input with explicit permission, device UID, visible recording channel pair and per-channel meters. Confirm the selected pair by playing with Guide stopped. The [FM9 USB table](https://www.fractalaudio.com/downloads/manuals/FM9/FM9-Owners-Manual.pdf#page=30) lists 1/2 for Out 1, 3/4 for Out 2 and 5/6 for instrument DI. On unplug, silence that strip, show the missing device and keep the guide running. Require a deliberate choice before enabling a different input.

Drive the mix from the output clock. Separate devices can drift at nominal 48 kHz. Use a bounded preallocated input buffer, track fill and underruns/overruns, and test drift compensation. Keep allocation, locks, file access, logging and UI work out of audio callbacks. See [Apple’s AUHAL notes](https://developer.apple.com/library/archive/technotes/tn2091/) and [clock guidance](https://support.apple.com/en-us/102171).

Compare ten minutes of playing against Ladiocast, one route at a time. Record latency, buffer drift, glitches and reconnect behavior. Check that room mute leaves the model send intact. For a quick live Groove Lab test, the app can send guitar alone while Studio still sends guide directly to BlackHole. In that setup the app sees only guitar. Its master meter and mute cover only its contribution.

## Milestone 3 · Give the mixer the live guide

Choose one isolated feed. A dedicated second virtual device could carry Studio’s stereo guide after verifying Java Sound support. Only BlackHole 2ch was confirmed installed. Alternatively, add a local stereo PCM stream from Studio in a separate integration task. A control API alone carries no audio. Once the mixer owns the guide, disable Studio’s direct BlackHole send and keep its room monitor independent.

Then consider pedal control, saved blends, beat-synced ramps, and recording aligned stems plus the stereo sum. A kit-only fade needs separate kit audio or an upstream Groove Lab control. For experiments, compare equal levels with guitar **6 dB above the guide** using isolated RMS measurements. Studio’s saved +6 dB guide trim moves the balance the other way. Treat the ratio as a listening hypothesis.

For context see the [rig notes](clients/java/guide-lab/ROUTING.md) and [listening plan](RESEARCH_LOG.md#guide-mix). This standalone brief supersedes the earlier suggestion to embed the mixer in Studio for the first prototype.
