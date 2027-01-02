# Guide Lab

## Play in Practice Studio

See [Groove Lab, guitar and Hello A2A on macOS](ROUTING.md) for a guide-only check, the Ladiocast and BlackHole setup, optional FM9 effects routing and a proposed two-source mixer.

Open **Groove Lab** (⌘6) in the updated Studio. To start there from the `mrt3-goose` root, run the sibling launcher.

```sh
../practice-studio/scripts/run-studio.sh --tab groove
```

1. Check the displayed A2A send device and level. **Play in Studio** takes over from ChordPulse or the current file loop. It starts at 120 BPM with two bars of Am7 and two of D9. Opening the tab alone leaves playback unchanged.
2. Use **Mute room** to hear the band's answer without the guide coming through the monitor. The guide still reaches the send. **Performance** (⌘1) has the device and gain controls. Switching tabs keeps the guide playing.
3. With the same prompt and Coherence, play eight bars of Tight, press **To B** with four bars selected and let Half-time settle. Press **Fade out** to remove the drums over two bars. Change your guitar phrase while the pad continues. Does the new pocket last and does the band answer?
4. Try **Walk** on its own. The live guide supplies the beat clock for Studio's chords and tempo display. File stretching and automatic tempo modes resume when you load a file loop. **Stop** pauses the guide. **Restart** returns to Am7 and preserves edits, current tempo and the progress of active moves.

Studio renders both buses in Java using six local 48 kHz stereo buffers in `data/eval/jfugue/groove_v1`. The kit path is relative to Studio's configured MRT3 repo. The editor is session-only. A Studio profile saved while playing the live guide uses the ChordPulse arrangement on restore. For a simulator with no real audio or Roulette sends, use `../practice-studio/scripts/run-fake.sh --tab groove`.

After a change to the Java editor, refresh Studio's local Maven dependency with the following command from this repo, then restart Studio. On a fresh checkout use Studio's `scripts/install-upstreams.sh` and the kit build command below.

```sh
mvn -B -ntp -f clients/java/guide-lab/pom.xml install
```

## Choose a groove and a path

Both menus offer the same [16 editable presets](src/main/java/com/mrt3/guide/GroovePreset.java). While you’re at A, pick the next groove in B, select a **Path** and press **To B**. When you arrive, you can set a new A without interrupting B. Changing an audible pattern or switching paths mid-move can change the next hit immediately. The pad, tempo, drum gain, density and audio prompt stay under separate control.

| Path from A to B | What to listen for |
| --- | --- |
| Staggered | Individual hits enter and leave in stages. Offbeats tend to change early. |
| Crossfade | All changing hits fade together. Shared hits play once. |
| Hats first | Hats lead, the snare follows, then the kick moves. |
| Snare first | Shift the backbeat while the old kick still holds the groove. |
| Kick first | The low end leads, then the snare, then the hats. |
| Strip back | Only shared steps survive at halfway. Use **Hold** to explore that pocket. With no common hits, the pad plays alone. |

**To A** retraces the path in reverse. All parts share the same changing swing grid. Try **Straight hats → Swung hats** to isolate timing. The six paths sound the same for this pair because the hit locations and accents match. To compare paths, try **Tight → Sparse half-time** with **Snare first** and **Strip back**. Both stay straight. Keep the duration and prompt fixed.

## Standalone Groove walk

Launch the editable sequencer from the repo root. It requires Maven, Java 21 or newer and the project's Python environment.

```sh
.venv/bin/python -m scripts.groove_lab play
```

Choose an output and press **Play**. The first pattern starts with a tight backbeat. Click **To B** to start a four-bar move toward swung half-time at the next downbeat. Click **Hold** to let the intermediate pattern repeat. The loop follows Am7 and D9 for two bars each. This window plays guide audio. You can use the output selector to send it to a configured virtual bus. It does not start Hello A2A, mix the guitar or follow Studio’s transport.

| Control | What changes |
| --- | --- |
| Pattern A and B | Click each step to cycle rest → light → accent. Right-click clears it. Change hats, snare and kick independently. Each endpoint has a swing setting. |
| To A / To B | Schedule a 1–64 bar move from the current position. The manual slider overrides the journey. Shared notes fire once. |
| Pad / Kit / Density | Set the levels separately. Lower density removes light attacks first. Fade out and Bring back move the kit level over two bars starting on the next downbeat. |
| Target / Walk | Set a destination from 60 to 180 BPM and choose 1–64 bars per BPM. Press Walk to start or redirect. Hold BPM freezes the fractional tempo while the music continues. Standalone playback also accepts `--bpm 96` to start at a different tempo. |
| Audio prompt | **Apply to Roulette** sets the duration for future smooth sends from the local Prompt Roulette process. The button sends no audio or prompt. Select **Original timing** and apply to restore the default. |

The tempo control changes the time between attacks and chord changes. The SoundFont samples keep their pitch. At 120 BPM, one BPM per 64 bars takes about two minutes. Hold BPM, Hold and Fade out operate independently. Edits last for this window. The playhead shows the rendered grid and may lead the speakers by one output buffer.

**Prompt timing.** Studio starts its configured Roulette sidecar on demand. Standalone playback expects a running sidecar on port 8766. Restart a process running older code. Settings live in that process until reset or exit, including after closing Guide Lab. The original six-step schedule has five one-second waits. The optional settings target the span from the first dispatch to the last. Eight seconds corresponds to four bars at a fixed 120 BPM. This timer runs in seconds independently of the tempo walk. Slow bridge calls can delay dispatch. The setting leaves active transitions, direct presets, ladder jumps and knob glides alone. A request with its own `morph_sec` takes precedence. A single usable prompt goes directly to its destination.

**Studio comparison.** In Real Loops choose Rescan and search for **JFugue • Walk to half-time**. These are five fixed 120 BPM sections. Compare Stay tight, Step, Morph, Stay half-time and Pad only. Morph moves over bars 5–8. Step and Morph both land on bar 9. The drums fade in bars 11–12. Listen for what stays in bars 13–16. Press **Play in Studio** on the Groove Lab tab to return to the live editor.

To reproduce the kit and demo on a fresh checkout, use a local General MIDI SoundFont and FluidSynth. For another kit pass a fresh `--kit` directory to all commands and a fresh `--studio-track` directory to demo. The last command runs the paired local MLX comparison with synthetic guitar throughout.

```sh
.venv/bin/python -m scripts.groove_lab build --bank "$HOME/Downloads/GeneralUser-GS/GeneralUser-GS.sf2"
.venv/bin/python -m scripts.groove_lab demo
.venv/bin/python -m scripts.probe_jfugue --groove --style 634 805 809 565
```

The reusable Java APIs are [GroovePath](src/main/java/com/mrt3/guide/GroovePath.java) for JFugue pattern compilation, [TempoClock](src/main/java/com/mrt3/guide/TempoClock.java) for musical time, [GrooveEngine](src/main/java/com/mrt3/guide/GrooveEngine.java) for sample rendering and [GroovePanel](src/main/java/com/mrt3/guide/GroovePanel.java) for Swing. The audio callback uses prepared PCM and applies pattern edits on upcoming attacks. Swing changes take effect on the next quarter.

## Pass the accent

Can a syncopated idea pass from closed hats to electric piano while the harmony keeps moving? This opt-in Java 21 module makes four guides for Practice Studio, plus a standalone Swing mixer. It runs independently of the main Maven reactor and never changes the live Hello A2A settings.

### Try the existing bank

Run from the repo root with the project Python environment, Maven and JDK 21 or newer. Maven resolves the JensPiegsa fork of JFugue 5.0.9 from JitPack on the first build.

```sh
.venv/bin/python scripts/jfugue_lab.py play
```

Choose an output and press **Play**. Start with **Pass**. Watch the two rows of accents as the volume moves from hats to piano. Try **Manual** to hold a blend or move back toward hats. Pull **Rhythmic guide** down to leave the pad alone. **Piano trim** compensates for the difference in perceived loudness between the two instruments. The window plays the guide itself. It has no guitar input or connection to Studio's transport.

For the Studio experiment, use **Real Loops → Rescan** and look for **JFugue • Pass the accent**. Play the four sections with one prompt, the same guitar phrase and the same send level. Studio uses fixed, pre-rendered sections. Moving the standalone sliders has no effect on them. Avoid sending both sources to the same bus.

| Section | What happens over eight bars |
| --- | --- |
| Pad only | Am7 → D9 twice, two bars per chord. Common tones sustain. |
| Hats | The hats rise in bar one, hold through bar four and fade over bars five and six. |
| Pass | During bars three and four the piano takes over the exact same accents. |
| Shifted reply | The piano part rotates one eighth later within the bar before swing is applied. |

The last two bars of every section contain just the pad. Listen for whether the bass moves with the chords, which rhythm survives the fade, and whether you can steer again with the guitar.

### Build a bank

Use a local General MIDI SoundFont and the FluidSynth CLI. The example path is for this Mac. Substitute your own file if needed. The default build preserves existing banks and refuses to replace a Studio bundle. Use a fresh name to try a variation.

```sh
.venv/bin/python scripts/jfugue_lab.py build --bank "$HOME/Downloads/GeneralUser-GS/GeneralUser-GS.sf2"
.venv/bin/python scripts/jfugue_lab.py build --name custom_99 --bank "$HOME/Downloads/GeneralUser-GS/GeneralUser-GS.sf2" --bpm 99 --swing 0.62 --motif X.x.x.x.X.x.x.x.
.venv/bin/python scripts/jfugue_lab.py play --name custom_99
```

The motif has 16 sixteenth-note cells. Use `X` for an accent, `x` for a light attack and `.` for a rest. Swing specifies the offbeat fraction of each quarter, from 0.5 to 2/3. Defaults are 120 BPM, 0.58 and `X..x..X...x..x..`. Change these at build time. Use `--pad-db` and `--rhythm-db` to calibrate the unmixed lanes, initially −24 and −36 dBFS RMS. These are guide levels before the mixer and Studio send.

- [AccentScore](src/main/java/com/mrt3/guide/AccentScore.java) uses JFugue Rhythm and Staccato to parse accents. Java MIDI schedules notes and tempo on a 960 PPQ grid without opening a sequencer.
- [The builder](../../../scripts/jfugue_lab.py) renders two passes of each MIDI lane offline in FluidSynth. It takes the same second pass across voices, smooths the seam, verifies levels and saves 48 kHz stereo PCM16. MIDI, WAV and score metadata live under `data/eval/jfugue/<name>/`. Studio reads `data/eval/elevated_poc/<name>/track.json` and its four WAVs.
- [GuideMixer](src/main/java/com/mrt3/guide/GuideMixer.java) renders the same gain curves for the Studio export and Java Sound. It advances one sample cursor for all parts. [GuidePanel](src/main/java/com/mrt3/guide/GuidePanel.java) publishes immutable controls to a listener. A future Studio integration can supply its own audio callback and playhead. Live MIDI regeneration and synchronization with Studio remain open.

### Reproduce the paired comparison

The [local probe](../../../scripts/probe_jfugue.py) expects the 120 BPM bank and the existing Apple Silicon MLX environment with an installed A2A export. Supply four raw style IDs. This command uses the previous suggest-and-release pilot's prompt, Cotter s0400, Coherence 100%, Input 1.2 and seeds 42 and 1337. Add `--dry-run` to check the input mixes without loading MLX. Use a fresh `--out` for a different experiment.

```sh
.venv/bin/python -m scripts.probe_jfugue --style 634 805 809 565
```

All inputs share the first eight seconds. The three rhythmic conditions share the first twelve. A synthetic lead plays until 20 seconds, when every input returns to the same pad. The probe checks encoder replay and identical output tokens through each common prefix. Each 32-second input yields 799 frames of isolated accompaniment, or 31.96 seconds. The output files, RVQ codes and run metadata go under `data/eval/jfugue_pilot/`. These timings describe the inputs. They do not calibrate live latency. A difference between outputs alone cannot establish rhythmic adoption.

## Tests

```sh
mvn -B -ntp -f clients/java/guide-lab/pom.xml test -Djava.awt.headless=true
.venv/bin/python -m pytest tests/test_jfugue_lab.py
```
