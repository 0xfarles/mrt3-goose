package com.mrt3.guide;

import com.fasterxml.jackson.databind.ObjectMapper;
import javax.sound.midi.MidiSystem;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Map;

public final class GuideLab {
    private GuideLab() {}

    /** Headless, no MIDI ports. Path is supplied as a property so spaces work in Maven. */
    public static void main(String[] args) throws Exception {
        Path dir = Path.of(System.getProperty("guide.bank"));
        switch (System.getProperty("guide.action")) {
            case "demo" -> demo(dir, Path.of(System.getProperty("guide.output")));
            case "stems" -> stems(
                    dir,
                    Path.of(System.getProperty("guide.output")),
                    Double.parseDouble(System.getProperty("guide.bpm", "120")),
                    Integer.parseInt(System.getProperty("guide.bars", "4")));
            case "groove" -> {
                var engine = GrooveEngine.load(dir, Double.parseDouble(System.getProperty("guide.bpm", "120")));
                GuideOutput.show(() -> new GroovePanel(engine));
            }
            case "kit" -> {
                Files.createDirectories(dir);
                if (MidiSystem.write(AccentScore.kit(), 1, dir.resolve("kit.mid").toFile()) <= 0) {
                    throw new IOException("Cannot write kit MIDI");
                }
            }
            case "score" -> score(dir, new AccentScore(
                    Integer.parseInt(System.getProperty("guide.bpm", "120")),
                    Double.parseDouble(System.getProperty("guide.swing", "0.58")),
                    System.getProperty("guide.motif", AccentScore.DEFAULT)));
            case "bounce" -> bounce(dir);
            case "play" -> {
                var mapper = new ObjectMapper();
                var metadata = mapper.readTree(dir.resolve("score.json").toFile());
                var mixer = GuideMixer.load(dir);
                if (mixer.frames() != metadata.path("frames").asInt()) {
                    throw new IOException("Audio and score lengths differ");
                }
                GuidePanel.showWindow(mixer, mapper.treeToValue(metadata.get("score"), AccentScore.class));
            }
            default -> throw new IllegalArgumentException("Unknown guide action");
        }
    }

    /**
     * Headless single-pass unclipped float32 stem bounce (Pad vs. Drums) using {@link GrooveEngine#renderStems}.
     * Pre-rolls 4 full bars so chord slews and bar-4 percussion decay tails wrap seamlessly across the loop seam.
     */
    static void stems(Path kit, Path directory, double bpm, int bars) throws Exception {
        if (bars < 1 || bars > 64) {
            throw new IllegalArgumentException("Expected 1..64 bars, got " + bars);
        }
        Files.createDirectories(directory);
        int framesPerBar = (int) Math.round(GuideMixer.RATE * 4.0 * 60.0 / bpm);
        int preRollBars = 4;
        int totalFrames = bars * framesPerBar;

        var band = GrooveEngine.load(kit, bpm);
        band.setPath(new GroovePath(GroovePath.TIGHT, GroovePath.HALF));
        band.setPosition(0.0);
        band.setLevels(new GrooveEngine.Levels(1.0, 1.0, 1.0));
        band.fade(true, 0);

        float[] scratchPad = new float[framesPerBar * 2];
        float[] scratchDrums = new float[framesPerBar * 2];
        for (int i = 0; i < preRollBars; i++) {
            band.renderStems(scratchPad, scratchDrums, framesPerBar);
        }

        float[] pad = new float[totalFrames * 2];
        float[] drums = new float[totalFrames * 2];
        band.renderStems(pad, drums, totalFrames);

        writeFloat32Le(directory.resolve("pad.f32"), pad);
        writeFloat32Le(directory.resolve("drums.f32"), drums);
        new ObjectMapper().writerWithDefaultPrettyPrinter().writeValue(
                directory.resolve("stems.json").toFile(),
                Map.of(
                        "bpm", bpm,
                        "bars", bars,
                        "pre_roll_bars", preRollBars,
                        "frames", totalFrames,
                        "sample_rate", GuideMixer.RATE,
                        "channels", 2,
                        "groove", "TIGHT",
                        "chord_cycle", "Am7->D9"
                ));
    }

    private static void writeFloat32Le(Path path, float[] samples) throws IOException {
        ByteBuffer buf = ByteBuffer.allocate(samples.length * 4).order(ByteOrder.LITTLE_ENDIAN);
        for (float s : samples) {
            if (!Float.isFinite(s)) {
                throw new IOException("Non-finite float32 sample while writing " + path.getFileName());
            }
            buf.putFloat(s);
        }
        Files.write(path, buf.array());
    }

    /** Sixteen bars at 120 BPM. The A→B step and the four-bar glide both land on bar 9. */
    static void demo(Path kit, Path directory) throws Exception {
        Files.createDirectories(directory);
        int frames = GuideMixer.RATE * 2;
        byte[] bar = new byte[frames * 4];
        for (var name : new String[]{"stay", "step", "morph", "half", "pad"}) {
            var band = GrooveEngine.load(kit, 120);
            band.fade(false, 0);
            if (name.equals("half")) band.setPosition(1);
            // Settle the pad with muted percussion for an entire pair of chord cycles.
            for (int i = 0; i < 8; i++) {
                if (band.fill(bar, frames, false) != 0) throw new IOException("Clipped pre-roll");
            }
            try (var out = Files.newOutputStream(directory.resolve(name + ".pcm"))) {
                for (int i = 0; i < 16; i++) {
                    if (i == 0 && !name.equals("pad")) band.fade(true, 1);
                    if (i == 4 && name.equals("morph")) band.travel(1, 4);
                    if (i == 8 && name.equals("step")) band.setPosition(1);
                    if (i == 10) band.fade(false, 2);
                    if (band.fill(bar, frames, false) != 0) throw new IOException("Clipped " + name);
                    out.write(bar);
                }
            }
        }
    }

    static void score(Path dir, AccentScore score) throws Exception {
        Files.createDirectories(dir);
        for (var lane : AccentScore.Lane.values()) {
            Path file = dir.resolve(lane.name().toLowerCase(Locale.ROOT) + ".mid");
            if (MidiSystem.write(score.sequence(lane), 1, file.toFile()) <= 0) {
                throw new IOException("Cannot write MIDI " + file);
            }
        }
        new ObjectMapper().writerWithDefaultPrettyPrinter().writeValue(dir.resolve("score.json").toFile(),
                Map.of("score", score, "hits", score.hits(), "bars", AccentScore.BARS,
                        "ppq", AccentScore.PPQ, "jfugue", "5.0.9"));
    }

    static void bounce(Path dir) throws Exception {
        byte[] block = new byte[4096];
        for (GuideMixer.Mode mode : GuideMixer.Mode.values()) {
            if (mode == GuideMixer.Mode.MANUAL) continue;
            var mixer = GuideMixer.load(dir);
            var settings = GuideMixer.Controls.full(mode);
            // Pre-roll so the loop boundary has no output-start ramp on the sustained pad.
            cycle(mixer, settings, block, java.io.OutputStream.nullOutputStream());
            Path raw = dir.resolve(mode.name().toLowerCase(Locale.ROOT) + ".pcm");
            try (var stream = Files.newOutputStream(raw)) {
                cycle(mixer, settings, block, stream);
            }
        }
    }

    private static void cycle(GuideMixer mixer, GuideMixer.Controls c, byte[] buf,
                              java.io.OutputStream stream) throws IOException {
        for (int left = mixer.frames(); left > 0; ) {
            int n = Math.min(buf.length / 4, left);
            if (mixer.fill(buf, n, c) != 0) throw new IOException("Clipped output for " + c.mode());
            stream.write(buf, 0, n * 4);
            left -= n;
        }
    }
}
