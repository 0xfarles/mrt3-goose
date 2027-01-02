package com.mrt3.guide;

import javax.sound.sampled.*;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.Locale;

/** Audio thread owns cursor and smoothed controls. Changes never restart the pad. */
public final class GuideMixer {
    public static final int RATE = 48000;
    public static final AudioFormat FORMAT = new AudioFormat(RATE, 16, 2, true, false);
    public enum Mode { PAD, HATS, PASS, REPLY, MANUAL }
    public record Controls(Mode mode, double pad, double rhythm, double position, double keysTrim) {
        public Controls {
            if (mode == null || !valid(pad) || !valid(rhythm) || !valid(position)
                    || !(keysTrim >= 0 && keysTrim <= 2)) {
                throw new IllegalArgumentException("Position and faders must be in [0,1], keys trim in [0,2]");
            }
        }
        private static boolean valid(double x) { return x >= 0 && x <= 1; }
        public static Controls full(Mode mode) { return new Controls(mode, 1, 1, 0, 1); }
    }

    private final short[][] bank;
    private final int frames;
    private int cursor;
    private final double[] gain = new double[4];
    private static final double STEP = 1.0 / (RATE * .025);

    public static GuideMixer load(Path dir) throws Exception {
        short[][] bank = new short[4][];
        for (var lane : AccentScore.Lane.values()) {
            Path path = dir.resolve(lane.name().toLowerCase(Locale.ROOT) + ".wav");
            bank[lane.ordinal()] = read(path);
        }
        return new GuideMixer(bank);
    }

    static short[] read(Path path) throws Exception {
        try (var stream = AudioSystem.getAudioInputStream(path.toFile())) {
            if (!stream.getFormat().matches(FORMAT)) throw new IOException("Expected stereo PCM16 48k: " + path);
            byte[] bytes = stream.readAllBytes();
            if (bytes.length % 4 != 0) throw new IOException("Short PCM frame: " + path);
            short[] pcm = new short[bytes.length / 2];
            ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(pcm);
            return pcm;
        }
    }

    GuideMixer(short[][] bank) {
        if (bank.length != 4 || bank[0].length == 0 || bank[0].length % 2 != 0) {
            throw new IllegalArgumentException("Expected four nonempty stereo lanes");
        }
        for (short[] lane : bank) {
            if (lane.length != bank[0].length) throw new IllegalArgumentException("Unaligned lane");
        }
        this.bank = bank;
        this.frames = bank[0].length / 2;
    }

    public int frames() { return frames; }
    public int cursor() { return cursor; }

    public static double ease(double x) {
        x = Math.clamp(x, 0, 1);
        return x*x*(3-2*x);
    }

    /** Bars are zero based. Ramp in, pass during bars 3–4, fade during bars 5–6.
     * For manual control there is no automatic fade or release. */
    static void targets(Controls c, double bar, double[] mix) {
        boolean manual = c.mode == Mode.MANUAL;
        double pos = switch (c.mode) {
            case PASS, REPLY -> ease((bar - 2) / 2);
            case MANUAL -> c.position;
            default -> 0;
        };
        double level = c.mode == Mode.PAD ? 0 : c.rhythm;
        if (!manual) level *= ease(bar)*ease((6-bar) / 2);
        mix[0] = c.pad;
        mix[1] = level * Math.cos(pos * Math.PI / 2);
        double keys = level * c.keysTrim * Math.sin(pos * Math.PI / 2);
        mix[2] = c.mode == Mode.REPLY ? 0 : keys;
        mix[3] = c.mode == Mode.REPLY ? keys : 0;
    }

    private final double[] target = new double[4];

    /** Fill interleaved little-endian stereo PCM. Returns number of saturated samples. */
    public int fill(byte[] dst, int count, Controls c) {
        if (count < 0 || count > dst.length / 4) throw new IllegalArgumentException("Bad buffer");
        int clips = 0;
        for (int i=0; i<count; i++) {
            targets(c, (double) cursor * AccentScore.BARS / frames, target);
            for (int lane=0; lane<4; lane++) {
                gain[lane] += Math.clamp(target[lane] - gain[lane], -STEP, STEP);
            }
            for (int ch=0; ch<2; ch++) {
                double value = 0;
                for (int lane=0; lane<4; lane++) {
                    value += gain[lane] * bank[lane][2*cursor+ch];
                }
                int sample = (int)Math.round(value);
                if (sample < -32768 || sample > 32767) {
                    clips++;
                    sample = Math.clamp(sample, -32768, 32767);
                }
                int off = i*4 + ch*2;
                dst[off] = (byte)sample;
                dst[off+1] = (byte)(sample >> 8);
            }
            if (++cursor == frames) cursor = 0;
        }
        return clips;
    }
}
