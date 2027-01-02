package com.mrt3.guide;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.Objects;

/** The render thread owns every sample cursor. The UI only publishes immutable requests. */
public final class GrooveEngine {
    private static final int RATE = GuideMixer.RATE;
    private static final int TAIL = RATE * 2 / 5;
    private static final int VOICES = 8; // 400 ms of decay at a minimum spacing of 55 ms
    private final short[][] kit;
    private final int[] offset = new int[3 * VOICES];
    private final double[] velocity = new double[3 * VOICES];
    private final int[] head = new int[3];
    private final TempoClock clock;
    private final Automation position = new Automation(0);
    private final Automation send = new Automation(1);
    private int sample, nextStep;
    private double nextBeat, swing, color, pad, drums;
    private int lastStep = -1;

    public record Levels(double pad, double drums, double density) {
        public Levels {
            checkUnit(pad);
            checkUnit(drums);
            checkUnit(density);
        }
    }

    private static void checkUnit(double value) {
        if (!(value >= 0 && value <= 1)) throw new IllegalArgumentException("Expected [0,1]");
    }

    private record TempoRequest(double target, int pace) {}
    private record Move(double target, int bars) {
        Move {
            checkUnit(target);
            if (bars < -1 || bars > 64) throw new IllegalArgumentException("Invalid duration");
        }
    }
    private volatile TempoRequest tempoRequest;
    private TempoRequest currentTempo;
    private volatile GroovePath path = new GroovePath(GroovePath.TIGHT, GroovePath.HALF);
    private volatile Levels levels = new Levels(1, .68, 1);
    // Published once per audio block for the meter.
    private volatile double beat, bpm, targetBpm, amount, intensity = 1;
    private volatile int step;
    private volatile boolean moving, queued;

    public static GrooveEngine load(Path directory, double bpm) throws Exception {
        String[] names = {"common", "am7", "d9", "hat", "snare", "kick"};
        short[][] kit = new short[names.length][];
        for (int i = 0; i < names.length; i++) {
            kit[i] = GuideMixer.read(directory.resolve(names[i] + ".wav"));
        }
        return new GrooveEngine(kit, bpm);
    }

    GrooveEngine(short[][] kit, double bpm) {
        if (kit.length != 6) throw new IllegalArgumentException("Expected six voices");
        for (short[] row : kit) {
            if (row.length != 4 * RATE * 2) throw new IllegalArgumentException("Unaligned voice");
        }
        this.kit = kit;
        this.bpm = this.targetBpm = bpm;
        clock = new TempoClock(bpm);
    }

    public void setPath(GroovePath path) { this.path = Objects.requireNonNull(path); }
    public void setLevels(Levels levels) { this.levels = Objects.requireNonNull(levels); }
    public void setPosition(double x) { position.request = new Move(x, 0); }
    public void travel(double x, int bars) { position.request = new Move(x, bars); }
    public void hold() { position.request = new Move(0, -1); }
    public void fade(boolean audible, int bars) { send.request = new Move(audible ? 1 : 0, bars); }
    public void walk(double bpm, int barsPerBpm) {
        if (!(bpm >= 60 && bpm <= 180) || barsPerBpm < 1 || barsPerBpm > 64) {
            throw new IllegalArgumentException("Invalid tempo or pace");
        }
        tempoRequest = new TempoRequest(bpm, barsPerBpm);
    }
    public void holdTempo() { tempoRequest = new TempoRequest(0, 0); }
    public double beat() { return beat; }
    public double bpm() { return bpm; }
    public double targetBpm() { return targetBpm; }
    public double position() { return amount; }
    public double intensity() { return intensity; }
    public int step() { return step; }
    public boolean moving() { return moving; }
    public boolean queued() { return queued; }

    /** Host transport only, serialized with rendering. Preserve edits and in-flight moves. */
    public void rewind() {
        // Pending moves start on this downbeat. Active ones keep their elapsed time.
        position.start = Math.min(0, position.start - clock.beat());
        send.start = Math.min(0, send.start - clock.beat());
        clock.rewind();
        Arrays.fill(velocity, 0);
        Arrays.fill(head, 0);
        sample = nextStep = step = 0;
        lastStep = -1;
        beat = nextBeat = color = pad = drums = 0;
        queued = false;
    }

    private static final class Automation {
        volatile Move request;
        Move accepted;
        double from, to, start, duration;
        Automation(double x) { from = to = x; }

        void accept(double beat) {
            Move move = request;
            if (move == accepted) return;
            accepted = move;
            from = at(beat);
            to = move.bars == -1 ? from : move.target;
            duration = Math.max(0, move.bars * 4);
            start = duration == 0 ? beat : Math.ceil(beat / 4) * 4;
        }

        double at(double beat) {
            if (beat < start) return from;
            if (beat >= start + duration) return to;
            return from + (to - from) * GuideMixer.ease((beat - start) / duration);
        }
    }

    private void trigger(GroovePath route, double density) {
        double t = position.at(nextBeat);
        int cell = nextStep % 16;
        lastStep = cell;
        // One warp per quarter. Edits can never cause a second trigger or move a downbeat.
        if (cell % 4 == 0) swing = route.swing(t);
        for (int lane = 0; lane < 3; lane++) {
            double gain = route.gain(lane, cell, t, density);
            if (gain == 0) continue;
            int slot = lane * VOICES + head[lane];
            offset[slot] = 0;
            velocity[slot] = gain;
            head[lane] = (head[lane] + 1) % VOICES;
        }
        nextStep++;
        nextBeat = nextStep / 4 + switch (nextStep % 4) {
            case 1 -> swing / 2;
            case 2 -> swing;
            case 3 -> (1 + swing) / 2;
            default -> 0.0;
        };
    }

    private static double slew(double x, double target) {
        return x + Math.clamp(target - x, -1.0 / 1200, 1.0 / 1200);
    }

    /** Interleaved stereo PCM16. No JFugue parsing, allocation or device operations in this loop. */
    public int fill(byte[] out, int count, boolean stopping) {
        if (count < 0 || count > out.length / 4) throw new IllegalArgumentException("Short buffer");
        return render(out, null, null, null, null, null, count, stopping);
    }

    /** Dry 48 kHz interleaved stereo for a host that owns its output and monitor buses. */
    public void renderStereo(float[] stereo, int count) {
        if (count < 0 || count > stereo.length / 2) throw new IllegalArgumentException("Short buffer");
        render(null, stereo, null, null, null, null, count, false);
    }

    /**
     * Single-pass unclipped 48 kHz interleaved float32 stem render (Pad vs. Drums) sharing one
     * {@link TempoClock}, swing grid, and sample cursor with full floating-point headroom.
     */
    public void renderStems(float[] padStereo, float[] drumStereo, int count) {
        if (count < 0 || padStereo == null || drumStereo == null
                || count > padStereo.length / 2 || count > drumStereo.length / 2) {
            throw new IllegalArgumentException("Short stem buffer");
        }
        render(null, null, padStereo, drumStereo, null, null, count, false);
    }

    /**
     * Single-pass unclipped 48 kHz interleaved float32 4-lane render (Pad, Hat, Snare, Kick) sharing
     * one {@link TempoClock}, swing grid, and sample cursor for per-piece percussion bus routing.
     */
    public void renderLanes(float[] padStereo, float[] hatStereo, float[] snareStereo, float[] kickStereo, int count) {
        if (count < 0 || padStereo == null || hatStereo == null || snareStereo == null || kickStereo == null
                || count > padStereo.length / 2 || count > hatStereo.length / 2
                || count > snareStereo.length / 2 || count > kickStereo.length / 2) {
            throw new IllegalArgumentException("Short lane buffer");
        }
        render(null, null, padStereo, hatStereo, snareStereo, kickStereo, count, false);
    }

    private int render(
            byte[] out,
            float[] stereo,
            float[] padOut,
            float[] drumOrHatOut,
            float[] snareOut,
            float[] kickOut,
            int count,
            boolean stopping
    ) {
        final boolean splitFourLanes = snareOut != null && kickOut != null;
        final boolean splitStems = padOut != null && drumOrHatOut != null;
        final float invScale = 1.0f / 32768.0f;

        TempoRequest request = tempoRequest;
        if (request != currentTempo) {
            currentTempo = request;
            if (request.pace == 0) clock.hold();
            else clock.walk(request.target, request.pace);
        }
        position.accept(clock.beat());
        send.accept(clock.beat());
        var route = path;
        var faders = levels;
        int clips = 0;
        for (int i = 0; i < count; i++) {
            double now = clock.beat();
            if (now >= nextBeat) trigger(route, faders.density);
            color = slew(color, ((long) now / 8) % 2);
            pad = slew(pad, stopping ? 0 : faders.pad);
            drums = slew(drums, stopping ? 0 : faders.drums * send.at(now));
            double hatL = 0, hatR = 0, snrL = 0, snrR = 0, kckL = 0, kckR = 0;
            for (int v = 0; v < velocity.length; v++) {
                double gain = velocity[v];
                if (gain == 0) continue;
                int ix = offset[v];
                int lane = v / VOICES;
                short[] hit = kit[3 + lane];
                double hL = gain * hit[ix];
                double hR = gain * hit[ix + 1];
                if (lane == 0) {
                    hatL += hL;
                    hatR += hR;
                } else if (lane == 1) {
                    snrL += hL;
                    snrR += hR;
                } else {
                    kckL += hL;
                    kckR += hR;
                }
                offset[v] += 2;
                if (offset[v] >= 2 * TAIL) velocity[v] = 0;
            }
            double left = hatL + snrL + kckL;
            double right = hatR + snrR + kckR;

            for (int ch = 0; ch < 2; ch++) {
                int k = sample * 2 + ch;
                double harmony = kit[0][k] + (1 - color) * kit[1][k] + color * kit[2][k];
                if (splitFourLanes) {
                    int outIdx = i * 2 + ch;
                    padOut[outIdx] = (float) (harmony * pad) * invScale;
                    drumOrHatOut[outIdx] = (float) (drums * (ch == 0 ? hatL : hatR)) * invScale;
                    snareOut[outIdx] = (float) (drums * (ch == 0 ? snrL : snrR)) * invScale;
                    kickOut[outIdx] = (float) (drums * (ch == 0 ? kckL : kckR)) * invScale;
                } else if (splitStems) {
                    int outIdx = i * 2 + ch;
                    padOut[outIdx] = (float) (harmony * pad) * invScale;
                    drumOrHatOut[outIdx] = (float) (drums * (ch == 0 ? left : right)) * invScale;
                }
                if (stereo != null || out != null) {
                    int s = (int) Math.round(harmony * pad + drums * (ch == 0 ? left : right));
                    if (s < -32768 || s > 32767) {
                        clips++;
                        s = Math.clamp(s, -32768, 32767);
                    }
                    if (stereo != null) {
                        stereo[i * 2 + ch] = s / 32768f;
                    } else {
                        int at = i * 4 + ch * 2;
                        out[at] = (byte) s;
                        out[at + 1] = (byte) (s >> 8);
                    }
                }
            }
            if (++sample == RATE * 4) sample = 0;
            clock.tick();
        }
        double end = clock.beat();
        beat = end;
        bpm = clock.bpm();
        targetBpm = clock.target();
        amount = position.at(end);
        intensity = send.at(end);
        step = lastStep;
        queued = end < position.start;
        moving = end < position.start + position.duration;
        return clips;
    }
}
