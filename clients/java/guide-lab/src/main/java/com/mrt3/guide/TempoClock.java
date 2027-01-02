package com.mrt3.guide;

/** A beat clock independent of the pitch and playback rate of the SoundFont samples. */
public final class TempoClock {
    private static final double FRAMES_PER_MIN = 60.0 * GuideMixer.RATE;
    private double beat, compensation, bpm, target, slope, origin, initial;
    private double increment;

    public TempoClock(double bpm) {
        check(bpm);
        this.bpm = bpm;
        hold();
    }

    private static void check(double bpm) {
        if (!(bpm >= 60 && bpm <= 180)) throw new IllegalArgumentException("Expected 60–180 BPM");
    }

    public double beat() { return beat; }
    public double bpm() { return bpm; }
    public double target() { return target; }

    /** Return to beat one, preserving the current tempo and the slope of a walk. */
    void rewind() {
        beat = compensation = origin = 0;
        initial = bpm;
    }

    public void hold() {
        target = bpm;
        slope = 0;
        increment = bpm / FRAMES_PER_MIN;
    }

    /** Linear in musical time. A new destination always starts at the current fractional BPM. */
    public void walk(double destination, int barsPerBpm) {
        check(destination);
        if (barsPerBpm < 1 || barsPerBpm > 64) throw new IllegalArgumentException("Invalid pace");
        if (destination == bpm) {
            hold();
            return;
        }
        origin = beat;
        initial = bpm;
        target = destination;
        slope = Math.copySign(1.0 / (4 * barsPerBpm), target - bpm);
        // Exact per-sample integral of dBeat/dFrame = (initial + slope * deltaBeat) / (60 * rate).
        increment = Math.expm1(slope / FRAMES_PER_MIN) / slope;
    }

    public void tick() {
        // Compensated addition prevents small timing errors accumulating over a long vamp.
        double delta = (slope == 0 ? increment : bpm * increment) - compensation;
        double next = beat + delta;
        compensation = (next - beat) - delta;
        beat = next;
        if (slope != 0) {
            bpm = initial + (beat - origin) * slope;
            if ((bpm - target) * slope >= 0) {
                bpm = target;
                hold();
            }
        }
    }
}
