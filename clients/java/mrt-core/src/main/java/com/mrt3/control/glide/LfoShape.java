package com.mrt3.control.glide;

/**
 * Dynamic arc shapes for {@link GlideEngine}. All shapes map a continuous
 * accumulated cycle {@code phase >= 0} (or elapsed seconds + period) to a
 * normalized trajectory in {@code [0, 1]}.
 */
public enum LfoShape {

    TYPE2_WANDER("Type-II Wander"),
    SINE("Sine Swell"),
    TRIANGLE("Triangle Loop"),
    RAMP_UP("Build (Ramp Up)"),
    RAMP_DOWN("Release (Ramp Down)"),
    RANDOM_WALK("Random Walk");

    private final String label;

    LfoShape(String label) {
        this.label = label;
    }

    public String label() {
        return label;
    }

    public boolean isOneShotRamp() {
        return this == RAMP_UP || this == RAMP_DOWN;
    }

    /**
     * Pure mathematical evaluation of the normalized waveform at accumulated
     * cycle {@code phase >= 0} (where integer increments represent full cycles).
     * Evaluating from accumulated phase allows changing {@code periodSec} live
     * without discontinuous jumps.
     */
    public double evaluatePhase(double phase) {
        double p = Math.max(0.0, phase);
        double frac = p % 1.0;
        if (frac < 0.0) {
            frac += 1.0;
        }
        return switch (this) {
            case RAMP_UP -> clamp01(p);
            case RAMP_DOWN -> clamp01(1.0 - p);
            case TRIANGLE -> frac < 0.5 ? (2.0 * frac) : (2.0 * (1.0 - frac));
            case SINE -> 0.5 - 0.5 * Math.cos(2.0 * Math.PI * frac);
            case TYPE2_WANDER -> {
                // Three incommensurate harmonics create a breathing, organic jam arc
                // that evolves naturally across consecutive cycles without repeating.
                double w = 2.0 * Math.PI * p;
                double raw = 0.50 * Math.sin(w - Math.PI / 2.0)
                        + 0.32 * Math.sin(0.37 * w + 0.8)
                        + 0.18 * Math.sin(0.19 * w + 2.1);
                yield clamp01(0.5 + 0.5 * raw);
            }
            case RANDOM_WALK -> 0.5;
        };
    }

    /**
     * Convenience evaluation from {@code elapsedSec} and {@code periodSec}.
     */
    public double evaluate(double elapsedSec, double periodSec) {
        return evaluatePhase(elapsedSec / Math.max(1.0, periodSec));
    }

    private static double clamp01(double v) {
        return Math.max(0.0, Math.min(1.0, v));
    }

    @Override
    public String toString() {
        return label;
    }
}
