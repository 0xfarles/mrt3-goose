package com.mrt3.control.glide;

/**
 * Dynamic arc shapes for {@link GlideEngine}. All shapes map elapsed seconds
 * and a cycle period to a normalized trajectory in {@code [0, 1]}.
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

    /**
     * Pure mathematical evaluation of the normalized waveform at {@code elapsedSec}
     * for {@code periodSec}. ({@link #RANDOM_WALK} is stateful and evaluated inside
     * {@link GlideEngine}.)
     */
    public double evaluate(double elapsedSec, double periodSec) {
        double p = Math.max(1.0, periodSec);
        double phase = (elapsedSec / p) % 1.0;
        if (phase < 0.0) {
            phase += 1.0;
        }
        return switch (this) {
            case RAMP_UP -> clamp01(elapsedSec / p);
            case RAMP_DOWN -> clamp01(1.0 - (elapsedSec / p));
            case TRIANGLE -> phase < 0.5 ? (2.0 * phase) : (2.0 * (1.0 - phase));
            case SINE -> 0.5 - 0.5 * Math.cos(2.0 * Math.PI * phase);
            case TYPE2_WANDER -> {
                // Three incommensurate harmonics create a breathing, organic jam arc
                // that avoids sounding like a rigid metronomic synth LFO.
                double w = 2.0 * Math.PI * (elapsedSec / p);
                double raw = 0.50 * Math.sin(w - Math.PI / 2.0)
                        + 0.32 * Math.sin(0.37 * w + 0.8)
                        + 0.18 * Math.sin(0.19 * w + 2.1);
                yield clamp01(0.5 + 0.5 * raw);
            }
            case RANDOM_WALK -> 0.5;
        };
    }

    private static double clamp01(double v) {
        return Math.max(0.0, Math.min(1.0, v));
    }

    @Override
    public String toString() {
        return label;
    }
}
