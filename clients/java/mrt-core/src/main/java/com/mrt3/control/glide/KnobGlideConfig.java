package com.mrt3.control.glide;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;

/**
 * Immutable configuration for {@link KnobGlideEngine}.
 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record KnobGlideConfig(
        LfoShape shape,
        double periodSec,
        double minUpdateSec,
        double minPos,
        double maxPos,
        boolean switchRoles,
        long randomSeed,
        boolean smoothTransitions,
        double transitionSec) {

    @JsonCreator
    public static KnobGlideConfig fromJson(
            @JsonProperty("shape") LfoShape shape,
            @JsonProperty("periodSec") Double periodSec,
            @JsonProperty("minUpdateSec") Double minUpdateSec,
            @JsonProperty("minPos") Double minPos,
            @JsonProperty("maxPos") Double maxPos,
            @JsonProperty("switchRoles") Boolean switchRoles,
            @JsonProperty("randomSeed") Long randomSeed,
            @JsonProperty("smoothTransitions") Boolean smoothTransitions,
            @JsonProperty("transitionSec") Double transitionSec) {
        return new KnobGlideConfig(
                shape == null ? DEFAULT.shape() : shape,
                periodSec == null ? DEFAULT.periodSec() : periodSec,
                minUpdateSec == null ? DEFAULT.minUpdateSec() : minUpdateSec,
                minPos == null ? DEFAULT.minPos() : minPos,
                maxPos == null ? DEFAULT.maxPos() : maxPos,
                switchRoles == null ? DEFAULT.switchRoles() : switchRoles,
                randomSeed == null ? DEFAULT.randomSeed() : randomSeed,
                smoothTransitions == null ? DEFAULT.smoothTransitions() : smoothTransitions,
                transitionSec == null ? DEFAULT.transitionSec() : transitionSec);
    }

    public static final double DEFAULT_TRANSITION_SEC = 6.0;

    /**
     * Default polymetric period of {@code 75 s} (intentionally offset from
     * {@link GlideConfig#DEFAULT}'s {@code 120 s} prompt-ladder arc),
     * {@code 0.35 s} (~3 Hz) quantized dispatch throttle, and smooth mode
     * transitions ON ({@value #DEFAULT_TRANSITION_SEC} s).
     */
    public static final KnobGlideConfig DEFAULT = new KnobGlideConfig(
            LfoShape.TYPE2_WANDER,
            75.0,
            0.35,
            0.0,
            1.0,
            true,
            1337L,
            true,
            DEFAULT_TRANSITION_SEC);

    /** Backward-compatible constructor defaulting to smooth transitions ON ({@value #DEFAULT_TRANSITION_SEC} s). */
    public KnobGlideConfig(
            LfoShape shape,
            double periodSec,
            double minUpdateSec,
            double minPos,
            double maxPos,
            boolean switchRoles,
            long randomSeed) {
        this(shape, periodSec, minUpdateSec, minPos, maxPos, switchRoles, randomSeed,
                true, DEFAULT_TRANSITION_SEC);
    }

    public KnobGlideConfig {
        shape = shape == null ? LfoShape.TYPE2_WANDER : shape;
        periodSec = Math.max(5.0, Math.min(600.0, periodSec));
        minUpdateSec = Math.max(0.10, Math.min(10.0, minUpdateSec));
        minPos = Math.max(0.0, Math.min(1.0, minPos));
        maxPos = Math.max(minPos, Math.min(1.0, maxPos));
        transitionSec = Double.isFinite(transitionSec)
                ? Math.max(0.5, Math.min(30.0, transitionSec))
                : DEFAULT_TRANSITION_SEC;
    }

    public KnobGlideConfig withShape(LfoShape next) {
        return new KnobGlideConfig(next, periodSec, minUpdateSec, minPos, maxPos,
                switchRoles, randomSeed, smoothTransitions, transitionSec);
    }

    public KnobGlideConfig withPeriodSec(double next) {
        return new KnobGlideConfig(shape, next, minUpdateSec, minPos, maxPos,
                switchRoles, randomSeed, smoothTransitions, transitionSec);
    }

    public KnobGlideConfig withMinUpdateSec(double next) {
        return new KnobGlideConfig(shape, periodSec, next, minPos, maxPos,
                switchRoles, randomSeed, smoothTransitions, transitionSec);
    }

    public KnobGlideConfig withBounds(double nextMin, double nextMax) {
        double lo = Math.max(0.0, Math.min(1.0, Math.min(nextMin, nextMax)));
        double hi = Math.max(lo, Math.min(1.0, Math.max(nextMin, nextMax)));
        return new KnobGlideConfig(shape, periodSec, minUpdateSec, lo, hi,
                switchRoles, randomSeed, smoothTransitions, transitionSec);
    }

    public KnobGlideConfig withSwitchRoles(boolean next) {
        return new KnobGlideConfig(shape, periodSec, minUpdateSec, minPos, maxPos,
                next, randomSeed, smoothTransitions, transitionSec);
    }

    public KnobGlideConfig withSmoothTransitions(boolean next) {
        return new KnobGlideConfig(shape, periodSec, minUpdateSec, minPos, maxPos,
                switchRoles, randomSeed, next, transitionSec);
    }

    public KnobGlideConfig withTransitionSec(double next) {
        return new KnobGlideConfig(shape, periodSec, minUpdateSec, minPos, maxPos,
                switchRoles, randomSeed, smoothTransitions, next);
    }
}
