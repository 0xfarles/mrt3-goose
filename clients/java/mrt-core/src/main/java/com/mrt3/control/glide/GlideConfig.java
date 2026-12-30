package com.mrt3.control.glide;

import com.fasterxml.jackson.annotation.JsonCreator;
import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;

/**
 * Immutable configuration for {@link GlideEngine}.
 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record GlideConfig(
        LfoShape shape,
        double periodSec,
        double minDwellSec,
        double minPos,
        double maxPos,
        boolean useGlideStones,
        boolean pinRoles,
        long randomSeed,
        boolean smoothTransitions,
        double transitionSec) {

    @JsonCreator
    public static GlideConfig fromJson(
            @JsonProperty("shape") LfoShape shape,
            @JsonProperty("periodSec") Double periodSec,
            @JsonProperty("minDwellSec") Double minDwellSec,
            @JsonProperty("minPos") Double minPos,
            @JsonProperty("maxPos") Double maxPos,
            @JsonProperty("useGlideStones") Boolean useGlideStones,
            @JsonProperty("pinRoles") Boolean pinRoles,
            @JsonProperty("randomSeed") Long randomSeed,
            @JsonProperty("smoothTransitions") Boolean smoothTransitions,
            @JsonProperty("transitionSec") Double transitionSec) {
        return new GlideConfig(
                shape == null ? DEFAULT.shape() : shape,
                periodSec == null ? DEFAULT.periodSec() : periodSec,
                minDwellSec == null ? DEFAULT.minDwellSec() : minDwellSec,
                minPos == null ? DEFAULT.minPos() : minPos,
                maxPos == null ? DEFAULT.maxPos() : maxPos,
                useGlideStones == null ? DEFAULT.useGlideStones() : useGlideStones,
                pinRoles == null ? DEFAULT.pinRoles() : pinRoles,
                randomSeed == null ? DEFAULT.randomSeed() : randomSeed,
                smoothTransitions == null ? DEFAULT.smoothTransitions() : smoothTransitions,
                transitionSec == null ? DEFAULT.transitionSec() : transitionSec);
    }

    public static final double DEFAULT_TRANSITION_SEC = 6.0;

    public static final GlideConfig DEFAULT = new GlideConfig(
            LfoShape.TYPE2_WANDER,
            120.0,
            5.0,
            0.0,
            1.0,
            true,
            true,
            42L,
            true,
            DEFAULT_TRANSITION_SEC);

    /** Backward-compatible constructor defaulting to smooth transitions ON ({@value #DEFAULT_TRANSITION_SEC} s). */
    public GlideConfig(
            LfoShape shape,
            double periodSec,
            double minDwellSec,
            double minPos,
            double maxPos,
            boolean useGlideStones,
            boolean pinRoles,
            long randomSeed) {
        this(shape, periodSec, minDwellSec, minPos, maxPos, useGlideStones, pinRoles, randomSeed,
                true, DEFAULT_TRANSITION_SEC);
    }

    public GlideConfig {
        shape = shape == null ? LfoShape.TYPE2_WANDER : shape;
        periodSec = Math.max(5.0, Math.min(600.0, periodSec));
        minDwellSec = Math.max(0.5, Math.min(60.0, minDwellSec));
        minPos = Math.max(0.0, Math.min(1.0, minPos));
        maxPos = Math.max(minPos, Math.min(1.0, maxPos));
        transitionSec = Double.isFinite(transitionSec)
                ? Math.max(0.5, Math.min(30.0, transitionSec))
                : DEFAULT_TRANSITION_SEC;
    }

    public GlideConfig withShape(LfoShape next) {
        return new GlideConfig(next, periodSec, minDwellSec, minPos, maxPos,
                useGlideStones, pinRoles, randomSeed, smoothTransitions, transitionSec);
    }

    public GlideConfig withPeriodSec(double next) {
        return new GlideConfig(shape, next, minDwellSec, minPos, maxPos,
                useGlideStones, pinRoles, randomSeed, smoothTransitions, transitionSec);
    }

    public GlideConfig withMinDwellSec(double next) {
        return new GlideConfig(shape, periodSec, next, minPos, maxPos,
                useGlideStones, pinRoles, randomSeed, smoothTransitions, transitionSec);
    }

    public GlideConfig withBounds(double nextMin, double nextMax) {
        double lo = Math.max(0.0, Math.min(1.0, Math.min(nextMin, nextMax)));
        double hi = Math.max(lo, Math.min(1.0, Math.max(nextMin, nextMax)));
        return new GlideConfig(shape, periodSec, minDwellSec, lo, hi,
                useGlideStones, pinRoles, randomSeed, smoothTransitions, transitionSec);
    }

    public GlideConfig withUseGlideStones(boolean next) {
        return new GlideConfig(shape, periodSec, minDwellSec, minPos, maxPos,
                next, pinRoles, randomSeed, smoothTransitions, transitionSec);
    }

    public GlideConfig withPinRoles(boolean next) {
        return new GlideConfig(shape, periodSec, minDwellSec, minPos, maxPos,
                useGlideStones, next, randomSeed, smoothTransitions, transitionSec);
    }

    public GlideConfig withSmoothTransitions(boolean next) {
        return new GlideConfig(shape, periodSec, minDwellSec, minPos, maxPos,
                useGlideStones, pinRoles, randomSeed, next, transitionSec);
    }

    public GlideConfig withTransitionSec(double next) {
        return new GlideConfig(shape, periodSec, minDwellSec, minPos, maxPos,
                useGlideStones, pinRoles, randomSeed, smoothTransitions, next);
    }
}
