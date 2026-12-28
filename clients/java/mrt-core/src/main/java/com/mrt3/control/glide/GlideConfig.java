package com.mrt3.control.glide;

/**
 * Immutable configuration for {@link GlideEngine}.
 */
public record GlideConfig(
        LfoShape shape,
        double periodSec,
        double minDwellSec,
        double minPos,
        double maxPos,
        boolean useGlideStones,
        boolean pinRoles,
        long randomSeed) {

    public static final GlideConfig DEFAULT = new GlideConfig(
            LfoShape.TYPE2_WANDER,
            120.0,
            5.0,
            0.0,
            1.0,
            true,
            true,
            42L);

    public GlideConfig {
        shape = shape == null ? LfoShape.TYPE2_WANDER : shape;
        periodSec = Math.max(5.0, Math.min(600.0, periodSec));
        minDwellSec = Math.max(0.5, Math.min(60.0, minDwellSec));
        minPos = Math.max(0.0, Math.min(1.0, minPos));
        maxPos = Math.max(minPos, Math.min(1.0, maxPos));
    }

    public GlideConfig withShape(LfoShape next) {
        return new GlideConfig(next, periodSec, minDwellSec, minPos, maxPos, useGlideStones, pinRoles, randomSeed);
    }

    public GlideConfig withPeriodSec(double next) {
        return new GlideConfig(shape, next, minDwellSec, minPos, maxPos, useGlideStones, pinRoles, randomSeed);
    }

    public GlideConfig withMinDwellSec(double next) {
        return new GlideConfig(shape, periodSec, next, minPos, maxPos, useGlideStones, pinRoles, randomSeed);
    }

    public GlideConfig withBounds(double nextMin, double nextMax) {
        double lo = Math.max(0.0, Math.min(1.0, Math.min(nextMin, nextMax)));
        double hi = Math.max(lo, Math.min(1.0, Math.max(nextMin, nextMax)));
        return new GlideConfig(shape, periodSec, minDwellSec, lo, hi, useGlideStones, pinRoles, randomSeed);
    }

    public GlideConfig withUseGlideStones(boolean next) {
        return new GlideConfig(shape, periodSec, minDwellSec, minPos, maxPos, next, pinRoles, randomSeed);
    }

    public GlideConfig withPinRoles(boolean next) {
        return new GlideConfig(shape, periodSec, minDwellSec, minPos, maxPos, useGlideStones, next, randomSeed);
    }
}
