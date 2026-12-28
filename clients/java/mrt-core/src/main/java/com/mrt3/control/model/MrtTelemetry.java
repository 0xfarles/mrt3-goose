package com.mrt3.control.model;

/**
 * Real-time audio levels and Metal GPU inference timing pushed from Hello A2A's
 * 40 ms frame callback (`window.handleNativeEvent('frame', ...)`).
 */
public record MrtTelemetry(
        double rawInPeakL,
        double rawInPeakR,
        double modelInPeakL,
        double modelInPeakR,
        double outPeakL,
        double outPeakR,
        double frameMs,
        double busyMs,
        double micBacklogMs,
        double outQueueMs,
        long resyncEvents,
        long staleSteps,
        long timestampMs) {

    public static final MrtTelemetry EMPTY = new MrtTelemetry(
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);

    public double maxInPeak() {
        return Math.max(modelInPeakL, modelInPeakR);
    }

    public double maxOutPeak() {
        return Math.max(outPeakL, outPeakR);
    }
}
