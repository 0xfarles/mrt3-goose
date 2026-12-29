package com.mrt3.control.glide;

/**
 * Immutable UI-renderable snapshot of {@link GlideEngine}'s live trajectory.
 */
public record GlideSnapshot(
        boolean running,
        boolean holding,
        GlideConfig config,
        double normalizedPos,
        int activeStepIndex,
        int totalSteps,
        String activePresetId,
        String activeRungLabel,
        double elapsedSec,
        double secondsSinceLastSwitch,
        double[] previewCurve,
        double phase) {

    public GlideSnapshot(
            boolean running,
            boolean holding,
            GlideConfig config,
            double normalizedPos,
            int activeStepIndex,
            int totalSteps,
            String activePresetId,
            String activeRungLabel,
            double elapsedSec,
            double secondsSinceLastSwitch,
            double[] previewCurve) {
        this(running, holding, config, normalizedPos, activeStepIndex, totalSteps,
                activePresetId, activeRungLabel, elapsedSec, secondsSinceLastSwitch,
                previewCurve,
                config == null ? 0.0 : elapsedSec / Math.max(1.0, config.periodSec()));
    }

    public GlideSnapshot {
        activePresetId = activePresetId == null ? "" : activePresetId;
        activeRungLabel = activeRungLabel == null ? "" : activeRungLabel;
        previewCurve = previewCurve == null ? new double[0] : previewCurve.clone();
    }

    @Override
    public double[] previewCurve() {
        return previewCurve.clone();
    }
}
