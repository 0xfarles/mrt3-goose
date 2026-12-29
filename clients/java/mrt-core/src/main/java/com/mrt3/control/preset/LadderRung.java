package com.mrt3.control.preset;

/**
 * One discrete dynamic level inside a {@link PresetLadder} (e.g. Quiet, Groove,
 * Build, Peak), optionally carrying the exact {@code stepIndex} inside the
 * ladder's {@code glideSteps} array.
 */
public record LadderRung(
        String id,
        String label,
        String subtitle,
        String presetId,
        double energy,
        int stepIndex) {

    public LadderRung(String id, String label, String subtitle, String presetId, double energy) {
        this(id, label, subtitle, presetId, energy, -1);
    }

    public LadderRung {
        id = id == null ? "" : id;
        label = (label == null || label.isBlank()) ? id : label;
        subtitle = subtitle == null ? "" : subtitle;
        presetId = presetId == null ? "" : presetId;
        energy = Math.max(0.0, Math.min(1.0, energy));
        stepIndex = stepIndex < 0 ? -1 : stepIndex;
    }
}
