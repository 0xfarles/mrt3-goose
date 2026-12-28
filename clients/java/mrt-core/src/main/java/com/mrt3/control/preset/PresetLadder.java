package com.mrt3.control.preset;

import java.util.List;

/**
 * Ordered dynamic prompt ladder (discrete clickable rungs plus optional smooth
 * interpolated stepping-stone preset IDs for LFO / Type-II Glide).
 */
public record PresetLadder(
        int schemaVersion,
        String id,
        String title,
        String description,
        List<LadderRung> rungs,
        List<String> glideSteps) {

    public PresetLadder {
        id = id == null ? "" : id;
        title = (title == null || title.isBlank()) ? id : title;
        description = description == null ? "" : description;
        rungs = rungs == null ? List.of() : List.copyOf(rungs);
        glideSteps = glideSteps == null ? List.of() : List.copyOf(glideSteps);
    }

    /**
     * Returns the ordered sequence of preset IDs that {@code GlideEngine}
     * traverses: {@link #glideSteps()} when populated and requested, otherwise
     * the discrete rung preset IDs.
     */
    public List<String> effectiveSteps(boolean useGlideStones) {
        if (useGlideStones && glideSteps.size() >= 2) {
            return glideSteps;
        }
        return rungs.stream().map(LadderRung::presetId).toList();
    }

    /** Finds the nearest rung label for a normalized energy position in {@code [0, 1]}. */
    public String nearestRungLabel(double normalizedPos) {
        if (rungs.isEmpty()) {
            return "";
        }
        double clamped = Math.max(0.0, Math.min(1.0, normalizedPos));
        LadderRung best = rungs.get(0);
        double bestDist = Math.abs(best.energy() - clamped);
        for (int i = 1; i < rungs.size(); i++) {
            LadderRung r = rungs.get(i);
            double d = Math.abs(r.energy() - clamped);
            if (d < bestDist) {
                bestDist = d;
                best = r;
            }
        }
        return best.label();
    }
}
