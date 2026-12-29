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

    /**
     * Maps a discrete rung index to its corresponding index inside
     * {@link #effectiveSteps(boolean)}. Uses each rung's manifest-recorded
     * {@link LadderRung#stepIndex()} when valid, falling back to rung-order
     * spacing for legacy manifests.
     */
    public int stepIndexForRung(int rungIndex, boolean useGlideStones) {
        List<String> steps = effectiveSteps(useGlideStones);
        if (steps.isEmpty() || rungs.isEmpty()) {
            return 0;
        }
        int clampedRung = Math.max(0, Math.min(rungs.size() - 1, rungIndex));
        if (!useGlideStones || glideSteps.size() < 2) {
            return Math.min(clampedRung, steps.size() - 1);
        }
        int recorded = rungs.get(clampedRung).stepIndex();
        if (recorded >= 0 && recorded < steps.size()) {
            return recorded;
        }
        if (rungs.size() == 1) {
            return 0;
        }
        return (int) Math.round(clampedRung * (double) (steps.size() - 1) / (rungs.size() - 1));
    }

    /** Finds the nearest rung index for a normalized energy position in {@code [0, 1]}. */
    public int nearestRungIndex(double normalizedPos) {
        if (rungs.isEmpty()) {
            return -1;
        }
        double clamped = Math.max(0.0, Math.min(1.0, normalizedPos));
        int bestIdx = 0;
        double bestDist = Math.abs(rungs.get(0).energy() - clamped);
        for (int i = 1; i < rungs.size(); i++) {
            double d = Math.abs(rungs.get(i).energy() - clamped);
            if (d < bestDist) {
                bestDist = d;
                bestIdx = i;
            }
        }
        return bestIdx;
    }

    /** Finds the nearest rung label for a normalized energy position in {@code [0, 1]}. */
    public String nearestRungLabel(double normalizedPos) {
        int idx = nearestRungIndex(normalizedPos);
        return idx < 0 ? "" : rungs.get(idx).label();
    }
}
