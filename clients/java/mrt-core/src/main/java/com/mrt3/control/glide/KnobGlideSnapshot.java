package com.mrt3.control.glide;

import java.util.Arrays;
import java.util.Collections;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.Map;
import java.util.Set;

import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtProfile;
import com.mrt3.control.model.MrtRole;

/**
 * Immutable UI/telemetry snapshot emitted by {@link KnobGlideEngine}.
 */
public record KnobGlideSnapshot(
        boolean running,
        boolean holding,
        KnobGlideConfig config,
        MrtProfile fromProfile,
        MrtProfile toProfile,
        double normalizedPos,
        Map<MrtKnob, Double> currentKnobs,
        Set<MrtRole> currentRoles,
        double elapsedSec,
        double secondsSinceLastSend,
        double[] previewCurve,
        double phase,
        boolean transitioning) {

    public KnobGlideSnapshot(
            boolean running,
            boolean holding,
            KnobGlideConfig config,
            MrtProfile fromProfile,
            MrtProfile toProfile,
            double normalizedPos,
            Map<MrtKnob, Double> currentKnobs,
            Set<MrtRole> currentRoles,
            double elapsedSec,
            double secondsSinceLastSend,
            double[] previewCurve,
            double phase) {
        this(running, holding, config, fromProfile, toProfile, normalizedPos,
                currentKnobs, currentRoles, elapsedSec, secondsSinceLastSend,
                previewCurve, phase, false);
    }

    public KnobGlideSnapshot {
        config = config == null ? KnobGlideConfig.DEFAULT : config;
        previewCurve = previewCurve == null ? new double[0] : Arrays.copyOf(previewCurve, previewCurve.length);
        EnumMap<MrtKnob, Double> copy = new EnumMap<>(MrtKnob.class);
        if (currentKnobs != null) {
            copy.putAll(currentKnobs);
        }
        currentKnobs = Collections.unmodifiableMap(copy);
        if (currentRoles != null) {
            currentRoles = currentRoles.isEmpty()
                    ? Set.of()
                    : Collections.unmodifiableSet(EnumSet.copyOf(currentRoles));
        }
    }

    @Override
    public double[] previewCurve() {
        return Arrays.copyOf(previewCurve, previewCurve.length);
    }
}
