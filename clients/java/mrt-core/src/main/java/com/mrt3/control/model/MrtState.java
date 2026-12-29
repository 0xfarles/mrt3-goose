package com.mrt3.control.model;

import java.util.Collections;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Full immutable snapshot of Hello A2A's state reported through {@code MrtBridgeServer}.
 */
public record MrtState(
        boolean playing,
        boolean loading,
        boolean mirrorGuided,
        String prompt,
        String promptKind,
        String promptId,
        Set<MrtRole> roles,
        String model,
        List<String> localModels,
        List<MrtPresetGroup> presetGroups,
        List<Integer> mulanTokens,
        Map<MrtKnob, Double> knobs,
        MrtTelemetry telemetry,
        String error,
        Integer silenceCountdown,
        boolean silenceCountdownStarted) {

    public MrtState(
            boolean playing,
            boolean loading,
            boolean mirrorGuided,
            String prompt,
            String promptKind,
            String promptId,
            Set<MrtRole> roles,
            String model,
            List<String> localModels,
            List<MrtPresetGroup> presetGroups,
            List<Integer> mulanTokens,
            Map<MrtKnob, Double> knobs,
            MrtTelemetry telemetry,
            String error) {
        this(playing, loading, mirrorGuided, prompt, promptKind, promptId, roles, model,
                localModels, presetGroups, mulanTokens, knobs, telemetry, error, null, false);
    }

    public MrtState {
        prompt = prompt == null ? "" : prompt;
        promptKind = promptKind == null ? "" : promptKind;
        promptId = promptId == null ? "" : promptId;
        roles = roles == null || roles.isEmpty()
                ? Set.of()
                : Collections.unmodifiableSet(EnumSet.copyOf(roles));
        model = model == null ? "" : model;
        localModels = localModels == null ? List.of() : List.copyOf(localModels);
        presetGroups = presetGroups == null ? List.of() : List.copyOf(presetGroups);
        mulanTokens = mulanTokens == null ? List.of() : List.copyOf(mulanTokens);
        if (knobs == null || knobs.isEmpty()) {
            knobs = Map.of();
        } else {
            EnumMap<MrtKnob, Double> copy = new EnumMap<>(MrtKnob.class);
            copy.putAll(knobs);
            knobs = Collections.unmodifiableMap(copy);
        }
        telemetry = telemetry == null ? MrtTelemetry.EMPTY : telemetry;
        error = error == null ? "" : error;
    }
}
