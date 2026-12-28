package com.mrt3.control.model;

import java.util.List;

/**
 * A named group of presets reported by Hello A2A (factory groups plus the
 * trailing `user = true` saved-presets group).
 */
public record MrtPresetGroup(
        String name,
        boolean user,
        List<MrtPreset> presets) {

    public MrtPresetGroup {
        name = (name == null || name.isBlank()) ? (user ? "Saved Presets" : "Presets") : name;
        presets = presets == null ? List.of() : List.copyOf(presets);
    }
}
