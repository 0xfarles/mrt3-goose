package com.mrt3.control.model;

import java.util.Collections;
import java.util.EnumSet;
import java.util.Set;

/**
 * A factory or user prompt preset advertised by Hello A2A (`promptPresets`).
 */
public record MrtPreset(
        String id,
        String title,
        Set<MrtRole> roles,
        boolean hasPreview,
        boolean userPreset) {

    public MrtPreset {
        id = id == null ? "" : id;
        title = (title == null || title.isBlank()) ? id : title;
        roles = roles == null || roles.isEmpty()
                ? Set.of()
                : Collections.unmodifiableSet(EnumSet.copyOf(roles));
    }
}
