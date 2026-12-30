package com.mrt3.control.model;

import java.util.Collections;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.Map;
import java.util.Objects;
import java.util.Set;

/**
 * Named realtime knob &amp; role profile for Hello A2A live performance.
 *
 * <p>All built-in profiles keep {@link MrtKnob#MIRROR_MODE} at {@code 0.0}
 * (strictly {@code batch = 1}, zero extra GPU frame time on 8-bit MLX) so they
 * can be recalled or continuously interpolated on any 40 ms audio frame.
 *
 * <p>{@code roles} semantics:
 * <ul>
 *   <li>{@code null} — leave Hello A2A's current roles unchanged</li>
 *   <li>empty set — select {@code Auto} role ({@code target_role = -1})</li>
 *   <li>non-empty set — pin those explicit accompaniment roles</li>
 * </ul>
 */
public record MrtProfile(
        String id,
        String label,
        String shortLabel,
        String description,
        Map<MrtKnob, Double> knobs,
        Set<MrtRole> roles) {

    public MrtProfile {
        Objects.requireNonNull(id, "id");
        Objects.requireNonNull(label, "label");
        if (id.isBlank()) {
            throw new IllegalArgumentException("Profile id must not be blank");
        }
        if (label.isBlank()) {
            throw new IllegalArgumentException("Profile label must not be blank");
        }
        shortLabel = (shortLabel == null || shortLabel.isBlank()) ? label : shortLabel;
        description = description == null ? "" : description;
        EnumMap<MrtKnob, Double> copy = new EnumMap<>(MrtKnob.class);
        if (knobs != null) {
            for (Map.Entry<MrtKnob, Double> e : knobs.entrySet()) {
                if (e.getKey() != null && e.getValue() != null && Double.isFinite(e.getValue())) {
                    copy.put(e.getKey(), e.getKey().clamp(e.getValue()));
                }
            }
        }
        knobs = Collections.unmodifiableMap(copy);
        if (roles != null) {
            roles = roles.isEmpty()
                    ? Set.of()
                    : Collections.unmodifiableSet(EnumSet.copyOf(roles));
        }
    }

    /** True when this profile explicitly targets Hello A2A's Auto role ({@code target_role = -1}). */
    public boolean isAutoRole() {
        return roles != null && roles.isEmpty();
    }

    /** Compact summary for UI tooltips. */
    public String summary() {
        StringBuilder sb = new StringBuilder();
        if (!description.isBlank()) {
            sb.append(description).append(" — ");
        }
        appendIfPresent(sb, "Temp ", MrtKnob.TEMPERATURE);
        appendIfPresent(sb, "Top-K ", MrtKnob.TOP_K);
        appendIfPresent(sb, "Coh ", MrtKnob.COHERENCE);
        appendIfPresent(sb, "In ", MrtKnob.INPUT_STRENGTH);
        appendIfPresent(sb, "Gain ", MrtKnob.INPUT_GAIN_DB);
        appendIfPresent(sb, "Style ", MrtKnob.STYLE_STRENGTH);
        appendIfPresent(sb, "k=", MrtKnob.STYLE_RESOLUTION);
        appendIfPresent(sb, "Role ", MrtKnob.ROLE_STRENGTH);
        if (roles != null) {
            sb.append(roles.isEmpty() ? "Auto" : "B+D+K");
        }
        return sb.toString().trim();
    }

    private void appendIfPresent(StringBuilder sb, String prefix, MrtKnob knob) {
        Double v = knobs.get(knob);
        if (v != null) {
            sb.append(prefix).append(knob.format(v)).append(", ");
        }
    }

    @Override
    public String toString() {
        return label;
    }
}
