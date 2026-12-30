package com.mrt3.control.model;

import java.io.IOException;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.SerializationFeature;
import com.mrt3.control.glide.GlideConfig;
import com.mrt3.control.glide.KnobGlideConfig;

/**
 * Immutable, JSON-serializable snapshot of the complete {@code MrtConsolePanel}
 * configuration and live Hello A2A state (model, ladder, preset/prompt, both
 * LFO configs, roles, and musical knobs — strictly excluding hardware
 * {@link MrtKnob#IO_OFFSET_FRAMES} so audio-interface calibration is never
 * overwritten on restore).
 */
@JsonIgnoreProperties(ignoreUnknown = true)
public record MrtConsoleSnapshot(
        int schemaVersion,
        String modelName,
        String ladderId,
        String presetId,
        String textPrompt,
        boolean pinRoles,
        GlideConfig promptGlide,
        String knobGlideFromId,
        String knobGlideToId,
        KnobGlideConfig knobGlide,
        Map<String, Double> knobs,
        List<String> roles,
        boolean knobGlideExpanded,
        boolean advancedKnobsExpanded) {

    public static final int CURRENT_SCHEMA_VERSION = 1;

    private static final Logger LOG = LoggerFactory.getLogger(MrtConsoleSnapshot.class);
    private static final ObjectMapper MAPPER = new ObjectMapper()
            .configure(DeserializationFeature.FAIL_ON_UNKNOWN_PROPERTIES, false)
            .enable(SerializationFeature.INDENT_OUTPUT);

    public MrtConsoleSnapshot {
        schemaVersion = schemaVersion <= 0 ? CURRENT_SCHEMA_VERSION : schemaVersion;
        modelName = modelName == null ? "" : modelName.trim();
        ladderId = ladderId == null ? "" : ladderId.trim();
        presetId = presetId == null ? "" : presetId.trim();
        textPrompt = textPrompt == null ? "" : textPrompt;
        promptGlide = promptGlide == null ? GlideConfig.DEFAULT : promptGlide;
        knobGlideFromId = (knobGlideFromId == null || knobGlideFromId.isBlank())
                ? MrtProfiles.TIGHT_POCKET.id()
                : knobGlideFromId.trim();
        knobGlideToId = (knobGlideToId == null || knobGlideToId.isBlank())
                ? MrtProfiles.TYPE2_SPACE.id()
                : knobGlideToId.trim();
        knobGlide = knobGlide == null ? KnobGlideConfig.DEFAULT : knobGlide;

        LinkedHashMap<String, Double> cleanKnobs = new LinkedHashMap<>();
        if (knobs != null) {
            for (MrtKnob k : MrtKnob.values()) {
                if (!isPersistableKnob(k)) {
                    continue;
                }
                Double v = knobs.get(k.param());
                if (v != null && Double.isFinite(v)) {
                    cleanKnobs.put(k.param(), k.clamp(v));
                }
            }
        }
        knobs = Collections.unmodifiableMap(cleanKnobs);

        if (roles != null) {
            List<String> cleanRoles = new ArrayList<>();
            for (String r : roles) {
                MrtRole parsed = MrtRole.byWireName(r);
                if (parsed != null && !cleanRoles.contains(parsed.wireName())) {
                    cleanRoles.add(parsed.wireName());
                }
            }
            roles = List.copyOf(cleanRoles);
        }
    }

    /**
     * Returns {@code true} for knobs that belong in a saved console/jam
     * snapshot. Hardware calibration ({@link MrtKnob#IO_OFFSET_FRAMES}) and
     * write-only alias ({@link MrtKnob#MIRROR}) are excluded.
     */
    public static boolean isPersistableKnob(MrtKnob knob) {
        return knob != null && knob.reported() && knob != MrtKnob.IO_OFFSET_FRAMES;
    }

    /** Filters a live knob map down to persistable {@code param -> value} entries in canonical order. */
    public static Map<String, Double> extractPersistableKnobs(Map<MrtKnob, Double> liveKnobs) {
        LinkedHashMap<String, Double> out = new LinkedHashMap<>();
        if (liveKnobs == null || liveKnobs.isEmpty()) {
            return Collections.unmodifiableMap(out);
        }
        for (MrtKnob k : MrtKnob.values()) {
            if (!isPersistableKnob(k)) {
                continue;
            }
            Double v = liveKnobs.get(k);
            if (v != null && Double.isFinite(v)) {
                out.put(k.param(), k.clamp(v));
            }
        }
        return Collections.unmodifiableMap(out);
    }

    /** Converts a live role set into wire names ({@code null} preserved; empty = Auto). */
    public static List<String> encodeRoles(Set<MrtRole> liveRoles) {
        if (liveRoles == null) {
            return null;
        }
        List<String> out = new ArrayList<>(liveRoles.size());
        for (MrtRole r : MrtRole.values()) {
            if (liveRoles.contains(r)) {
                out.add(r.wireName());
            }
        }
        return List.copyOf(out);
    }

    /**
     * Resolves persisted knobs in canonical {@link MrtKnob} declaration order
     * (preserving {@code MIRROR_MODE} before {@code LIVE_INPUT_STYLE}) and
     * strictly excluding {@link MrtKnob#IO_OFFSET_FRAMES}.
     */
    public Map<MrtKnob, Double> resolveKnobs() {
        LinkedHashMap<MrtKnob, Double> out = new LinkedHashMap<>();
        for (MrtKnob k : MrtKnob.values()) {
            if (!isPersistableKnob(k)) {
                continue;
            }
            Double v = knobs.get(k.param());
            if (v != null && Double.isFinite(v)) {
                out.put(k, k.clamp(v));
            }
        }
        return Collections.unmodifiableMap(out);
    }

    /**
     * Resolves persisted roles: {@code null} when unspecified (leave untouched),
     * empty set for {@code Auto}, or the pinned accompaniment role subset.
     */
    public Set<MrtRole> resolveRoles() {
        if (roles == null) {
            return null;
        }
        if (roles.isEmpty()) {
            return Set.of();
        }
        EnumSet<MrtRole> out = EnumSet.noneOf(MrtRole.class);
        for (String name : roles) {
            MrtRole r = MrtRole.byWireName(name);
            if (r != null) {
                out.add(r);
            }
        }
        return Collections.unmodifiableSet(out);
    }

    public String toJson() throws IOException {
        return MAPPER.writeValueAsString(this);
    }

    public static MrtConsoleSnapshot fromJson(String json) throws IOException {
        if (json == null || json.isBlank()) {
            throw new IOException("Snapshot JSON is empty");
        }
        return MAPPER.readValue(json, MrtConsoleSnapshot.class);
    }

    /** Writes this snapshot atomically to {@code file}, creating parent directories as needed. */
    public void saveToFile(Path file) throws IOException {
        Path abs = file.toAbsolutePath();
        Path parent = abs.getParent();
        if (parent != null) {
            Files.createDirectories(parent);
        }
        Path tmp = abs.resolveSibling("." + abs.getFileName() + "." + UUID.randomUUID() + ".tmp");
        try {
            Files.writeString(tmp, toJson() + "\n");
            try {
                Files.move(tmp, abs, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            } catch (AtomicMoveNotSupportedException e) {
                Files.move(tmp, abs, StandardCopyOption.REPLACE_EXISTING);
            }
        } finally {
            try {
                Files.deleteIfExists(tmp);
            } catch (IOException ignored) {
                // best-effort cleanup
            }
        }
    }

    /** Loads a snapshot from {@code file}, returning empty cleanly if missing or unreadable. */
    public static Optional<MrtConsoleSnapshot> loadFromFile(Path file) {
        if (file == null || !Files.isRegularFile(file)) {
            return Optional.empty();
        }
        try {
            return Optional.of(fromJson(Files.readString(file)));
        } catch (IOException | RuntimeException e) {
            LOG.warn("Could not read MRT console snapshot {}: {}", file, e.getMessage());
            return Optional.empty();
        }
    }
}
