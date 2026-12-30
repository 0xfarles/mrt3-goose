package com.mrt3.control.preset;

import java.io.IOException;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;

/**
 * Loads Hello A2A user presets ({@code a2a_presets/<id>.json}) and ladder/glide
 * manifests ({@code a2a_presets/ladders/<ladder>.json}).
 */
public final class PresetStore {

    private static final Logger LOG = LoggerFactory.getLogger(PresetStore.class);
    private static final ObjectMapper MAPPER = new ObjectMapper();
    public static final String GLIDE_PREFIX = "glide_";
    public static final String ROULETTE_MORPH_PREFIX = "glide_roulette_morph_";

    private final Path presetsDir;
    private volatile List<PresetLadder> ladders = List.of();
    private volatile Map<String, String> presetTitles = Map.of();

    public PresetStore(Path presetsDir) {
        this.presetsDir = presetsDir;
    }

    public static Path defaultHelloA2aPresetsDir() {
        return Paths.get(System.getProperty("user.home"),
                "Documents", "Magenta", "magenta-rt-v3", "a2a_presets");
    }

    public static boolean isGlideStone(String presetId) {
        return presetId != null && presetId.startsWith(GLIDE_PREFIX);
    }

    /** Returns {@code true} for transient Prompt Roulette SLERP morph slots ({@code glide_roulette_morph_*}). */
    public static boolean isRouletteMorphSlot(String presetId) {
        return presetId != null && presetId.startsWith(ROULETTE_MORPH_PREFIX);
    }

    /** Returns {@code true} for ladder glide stepping stones (excluding Prompt Roulette morph slots). */
    public static boolean isLadderGlideStone(String presetId) {
        return isGlideStone(presetId) && !isRouletteMorphSlot(presetId);
    }

    public Path presetsDir() {
        return presetsDir;
    }

    public synchronized void reload() {
        Map<String, String> titles = scanTopLevelPresets();
        List<PresetLadder> loaded = loadManifests(titles);
        this.presetTitles = Map.copyOf(titles);
        this.ladders = List.copyOf(loaded);
    }

    public List<PresetLadder> ladders() {
        return ladders;
    }

    public Map<String, String> presetTitles() {
        return presetTitles;
    }

    public String titleFor(String presetId) {
        return presetTitles.getOrDefault(presetId, presetId == null ? "" : presetId);
    }

    /** Returns built-in demo ladders for {@code --fake} offline UI mode when no disk manifests exist. */
    public static List<PresetLadder> demoLadders() {
        List<String> stones = new ArrayList<>();
        for (int i = 0; i < 15; i++) {
            stones.add(String.format("glide_pocket_gain_s%02d", i));
        }
        PresetLadder pocketGain = new PresetLadder(
                1,
                "pocket_gain",
                "Dynamic Pocket (Gain Ladder)",
                "Demo ladder (-12 / -6 / 0 dB) with 15 smooth glide stepping stones",
                List.of(
                        new LadderRung("quiet", "Quiet", "-12 dB", "pocket_gain_quiet", 0.15, 0),
                        new LadderRung("groove", "Groove", "-6 dB", "pocket_gain_groove", 0.52, 7),
                        new LadderRung("peak", "Peak", "0 dB", "pocket_gain_peak", 0.95, 14)),
                stones);
        PresetLadder ambientArc = new PresetLadder(
                1,
                "ambient_soaring_arc",
                "Ambient -> Soaring (Dynamic Arc)",
                "Demo intro pocket -> soaring peak ladder",
                List.of(
                        new LadderRung("quiet", "Quiet", "Intro", "arc_ambient_quiet", 0.20, -1),
                        new LadderRung("peak", "Peak", "Soaring", "arc_soaring_peak", 0.95, -1)),
                List.of());
        return List.of(pocketGain, ambientArc);
    }

    private Map<String, String> scanTopLevelPresets() {
        Map<String, String> out = new LinkedHashMap<>();
        if (presetsDir == null || !Files.isDirectory(presetsDir)) {
            return out;
        }
        List<Path> jsonFiles = new ArrayList<>();
        try (DirectoryStream<Path> ds = Files.newDirectoryStream(presetsDir, "*.json")) {
            for (Path p : ds) {
                String name = p.getFileName().toString();
                if (!name.startsWith(".") && Files.isRegularFile(p)) {
                    jsonFiles.add(p);
                }
            }
        } catch (IOException e) {
            LOG.warn("Could not scan presets dir {}: {}", presetsDir, e.getMessage());
            return out;
        }
        jsonFiles.sort(Comparator.comparing(p -> p.getFileName().toString()));
        for (Path p : jsonFiles) {
            String fileName = p.getFileName().toString();
            String id = fileName.substring(0, fileName.length() - 5);
            try {
                JsonNode root = MAPPER.readTree(p.toFile());
                String title = root.path("title").asText(id);
                out.put(id, title);
            } catch (IOException e) {
                LOG.warn("Skipping unreadable preset {}: {}", p, e.getMessage());
            }
        }
        return out;
    }

    private List<PresetLadder> loadManifests(Map<String, String> knownPresets) {
        List<PresetLadder> out = new ArrayList<>();
        if (presetsDir == null) {
            return out;
        }
        Path laddersDir = presetsDir.resolve("ladders");
        if (!Files.isDirectory(laddersDir)) {
            return out;
        }
        List<Path> files = new ArrayList<>();
        try (DirectoryStream<Path> ds = Files.newDirectoryStream(laddersDir, "*.json")) {
            for (Path p : ds) {
                if (Files.isRegularFile(p) && !p.getFileName().toString().startsWith(".")) {
                    files.add(p);
                }
            }
        } catch (IOException e) {
            LOG.warn("Could not scan ladders dir {}: {}", laddersDir, e.getMessage());
            return out;
        }
        files.sort(Comparator.comparing(p -> p.getFileName().toString()));
        for (Path p : files) {
            try {
                JsonNode root = MAPPER.readTree(p.toFile());
                int version = root.path("schemaVersion").asInt(1);
                String id = root.path("id").asText("");
                String title = root.path("title").asText(id);
                String desc = root.path("description").asText("");

                List<String> rawGlideSteps = new ArrayList<>();
                List<String> glideSteps = new ArrayList<>();
                Map<Integer, Integer> rawToFilteredIdx = new LinkedHashMap<>();
                JsonNode glideNode = root.get("glideSteps");
                if (glideNode != null && glideNode.isArray()) {
                    for (int i = 0; i < glideNode.size(); i++) {
                        String sid = glideNode.get(i).asText("");
                        rawGlideSteps.add(sid);
                        if (!sid.isBlank() && (knownPresets.isEmpty() || knownPresets.containsKey(sid))) {
                            rawToFilteredIdx.put(i, glideSteps.size());
                            glideSteps.add(sid);
                        }
                    }
                }

                List<LadderRung> rungs = new ArrayList<>();
                JsonNode rungsNode = root.get("rungs");
                if (rungsNode != null && rungsNode.isArray()) {
                    for (JsonNode r : rungsNode) {
                        String presetId = r.path("presetId").asText("");
                        if (presetId.isBlank()) {
                            continue;
                        }
                        if (!knownPresets.isEmpty() && !knownPresets.containsKey(presetId)) {
                            LOG.warn("Ladder {} references missing preset {}", id, presetId);
                            continue;
                        }
                        int rawStepIdx = r.has("stepIndex") && r.get("stepIndex").isInt()
                                ? r.get("stepIndex").asInt()
                                : -1;
                        int stepIdx = rawStepIdx >= 0
                                ? rawToFilteredIdx.getOrDefault(rawStepIdx, -1)
                                : -1;
                        rungs.add(new LadderRung(
                                r.path("id").asText(presetId),
                                r.path("label").asText(presetId),
                                r.path("subtitle").asText(""),
                                presetId,
                                r.path("energy").asDouble(0.5),
                                stepIdx));
                    }
                }

                if (!rungs.isEmpty()) {
                    out.add(new PresetLadder(version, id, title, desc, rungs, glideSteps));
                }
            } catch (IOException e) {
                LOG.warn("Skipping unreadable ladder manifest {}: {}", p, e.getMessage());
            }
        }
        return out;
    }
}
