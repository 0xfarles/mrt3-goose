package com.mrt3.control.model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.mrt3.control.glide.GlideConfig;
import com.mrt3.control.glide.KnobGlideConfig;
import com.mrt3.control.glide.LfoShape;

class MrtConsoleSnapshotTest {

    @Test
    void roundTripsJsonAndFileExcludesIoOffsetAndPreservesMirrorOrder(@TempDir Path dir) throws Exception {
        EnumMap<MrtKnob, Double> liveKnobs = new EnumMap<>(MrtKnob.class);
        liveKnobs.put(MrtKnob.TEMPERATURE, 1.08);
        liveKnobs.put(MrtKnob.TOP_K, 45.0);
        liveKnobs.put(MrtKnob.COHERENCE, 0.97);
        liveKnobs.put(MrtKnob.LIVE_INPUT_STYLE, 0.25);
        liveKnobs.put(MrtKnob.MIRROR_MODE, 0.0);
        liveKnobs.put(MrtKnob.IO_OFFSET_FRAMES, 2.75); // MUST be excluded!
        liveKnobs.put(MrtKnob.MIRROR, 0.5);            // write-only alias MUST be excluded!

        GlideConfig promptCfg = new GlideConfig(
                LfoShape.SINE, 90.0, 4.5, 0.1, 0.9, true, false, 77L, false, 9.0);
        KnobGlideConfig knobCfg = new KnobGlideConfig(
                LfoShape.RAMP_DOWN, 60.0, 0.5, 0.2, 0.8, false, 99L, true, 12.0);

        MrtConsoleSnapshot snap = new MrtConsoleSnapshot(
                1,
                "mrt3_spafford26_depth_r64_drop0_s0400_b8",
                "spafford_armageddon",
                "roulette_live",
                "",
                false,
                promptCfg,
                MrtProfiles.DYNAMIC_JAM.id(),
                MrtProfiles.PEAK_SHRED.id(),
                knobCfg,
                MrtConsoleSnapshot.extractPersistableKnobs(liveKnobs),
                MrtConsoleSnapshot.encodeRoles(EnumSet.of(MrtRole.BASS, MrtRole.DRUMS)),
                false,
                true);

        Path outFile = dir.resolve("nested").resolve("last_session.json");
        snap.saveToFile(outFile);
        assertTrue(Files.isRegularFile(outFile));

        MrtConsoleSnapshot loaded = MrtConsoleSnapshot.loadFromFile(outFile).orElseThrow();
        assertEquals(snap, loaded);
        assertEquals("mrt3_spafford26_depth_r64_drop0_s0400_b8", loaded.modelName());
        assertEquals("spafford_armageddon", loaded.ladderId());
        assertEquals("roulette_live", loaded.presetId());
        assertFalse(loaded.pinRoles());
        assertEquals(promptCfg, loaded.promptGlide());
        assertEquals(knobCfg, loaded.knobGlide());
        assertFalse(loaded.knobGlideExpanded());
        assertTrue(loaded.advancedKnobsExpanded());
        assertEquals(EnumSet.of(MrtRole.BASS, MrtRole.DRUMS), loaded.resolveRoles());

        Map<MrtKnob, Double> resolvedKnobs = loaded.resolveKnobs();
        assertFalse(resolvedKnobs.containsKey(MrtKnob.IO_OFFSET_FRAMES));
        assertFalse(resolvedKnobs.containsKey(MrtKnob.MIRROR));
        assertEquals(1.08, resolvedKnobs.get(MrtKnob.TEMPERATURE), 1e-6);
        assertEquals(45.0, resolvedKnobs.get(MrtKnob.TOP_K), 1e-6);

        // MIRROR_MODE MUST strictly precede LIVE_INPUT_STYLE in resolved iteration order
        List<MrtKnob> order = new ArrayList<>(resolvedKnobs.keySet());
        assertTrue(order.indexOf(MrtKnob.MIRROR_MODE) < order.indexOf(MrtKnob.LIVE_INPUT_STYLE));
    }

    @Test
    void handlesAutoRolesNullRolesLegacyPartialJsonAndCorruptFiles(@TempDir Path dir) throws Exception {
        // Legacy JSON missing smoothTransitions/transitionSec + containing unknown field + injected io_offset_frames
        String legacyJson = """
                {
                  "schemaVersion": 1,
                  "modelName": "mrt3_goose_cotter26_r64_drop0_s0400_b8",
                  "unknownFutureField": 123,
                  "promptGlide": { "shape": "TRIANGLE", "periodSec": 80.0 },
                  "knobGlide": { "shape": "RAMP_UP", "periodSec": 50.0 },
                  "knobs": { "temperature": 1.04, "io_offset_frames": 4.0 },
                  "roles": []
                }
                """;
        MrtConsoleSnapshot parsed = MrtConsoleSnapshot.fromJson(legacyJson);
        assertTrue(parsed.promptGlide().smoothTransitions());
        assertEquals(6.0, parsed.promptGlide().transitionSec(), 1e-9);
        assertTrue(parsed.knobGlide().smoothTransitions());
        assertEquals(6.0, parsed.knobGlide().transitionSec(), 1e-9);
        assertEquals(Set.of(), parsed.resolveRoles(), "Empty roles list must decode as Auto (empty set)");
        assertFalse(parsed.resolveKnobs().containsKey(MrtKnob.IO_OFFSET_FRAMES));
        assertEquals(1.04, parsed.resolveKnobs().get(MrtKnob.TEMPERATURE), 1e-6);

        // Null roles preserved as null (leave roles untouched on restore)
        MrtConsoleSnapshot nullRoles = new MrtConsoleSnapshot(
                1, "", "", "", "", true, null, null, null, null, Map.of(), null, true, false);
        assertNull(nullRoles.resolveRoles());

        // Missing or corrupt file returns empty cleanly
        assertTrue(MrtConsoleSnapshot.loadFromFile(dir.resolve("missing.json")).isEmpty());
        Path bad = dir.resolve("corrupt.json");
        Files.writeString(bad, "{ not valid json");
        assertTrue(MrtConsoleSnapshot.loadFromFile(bad).isEmpty());
    }
}
