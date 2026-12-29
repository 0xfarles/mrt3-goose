package com.mrt3.control.preset;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class PresetStoreTest {

    @Test
    void loadsPresetsStepIndicesAndLegacyFallback(@TempDir Path dir) throws Exception {
        Files.writeString(dir.resolve("jam_q.json"), """
                {"title":"Jam Quiet","tokens":[1,2,3,4,5,6,7,8,9,10,11,12],"roles":["bass","drums","other"],"created":1}
                """);
        Files.writeString(dir.resolve("jam_g.json"), """
                {"title":"Jam Groove","tokens":[6,6,6,6,6,6,6,6,6,6,6,6],"roles":["bass","drums","other"],"created":2}
                """);
        Files.writeString(dir.resolve("jam_p.json"), """
                {"title":"Jam Peak","tokens":[12,11,10,9,8,7,6,5,4,3,2,1],"roles":["bass","drums","other"],"created":3}
                """);
        for (int i = 0; i < 6; i++) {
            Files.writeString(dir.resolve("glide_jam_s0" + i + ".json"), """
                    {"title":"[Glide]","tokens":[1,2,3,4,5,6,7,8,9,10,11,12],"roles":["bass","drums","other"],"created":10}
                    """);
        }
        Path laddersDir = Files.createDirectories(dir.resolve("ladders"));
        // Modern manifest with explicit non-uniform stepIndex per rung
        Files.writeString(laddersDir.resolve("01_jam.json"), """
                {
                  "schemaVersion": 1,
                  "id": "jam",
                  "title": "Test Jam",
                  "description": "Quiet to Peak",
                  "rungs": [
                    {"id":"quiet","label":"Quiet","subtitle":"-12 dB","presetId":"jam_q","energy":0.15,"stepIndex":0},
                    {"id":"groove","label":"Groove","subtitle":"-6 dB","presetId":"jam_g","energy":0.52,"stepIndex":4},
                    {"id":"peak","label":"Peak","subtitle":"0 dB","presetId":"jam_p","energy":0.95,"stepIndex":5}
                  ],
                  "glideSteps": ["glide_jam_s00","glide_jam_s01","glide_jam_s02","glide_jam_s03","glide_jam_s04","glide_jam_s05"]
                }
                """);
        // Legacy manifest omitting stepIndex -> falls back cleanly to rung order
        Files.writeString(laddersDir.resolve("02_legacy.json"), """
                {
                  "schemaVersion": 1,
                  "id": "legacy",
                  "title": "Legacy Jam",
                  "rungs": [
                    {"id":"quiet","label":"Quiet","presetId":"jam_q","energy":0.15},
                    {"id":"groove","label":"Groove","presetId":"jam_g","energy":0.52},
                    {"id":"peak","label":"Peak","presetId":"jam_p","energy":0.95}
                  ],
                  "glideSteps": ["glide_jam_s00","glide_jam_s01","glide_jam_s02","glide_jam_s03","glide_jam_s04","glide_jam_s05"]
                }
                """);

        PresetStore store = new PresetStore(dir);
        store.reload();

        assertEquals(9, store.presetTitles().size());
        assertEquals("Jam Peak", store.titleFor("jam_p"));
        assertTrue(PresetStore.isGlideStone("glide_jam_s00"));
        assertFalse(PresetStore.isGlideStone("jam_p"));

        assertEquals(2, store.ladders().size());
        PresetLadder modern = store.ladders().get(0);
        assertEquals(0, modern.stepIndexForRung(0, true));
        assertEquals(4, modern.stepIndexForRung(1, true));
        assertEquals(5, modern.stepIndexForRung(2, true));
        assertEquals(1, modern.stepIndexForRung(1, false));
        assertEquals("Peak", modern.nearestRungLabel(0.85));

        PresetLadder legacy = store.ladders().get(1);
        assertEquals(0, legacy.stepIndexForRung(0, true));
        assertEquals(3, legacy.stepIndexForRung(1, true)); // round(1 * 5 / 2) = 3
        assertEquals(5, legacy.stepIndexForRung(2, true));
    }
}
