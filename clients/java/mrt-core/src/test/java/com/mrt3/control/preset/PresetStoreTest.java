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
    void loadsPresetsAndLadderManifestsAndClassifiesGlideStones(@TempDir Path dir) throws Exception {
        Files.writeString(dir.resolve("jam_q.json"), """
                {"title":"Jam Quiet","tokens":[1,2,3,4,5,6,7,8,9,10,11,12],"roles":["bass","drums","other"],"created":1}
                """);
        Files.writeString(dir.resolve("jam_p.json"), """
                {"title":"Jam Peak","tokens":[12,11,10,9,8,7,6,5,4,3,2,1],"roles":["bass","drums","other"],"created":2}
                """);
        Files.writeString(dir.resolve("glide_jam_s00.json"), """
                {"title":"[Glide] 1/2","tokens":[1,2,3,4,5,6,7,8,9,10,11,12],"roles":["bass","drums","other"],"created":3}
                """);
        Files.writeString(dir.resolve("glide_jam_s01.json"), """
                {"title":"[Glide] 2/2","tokens":[12,11,10,9,8,7,6,5,4,3,2,1],"roles":["bass","drums","other"],"created":4}
                """);
        Path laddersDir = Files.createDirectories(dir.resolve("ladders"));
        Files.writeString(laddersDir.resolve("jam.json"), """
                {
                  "schemaVersion": 1,
                  "id": "jam",
                  "title": "Test Jam",
                  "description": "Quiet to Peak",
                  "rungs": [
                    {"id":"quiet","label":"Quiet","subtitle":"-12 dB","presetId":"jam_q","energy":0.15},
                    {"id":"peak","label":"Peak","subtitle":"0 dB","presetId":"jam_p","energy":0.95}
                  ],
                  "glideSteps": ["glide_jam_s00", "glide_jam_s01"]
                }
                """);

        PresetStore store = new PresetStore(dir);
        store.reload();

        assertEquals(4, store.presetTitles().size());
        assertEquals("Jam Peak", store.titleFor("jam_p"));
        assertTrue(PresetStore.isGlideStone("glide_jam_s00"));
        assertFalse(PresetStore.isGlideStone("jam_p"));

        assertEquals(1, store.ladders().size());
        PresetLadder ladder = store.ladders().get(0);
        assertEquals("Test Jam", ladder.title());
        assertEquals(2, ladder.rungs().size());
        assertEquals(2, ladder.effectiveSteps(true).size());
        assertEquals("glide_jam_s00", ladder.effectiveSteps(true).get(0));
        assertEquals("jam_q", ladder.effectiveSteps(false).get(0));
        assertEquals("Peak", ladder.nearestRungLabel(0.85));
    }
}
