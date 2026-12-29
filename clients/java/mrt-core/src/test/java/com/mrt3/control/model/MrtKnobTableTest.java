package com.mrt3.control.model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.EnumMap;
import java.util.HashSet;
import java.util.Set;

import org.junit.jupiter.api.Test;

import com.mrt3.control.api.FakeMrtApi;
import com.mrt3.control.api.HttpMrtApi;

class MrtKnobTableTest {

    @Test
    void everyKnobHasUniqueParamNameAndValidRange() {
        Set<String> names = new HashSet<>();
        Set<Integer> indices = new HashSet<>();
        for (MrtKnob knob : MrtKnob.values()) {
            assertTrue(names.add(knob.param()), "Duplicate knob param: " + knob.param());
            assertTrue(knob.min() < knob.max(), "Invalid range for " + knob);
            assertTrue(knob.step() > 0.0, "Invalid step for " + knob);
            assertEquals(knob, MrtKnob.byParam(knob.param()));
            if (knob.paramIndex() >= 0) {
                assertTrue(indices.add(knob.paramIndex()),
                        "Duplicate HelloA2aParamIndex " + knob.paramIndex() + " on " + knob);
            } else {
                assertNotNull(knob.messageType(), "Message-only knob must declare messageType: " + knob);
            }
        }
    }

    @Test
    void mirrorModePrecedesLiveInputStyleForSingleClickLiveDefaults() {
        assertTrue(MrtKnob.MIRROR_MODE.ordinal() < MrtKnob.LIVE_INPUT_STYLE.ordinal());
        String path = HttpMrtApi.knobsPath(MrtProfiles.LIVE_CALIBRATED);
        int mirrorModeIdx = path.indexOf("mirror_mode=");
        int classicMirrorIdx = path.indexOf("live_input_style=");
        assertTrue(mirrorModeIdx > 0 && classicMirrorIdx > mirrorModeIdx, path);

        // Switching out of Improved Mirror with non-zero saved classic mirror clears both on first click
        FakeMrtApi fake = new FakeMrtApi();
        fake.setImprovedMirror(0.75);
        MrtReply r = fake.knobs(MrtProfiles.LIVE_CALIBRATED);
        assertTrue(r.ok());
        assertEquals(0.0, r.state().knobs().get(MrtKnob.MIRROR_MODE), 1e-6);
        assertEquals(0.0, r.state().knobs().get(MrtKnob.LIVE_INPUT_STYLE), 1e-6);
        assertTrue(MrtProfiles.matches(r.state().knobs(), MrtProfiles.LIVE_CALIBRATED));
    }

    @Test
    void liveCalibratedProfileMatchRejectsEveryToggleAndMissingKnob() {
        assertEquals(1.0, MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.COHERENCE));
        assertEquals(4.0, MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.STYLE_RESOLUTION));
        assertEquals(0.0, MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.AUTO_INC_SUB_SUB_VARIANT));
        assertEquals(1.2, MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.INPUT_STRENGTH));
        assertEquals(1.4, MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.STYLE_STRENGTH));
        assertEquals(3.6, MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.ROLE_STRENGTH));
        assertTrue(MrtProfiles.matches(MrtProfiles.LIVE_CALIBRATED, MrtProfiles.LIVE_CALIBRATED));

        // Flipping ANY toggle knob must fail profile matching
        for (MrtKnob toggle : new MrtKnob[] {
                MrtKnob.MIRROR_MODE,
                MrtKnob.AUTO_INC_VARIANT,
                MrtKnob.AUTO_INC_SUB_VARIANT,
                MrtKnob.AUTO_INC_SUB_SUB_VARIANT}) {
            EnumMap<MrtKnob, Double> copy = new EnumMap<>(MrtProfiles.LIVE_CALIBRATED);
            copy.put(toggle, 1.0);
            assertFalse(MrtProfiles.matches(copy, MrtProfiles.LIVE_CALIBRATED),
                    "Expected mismatch when " + toggle + "=1.0");
        }

        // Missing ANY target knob must fail profile matching
        for (MrtKnob key : MrtProfiles.LIVE_CALIBRATED.keySet()) {
            EnumMap<MrtKnob, Double> copy = new EnumMap<>(MrtProfiles.LIVE_CALIBRATED);
            copy.remove(key);
            assertFalse(MrtProfiles.matches(copy, MrtProfiles.LIVE_CALIBRATED),
                    "Expected mismatch when missing " + key);
        }
    }

    @Test
    void stepRoundTripPreservesBounds() {
        for (MrtKnob knob : MrtKnob.values()) {
            assertEquals(knob.min(), knob.atStep(0), 1e-3);
            assertEquals(knob.max(), knob.atStep(knob.steps()), 1e-2);
            double mid = 0.5 * (knob.min() + knob.max());
            int step = knob.toStep(mid);
            assertTrue(step >= 0 && step <= knob.steps());
        }
    }
}
