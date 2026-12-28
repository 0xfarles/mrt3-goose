package com.mrt3.control.model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.HashSet;
import java.util.Set;

import org.junit.jupiter.api.Test;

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
    void liveCalibratedDefaultsMatchEmpiricallyVerifiedInvariants() {
        assertEquals(1.0, MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.COHERENCE));
        assertEquals(4.0, MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.STYLE_RESOLUTION));
        assertEquals(0.0, MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.AUTO_INC_SUB_SUB_VARIANT));
        assertEquals(1.2, MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.INPUT_STRENGTH));
        assertEquals(1.4, MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.STYLE_STRENGTH));
        assertEquals(3.6, MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.ROLE_STRENGTH));
        assertTrue(MrtProfiles.matches(MrtProfiles.LIVE_CALIBRATED, MrtProfiles.LIVE_CALIBRATED));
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
