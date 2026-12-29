package com.mrt3.control.model;

import java.util.Collections;
import java.util.EnumMap;
import java.util.Map;

/**
 * Empirically calibrated knob profiles for live MRT3 A2A jamming vs. Stock defaults.
 */
public final class MrtProfiles {

    private MrtProfiles() {
    }

    /**
     * Calibrated live A2A defaults:
     * Coherence 1.0 (matches training dad_alpha=1.0), Style depth k=4,
     * Auto-Increment OFF, Mirror OFF (Classic 0.0), Input 1.2 (60%),
     * Style 1.4, Role 3.6.
     */
    public static final Map<MrtKnob, Double> LIVE_CALIBRATED = buildProfile(map -> {
        map.put(MrtKnob.INPUT_STRENGTH, 1.2);
        map.put(MrtKnob.STYLE_STRENGTH, 1.4);
        map.put(MrtKnob.ROLE_STRENGTH, 3.6);
        map.put(MrtKnob.COHERENCE, 1.0);
        map.put(MrtKnob.STYLE_RESOLUTION, 4.0);
        map.put(MrtKnob.TEMPERATURE, 1.0);
        map.put(MrtKnob.TOP_K, 30.0);
        map.put(MrtKnob.MIRROR_MODE, 0.0);
        map.put(MrtKnob.LIVE_INPUT_STYLE, 0.0);
        map.put(MrtKnob.AUTO_INC_VARIANT, 0.0);
        map.put(MrtKnob.AUTO_INC_SUB_VARIANT, 0.0);
        map.put(MrtKnob.AUTO_INC_SUB_SUB_VARIANT, 0.0);
    });

    /**
     * Stock Hello A2A neutral reference profile for fair blind A/B tests.
     */
    public static final Map<MrtKnob, Double> STOCK_REFERENCE = buildProfile(map -> {
        map.put(MrtKnob.INPUT_STRENGTH, 0.6);
        map.put(MrtKnob.STYLE_STRENGTH, 1.4);
        map.put(MrtKnob.ROLE_STRENGTH, 3.6);
        map.put(MrtKnob.COHERENCE, 1.0);
        map.put(MrtKnob.STYLE_RESOLUTION, 4.0);
        map.put(MrtKnob.TEMPERATURE, 1.0);
        map.put(MrtKnob.TOP_K, 30.0);
        map.put(MrtKnob.MIRROR_MODE, 0.0);
        map.put(MrtKnob.LIVE_INPUT_STYLE, 0.0);
        map.put(MrtKnob.AUTO_INC_VARIANT, 0.0);
        map.put(MrtKnob.AUTO_INC_SUB_VARIANT, 0.0);
        map.put(MrtKnob.AUTO_INC_SUB_SUB_VARIANT, 0.0);
    });

    /**
     * Checks whether the reported knobs strictly match every target knob of a
     * profile within half a quantization step ({@code step * 0.5}). A missing
     * knob is treated as a mismatch.
     */
    public static boolean matches(Map<MrtKnob, Double> reported, Map<MrtKnob, Double> target) {
        if (reported == null || reported.isEmpty() || target == null || target.isEmpty()) {
            return false;
        }
        for (Map.Entry<MrtKnob, Double> e : target.entrySet()) {
            Double actual = reported.get(e.getKey());
            if (actual == null || !Double.isFinite(actual)) {
                return false;
            }
            double tol = e.getKey().step() * 0.5;
            if (Math.abs(actual - e.getValue()) > tol) {
                return false;
            }
        }
        return true;
    }

    private static Map<MrtKnob, Double> buildProfile(java.util.function.Consumer<EnumMap<MrtKnob, Double>> populator) {
        EnumMap<MrtKnob, Double> m = new EnumMap<>(MrtKnob.class);
        populator.accept(m);
        return Collections.unmodifiableMap(m);
    }
}
