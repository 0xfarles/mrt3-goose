package com.mrt3.control.model;

import java.util.Collections;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Empirically calibrated knob profiles and continuous interpolation helpers for
 * live MRT3 A2A jamming.
 */
public final class MrtProfiles {

    private MrtProfiles() {
    }

    private static final Set<MrtRole> ALL_ACCOMP = Collections.unmodifiableSet(EnumSet.allOf(MrtRole.class));

    /**
     * Continuous knobs interpolated linearly by {@link #interpolateKnobs}.
     * Excludes gain/volume calibration knobs ({@code OUTPUT_GAIN_DB}, {@code VOLUME},
     * {@code IO_OFFSET_FRAMES}) and safety toggles ({@code MIRROR_MODE}, {@code AUTO_INC_*}).
     */
    public static final List<MrtKnob> INTERPOLATED_KNOBS = List.of(
            MrtKnob.TEMPERATURE,
            MrtKnob.TOP_K,
            MrtKnob.COHERENCE,
            MrtKnob.INPUT_STRENGTH,
            MrtKnob.INPUT_GAIN_DB,
            MrtKnob.STYLE_STRENGTH,
            MrtKnob.ROLE_STRENGTH);

    /**
     * Sticky "Groove Lock" knob overlay: lowers stochastic sampling
     * ({@code Temp 0.68}, {@code Top-K 10}) at full self-attention
     * ({@code Coherence 1.00}, {@code k=6}, {@code Role 3.6}) across the
     * encoder and temporal decoder's 50-frame (2.0 s) per-layer attention
     * windows (the 6-layer depth decoder keeps no state between frames).
     * Leaves input/style/output gain balance untouched.
     */
    public static final Map<MrtKnob, Double> GROOVE_LOCK_KNOBS = buildProfileMap(map -> {
        map.put(MrtKnob.TEMPERATURE, 0.68);
        map.put(MrtKnob.TOP_K, 10.0);
        map.put(MrtKnob.COHERENCE, 1.00);
        map.put(MrtKnob.STYLE_RESOLUTION, 6.0);
        map.put(MrtKnob.ROLE_STRENGTH, 3.60);
    });

    /**
     * Calibrated live A2A defaults:
     * Coherence 1.0 (matches training dad_alpha=1.0), Style depth k=4,
     * Auto-Increment OFF, Mirror OFF (Classic 0.0), Input 1.2 (60%),
     * Style 1.4, Role 3.6.
     */
    public static final Map<MrtKnob, Double> LIVE_CALIBRATED = buildProfileMap(map -> {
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
    public static final Map<MrtKnob, Double> STOCK_REFERENCE = buildProfileMap(map -> {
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

    // ---- Named Realtime Creativity / Jam Profiles (all strictly batch=1) ----

    public static final MrtProfile TIGHT_POCKET = namedProfile(
            "tight_pocket", "Tight Pocket", "Pocket",
            "Locked, disciplined groove pocket",
            0.92, 20.0, 1.00, 1.20, 0.0, 1.40, 4.0, 3.60, ALL_ACCOMP);

    public static final MrtProfile LIVE_DEFAULT = namedProfile(
            "live_default", "Live Default", "Default",
            "Empirically calibrated live baseline",
            1.00, 30.0, 1.00, 1.20, 0.0, 1.40, 4.0, 3.60, ALL_ACCOMP);

    public static final MrtProfile DYNAMIC_JAM = namedProfile(
            "dynamic_jam", "Dynamic Jam", "Dynamic",
            "Breathing drop-ins & organic builds",
            1.06, 45.0, 0.97, 1.10, 0.0, 1.20, 4.0, 1.40, Set.of());

    public static final MrtProfile TYPE2_SPACE = namedProfile(
            "type2_space", "Type-II Space", "Type-II",
            "Exploratory, mutating, cosmic jam space",
            1.18, 70.0, 0.92, 0.90, -3.0, 1.00, 2.0, 1.20, Set.of());

    public static final MrtProfile BAND_LEADS = namedProfile(
            "band_leads", "Band Leads", "Band",
            "Keys & drums take risks; you react",
            1.12, 55.0, 0.95, 0.70, -4.0, 1.60, 4.0, 2.00, Set.of());

    public static final MrtProfile PEAK_SHRED = namedProfile(
            "peak_shred", "Peak / Shred", "Peak",
            "Aggressive, hyper-locked high-energy climax",
            1.04, 35.0, 1.00, 1.30, 4.0, 1.80, 6.0, 3.60, ALL_ACCOMP);

    /** Ordered list of the 6 one-click realtime profiles shown in the console. */
    public static final List<MrtProfile> LIVE_PROFILES = List.of(
            TIGHT_POCKET,
            LIVE_DEFAULT,
            DYNAMIC_JAM,
            TYPE2_SPACE,
            BAND_LEADS,
            PEAK_SHRED);

    /** Looks up a built-in live profile by {@code id} or {@code label} (case-insensitive). */
    public static MrtProfile byId(String idOrLabel) {
        if (idOrLabel == null || idOrLabel.isBlank()) {
            return null;
        }
        String needle = idOrLabel.trim();
        for (MrtProfile p : LIVE_PROFILES) {
            if (p.id().equalsIgnoreCase(needle)
                    || p.label().equalsIgnoreCase(needle)
                    || p.shortLabel().equalsIgnoreCase(needle)) {
                return p;
            }
        }
        return null;
    }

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

    /**
     * Checks whether a reported {@link MrtState} matches both the knobs and
     * (when specified) roles of a named {@link MrtProfile}.
     */
    public static boolean matches(MrtState state, MrtProfile profile) {
        if (state == null || profile == null) {
            return false;
        }
        if (!matches(state.knobs(), profile.knobs())) {
            return false;
        }
        if (profile.roles() != null && !state.roles().equals(profile.roles())) {
            return false;
        }
        return true;
    }

    /**
     * Continuously interpolates the 7 musical knobs between {@code from} and
     * {@code to} at normalized position {@code t in [0, 1]}, quantized cleanly
     * onto each {@link MrtKnob}'s native step grid.
     *
     * <p>Discrete {@link MrtKnob#STYLE_RESOLUTION} uses hysteresis across
     * {@code [0.30, 0.70]} around {@code currentStyleDepth} (when provided),
     * staggered against role hysteresis {@code [0.40, 0.60]} so both discrete
     * switches never land on the same tick.
     */
    public static Map<MrtKnob, Double> interpolateKnobs(
            MrtProfile from,
            MrtProfile to,
            double t,
            Double currentStyleDepth) {
        double u = Math.max(0.0, Math.min(1.0, t));
        EnumMap<MrtKnob, Double> out = new EnumMap<>(MrtKnob.class);
        if (from == null || to == null) {
            return Collections.unmodifiableMap(out);
        }
        for (MrtKnob knob : INTERPOLATED_KNOBS) {
            Double a = from.knobs().get(knob);
            Double b = to.knobs().get(knob);
            if (a != null && b != null) {
                double raw = a + (b - a) * u;
                out.put(knob, knob.atStep(knob.toStep(raw)));
            } else if (a != null) {
                out.put(knob, knob.atStep(knob.toStep(a)));
            } else if (b != null) {
                out.put(knob, knob.atStep(knob.toStep(b)));
            }
        }
        Double ka = from.knobs().get(MrtKnob.STYLE_RESOLUTION);
        Double kb = to.knobs().get(MrtKnob.STYLE_RESOLUTION);
        if (ka != null && kb != null) {
            double chosenK;
            if (Math.abs(ka - kb) < 0.5) {
                chosenK = ka;
            } else if (u >= 0.70) {
                chosenK = kb;
            } else if (u <= 0.30) {
                chosenK = ka;
            } else if (currentStyleDepth != null && Double.isFinite(currentStyleDepth)) {
                chosenK = currentStyleDepth;
            } else {
                chosenK = u < 0.5 ? ka : kb;
            }
            out.put(MrtKnob.STYLE_RESOLUTION, MrtKnob.STYLE_RESOLUTION.atStep(MrtKnob.STYLE_RESOLUTION.toStep(chosenK)));
        }
        return Collections.unmodifiableMap(out);
    }

    /**
     * Smoothly interpolates arbitrary starting knob values toward a target knob
     * map at progress {@code t in [0, 1]}, quantizing every continuous knob onto
     * its native step grid. Discrete {@link MrtKnob#STYLE_RESOLUTION} uses
     * {@code [0.30, 0.70]} hysteresis and boolean toggles apply their target
     * value immediately (never blended).
     */
    public static Map<MrtKnob, Double> interpolateKnobMaps(
            Map<MrtKnob, Double> startKnobs,
            Map<MrtKnob, Double> targetKnobs,
            double t,
            Double currentStyleDepth) {
        double u = Math.max(0.0, Math.min(1.0, t));
        EnumMap<MrtKnob, Double> out = new EnumMap<>(MrtKnob.class);
        if (targetKnobs == null || targetKnobs.isEmpty()) {
            return Collections.unmodifiableMap(out);
        }
        for (Map.Entry<MrtKnob, Double> e : targetKnobs.entrySet()) {
            MrtKnob knob = e.getKey();
            Double b = e.getValue();
            if (b == null || !Double.isFinite(b)) {
                continue;
            }
            if (knob.isToggle()) {
                out.put(knob, knob.atStep(knob.toStep(b)));
                continue;
            }
            Double a = startKnobs == null ? null : startKnobs.get(knob);
            if (knob == MrtKnob.STYLE_RESOLUTION) {
                double chosenK;
                if (a == null || !Double.isFinite(a) || Math.abs(a - b) < 0.5) {
                    chosenK = b;
                } else if (u >= 0.70) {
                    chosenK = b;
                } else if (u <= 0.30) {
                    chosenK = a;
                } else if (currentStyleDepth != null && Double.isFinite(currentStyleDepth)) {
                    chosenK = currentStyleDepth;
                } else {
                    chosenK = u < 0.5 ? a : b;
                }
                out.put(knob, knob.atStep(knob.toStep(chosenK)));
                continue;
            }
            if (a != null && Double.isFinite(a)) {
                double raw = a + (b - a) * u;
                out.put(knob, knob.atStep(knob.toStep(raw)));
            } else {
                out.put(knob, knob.atStep(knob.toStep(b)));
            }
        }
        return Collections.unmodifiableMap(out);
    }

    /**
     * Resolves endpoint roles with hysteresis across {@code [0.40, 0.60]} so
     * {@code B+D+K <-> Auto} never flaps around the midpoint of a glide and is
     * staggered against style depth hysteresis {@code [0.30, 0.70]}.
     * Returns {@code null} when roles should remain untouched.
     */
    public static Set<MrtRole> resolveInterpolatedRoles(
            MrtProfile from,
            MrtProfile to,
            double t,
            Set<MrtRole> currentRoles) {
        if (from == null || to == null) {
            return null;
        }
        Set<MrtRole> ra = from.roles();
        Set<MrtRole> rb = to.roles();
        if (ra == null && rb == null) {
            return null;
        }
        if (ra == null) {
            return rb;
        }
        if (rb == null || ra.equals(rb)) {
            return ra;
        }
        double u = Math.max(0.0, Math.min(1.0, t));
        if (u >= 0.60) {
            return rb;
        }
        if (u <= 0.40) {
            return ra;
        }
        if (currentRoles != null && (currentRoles.equals(ra) || currentRoles.equals(rb))) {
            return currentRoles;
        }
        return u < 0.5 ? ra : rb;
    }

    private static MrtProfile namedProfile(
            String id,
            String label,
            String shortLabel,
            String description,
            double temp,
            double topK,
            double coherence,
            double inputStrength,
            double inputGainDb,
            double styleStrength,
            double styleResolution,
            double roleStrength,
            Set<MrtRole> roles) {
        Map<MrtKnob, Double> knobs = buildProfileMap(m -> {
            m.put(MrtKnob.TEMPERATURE, temp);
            m.put(MrtKnob.TOP_K, topK);
            m.put(MrtKnob.COHERENCE, coherence);
            m.put(MrtKnob.INPUT_STRENGTH, inputStrength);
            m.put(MrtKnob.INPUT_GAIN_DB, inputGainDb);
            m.put(MrtKnob.STYLE_STRENGTH, styleStrength);
            m.put(MrtKnob.STYLE_RESOLUTION, styleResolution);
            m.put(MrtKnob.ROLE_STRENGTH, roleStrength);
            m.put(MrtKnob.MIRROR_MODE, 0.0);
            m.put(MrtKnob.LIVE_INPUT_STYLE, 0.0);
            m.put(MrtKnob.AUTO_INC_VARIANT, 0.0);
            m.put(MrtKnob.AUTO_INC_SUB_VARIANT, 0.0);
            m.put(MrtKnob.AUTO_INC_SUB_SUB_VARIANT, 0.0);
        });
        return new MrtProfile(id, label, shortLabel, description, knobs, roles);
    }

    private static Map<MrtKnob, Double> buildProfileMap(java.util.function.Consumer<EnumMap<MrtKnob, Double>> populator) {
        EnumMap<MrtKnob, Double> m = new EnumMap<>(MrtKnob.class);
        populator.accept(m);
        return Collections.unmodifiableMap(m);
    }
}
