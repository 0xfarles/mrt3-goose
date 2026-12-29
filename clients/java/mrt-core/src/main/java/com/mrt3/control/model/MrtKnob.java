package com.mrt3.control.model;

import java.util.Locale;

/**
 * Control parameters exposed by Hello A2A (`HelloA2aParams.h`).
 *
 * <p>Every entry binds a stable HTTP query key (`param`), the native Hello A2A
 * `A2aParamIndex` (or `-1` for message-only controls like Mirror), an optional
 * dedicated JS message type, numeric range/step, and UI grouping.
 *
 * <p><b>Ordering invariant:</b> {@link #MIRROR_MODE} MUST precede
 * {@link #LIVE_INPUT_STYLE} because switching Hello A2A out of Improved Mirror
 * ({@code 1 -> 0}) restores its saved classic mirror value in
 * {@code HelloA2aController.mm:updateMirrorGuidance}.
 */
public enum MrtKnob {

    // ---- Primary live-jam performance knobs ----
    INPUT_STRENGTH("input_strength", "Input Strength", 49, null, 0.0, 2.0, 0.01, true, "", Group.PRIMARY),
    STYLE_STRENGTH("style_strength", "Style Strength", 3, null, -1.0, 4.0, 0.01, true, "", Group.PRIMARY),
    ROLE_STRENGTH("role_strength", "Role Strength", 50, null, -1.0, 4.0, 0.01, true, "", Group.PRIMARY),
    COHERENCE("coherence", "Coherence", 56, null, 0.8, 1.0, 0.001, true, "", Group.PRIMARY),
    MIRROR("mirror", "Mirror", -1, "setMirror", 0.0, 1.0, 0.01, false, "", Group.PRIMARY),
    OUTPUT_GAIN_DB("output_gain_db", "Output Gain", 68, null, -24.0, 24.0, 0.5, true, " dB", Group.PRIMARY),

    // ---- Advanced & calibration parameters ----
    TEMPERATURE("temperature", "Temperature", 0, null, 0.0, 3.0, 0.01, true, "", Group.ADVANCED),
    TOP_K("top_k", "Top-K", 1, null, 1.0, 1024.0, 1.0, true, "", Group.ADVANCED),
    STYLE_RESOLUTION("style_resolution", "Style Depth (k)", 62, null, 0.0, 12.0, 1.0, true, "", Group.ADVANCED),
    COARSE_STYLE("coarse_style", "Coarse Style", 74, "setCoarseStyle", -1.0, 1.0, 0.01, true, "", Group.ADVANCED),
    FINE_STYLE("fine_style", "Fine Style", 75, "setFineStyle", -1.0, 1.0, 0.01, true, "", Group.ADVANCED),
    COARSE_FINE_CUTOFF("coarse_fine_cutoff", "Coarse/Fine Cutoff", 76, null, 0.0, 12.0, 1.0, true, "", Group.ADVANCED),
    MIRROR_MODE("mirror_mode", "Mirror Mode (0=Classic, 1=Improved)", 79, null, 0.0, 1.0, 1.0, true, "", Group.ADVANCED),
    LIVE_INPUT_STYLE("live_input_style", "Classic Mirror", 73, null, 0.0, 1.0, 0.01, true, "", Group.ADVANCED),
    STYLE_LINKED("style_linked", "Style Linked", 80, null, 0.0, 1.0, 1.0, true, "", Group.ADVANCED),
    AUTO_INC_VARIANT("auto_inc_variant", "Auto-Inc Variant", 69, null, 0.0, 1.0, 1.0, true, "", Group.ADVANCED),
    AUTO_INC_SUB_VARIANT("auto_inc_sub_variant", "Auto-Inc Sub", 70, null, 0.0, 1.0, 1.0, true, "", Group.ADVANCED),
    AUTO_INC_SUB_SUB_VARIANT("auto_inc_sub_sub_variant", "Auto-Inc Sub-Sub", 71, null, 0.0, 1.0, 1.0, true, "", Group.ADVANCED),
    AUTO_INC_INTERVAL_SEC("auto_inc_interval_sec", "Auto-Inc Interval", 72, null, 0.1, 60.0, 0.1, true, " s", Group.ADVANCED),
    INPUT_GAIN_DB("input_gain_db", "Input Gain", 67, null, -24.0, 24.0, 0.5, true, " dB", Group.ADVANCED),
    VOLUME("volume", "Master Volume", 63, null, 0.0, 1.0, 0.01, true, "", Group.ADVANCED),
    IO_OFFSET_FRAMES("io_offset_frames", "I/O Offset", 51, null, 0.0, 6.0, 0.025, true, " fr", Group.ADVANCED);

    public enum Group {
        PRIMARY,
        ADVANCED
    }

    private final String param;
    private final String label;
    private final int paramIndex;
    private final String messageType;
    private final double min;
    private final double max;
    private final double step;
    private final boolean reported;
    private final String unit;
    private final Group group;

    MrtKnob(String param, String label, int paramIndex, String messageType,
            double min, double max, double step, boolean reported,
            String unit, Group group) {
        this.param = param;
        this.label = label;
        this.paramIndex = paramIndex;
        this.messageType = messageType;
        this.min = min;
        this.max = max;
        this.step = step;
        this.reported = reported;
        this.unit = unit;
        this.group = group;
    }

    public String param() {
        return param;
    }

    public String label() {
        return label;
    }

    public int paramIndex() {
        return paramIndex;
    }

    public String messageType() {
        return messageType;
    }

    public double min() {
        return min;
    }

    public double max() {
        return max;
    }

    public double step() {
        return step;
    }

    public boolean reported() {
        return reported;
    }

    public String unit() {
        return unit;
    }

    public Group group() {
        return group;
    }

    public boolean isToggle() {
        return min == 0.0 && max == 1.0 && step == 1.0;
    }

    public int steps() {
        return (int) Math.round((max - min) / step);
    }

    public double clamp(double value) {
        return Math.max(min, Math.min(max, value));
    }

    public double atStep(int position) {
        int clamped = Math.max(0, Math.min(steps(), position));
        double value = min + clamped * step;
        return Math.round(value * 1000.0) / 1000.0;
    }

    public int toStep(double value) {
        return (int) Math.max(0, Math.min(steps(), Math.round((value - min) / step)));
    }

    public String format(double value) {
        int decimals = step >= 1.0 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3;
        double scaled = value * Math.pow(10, decimals);
        if (Math.abs(scaled - Math.rint(scaled)) > 1e-6) {
            decimals = 3;
        }
        String prefix = (unit.equals(" dB") && value > 0.0) ? "+" : "";
        return prefix + String.format(Locale.ROOT, "%." + decimals + "f", value) + unit;
    }

    public static MrtKnob byParam(String param) {
        if (param == null) {
            return null;
        }
        for (MrtKnob knob : values()) {
            if (knob.param.equals(param)) {
                return knob;
            }
        }
        return null;
    }
}
