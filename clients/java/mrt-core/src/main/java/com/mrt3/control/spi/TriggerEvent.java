package com.mrt3.control.spi;

/**
 * Abstract live performance trigger event for host/hardware extensions
 * (MIDI footswitches, expression pedals, Fishman TriplePlay note-density
 * auto-lift, or JamHunter section markers).
 */
public record TriggerEvent(Kind kind, int index, double value) {

    public enum Kind {
        NEXT_RUNG,
        PREV_RUNG,
        NEXT_STEP,
        PREV_STEP,
        JUMP_RUNG,
        TOGGLE_GLIDE,
        HOLD_GLIDE,
        HOLD_ON,
        HOLD_OFF,
        TOGGLE_PLAY,
        SET_ENERGY
    }

    public static TriggerEvent simple(Kind kind) {
        return new TriggerEvent(kind, -1, 0.0);
    }

    public static TriggerEvent nextRung() {
        return simple(Kind.NEXT_RUNG);
    }

    public static TriggerEvent prevRung() {
        return simple(Kind.PREV_RUNG);
    }

    public static TriggerEvent nextStep() {
        return simple(Kind.NEXT_STEP);
    }

    public static TriggerEvent prevStep() {
        return simple(Kind.PREV_STEP);
    }

    public static TriggerEvent holdOn() {
        return simple(Kind.HOLD_ON);
    }

    public static TriggerEvent holdOff() {
        return simple(Kind.HOLD_OFF);
    }

    public static TriggerEvent jumpRung(int rungIndex) {
        return new TriggerEvent(Kind.JUMP_RUNG, rungIndex, 0.0);
    }

    public static TriggerEvent energy(double normalizedZeroToOne) {
        return new TriggerEvent(Kind.SET_ENERGY, -1, Math.max(0.0, Math.min(1.0, normalizedZeroToOne)));
    }
}
