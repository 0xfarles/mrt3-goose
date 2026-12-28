package com.mrt3.control.spi;

/**
 * Abstract live performance trigger event for Phase 2 extensions
 * (MIDI footswitches, expression pedals, Fishman Triple Play note-density
 * auto-lift, or JamHunter section markers).
 */
public record TriggerEvent(Kind kind, int index, double value) {

    public enum Kind {
        NEXT_RUNG,
        PREV_RUNG,
        JUMP_RUNG,
        TOGGLE_GLIDE,
        HOLD_GLIDE,
        TOGGLE_PLAY,
        SET_ENERGY
    }

    public static TriggerEvent simple(Kind kind) {
        return new TriggerEvent(kind, -1, 0.0);
    }

    public static TriggerEvent jumpRung(int rungIndex) {
        return new TriggerEvent(Kind.JUMP_RUNG, rungIndex, 0.0);
    }

    public static TriggerEvent energy(double normalizedZeroToOne) {
        return new TriggerEvent(Kind.SET_ENERGY, -1, Math.max(0.0, Math.min(1.0, normalizedZeroToOne)));
    }
}
