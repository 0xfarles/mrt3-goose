package com.mrt3.control.spi;

/**
 * Consumer contract for live external triggers (MIDI footswitches, Fishman
 * Triple Play, JamHunter playhead hooks).
 */
@FunctionalInterface
public interface TriggerTarget {
    void onTrigger(TriggerEvent event);
}
