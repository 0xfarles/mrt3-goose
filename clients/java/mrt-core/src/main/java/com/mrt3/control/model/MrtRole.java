package com.mrt3.control.model;

/**
 * Accompaniment stem roles supported by Magenta RealTime 3 Hello A2A.
 * Declaration order matches Hello A2A's canonical role bit order.
 */
public enum MrtRole {

    BASS("bass", "Bass"),
    DRUMS("drums", "Drums"),
    OTHER("other", "Keys / Other");

    private final String wireName;
    private final String label;

    MrtRole(String wireName, String label) {
        this.wireName = wireName;
        this.label = label;
    }

    public String wireName() {
        return wireName;
    }

    public String label() {
        return label;
    }

    public static MrtRole byWireName(String name) {
        if (name == null) {
            return null;
        }
        String lower = name.trim().toLowerCase(java.util.Locale.ROOT);
        for (MrtRole role : values()) {
            if (role.wireName.equals(lower)) {
                return role;
            }
        }
        return null;
    }
}
