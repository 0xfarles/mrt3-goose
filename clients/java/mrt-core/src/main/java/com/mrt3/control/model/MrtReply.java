package com.mrt3.control.model;

/**
 * Result of any {@link com.mrt3.control.api.MrtApi} call. API calls never
 * throw; network or bridge failures are encoded explicitly in this record.
 */
public record MrtReply(
        boolean reachable,
        int httpStatus,
        boolean ok,
        String error,
        boolean connected,
        Boolean applied,
        MrtState state,
        String rawBody) {

    public static MrtReply unreachable(String reason) {
        return new MrtReply(false, 0, false, reason == null ? "bridge unreachable" : reason,
                false, null, null, "");
    }

    public String describe() {
        if (!reachable) {
            return error == null || error.isBlank() ? "MRT bridge unreachable" : error;
        }
        if (error != null && !error.isBlank()) {
            return error;
        }
        return ok ? "ok" : ("HTTP " + httpStatus);
    }
}
