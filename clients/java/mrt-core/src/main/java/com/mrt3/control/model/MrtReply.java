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
        String rawBody,
        boolean superseded,
        long promptEpoch,
        String promptOwner) {

    public MrtReply(
            boolean reachable,
            int httpStatus,
            boolean ok,
            String error,
            boolean connected,
            Boolean applied,
            MrtState state,
            String rawBody) {
        this(reachable, httpStatus, ok, error, connected, applied, state, rawBody, false, 0L, "");
    }

    public MrtReply {
        promptOwner = promptOwner == null ? "" : promptOwner;
    }

    public static MrtReply unreachable(String reason) {
        return new MrtReply(false, 0, false, reason == null ? "bridge unreachable" : reason,
                false, null, null, "", false, 0L, "");
    }

    public String describe() {
        if (!reachable) {
            return error == null || error.isBlank() ? "MRT bridge unreachable" : error;
        }
        if (superseded) {
            return promptOwner.isBlank() ? "superseded" : ("superseded by " + promptOwner);
        }
        if (error != null && !error.isBlank()) {
            return error;
        }
        return ok ? "ok" : ("HTTP " + httpStatus);
    }
}
