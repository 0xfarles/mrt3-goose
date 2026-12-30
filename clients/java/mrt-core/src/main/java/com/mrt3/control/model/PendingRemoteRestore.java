package com.mrt3.control.model;

import java.util.Objects;
import java.util.function.LongSupplier;

/**
 * Headless state machine managing a deferred Hello A2A remote state restore
 * (optional model switch followed by preset/prompt, knobs, and roles).
 *
 * <p>Guarantees:
 * <ul>
 *   <li>Expires after {@value #OFFLINE_EXPIRY_SEC} s offline (before applying),
 *       returning a visible status message so a stale restore never fires minutes
 *       later on reconnect (Review 3, R4).</li>
 *   <li>Exposes the pending {@link MrtConsoleSnapshot} while active so
 *       {@code captureSnapshot()} never loses pending remote settings (Review 3, R3).</li>
 *   <li>Can be cancelled immediately by any user preset, prompt, knob, role, or
 *       ladder rung action.</li>
 *   <li>Uses an injected monotonic nanosecond clock so expiry and model-switch
 *       wait windows are 100% deterministic in headless unit tests.</li>
 * </ul>
 */
public final class PendingRemoteRestore {

    public static final long OFFLINE_EXPIRY_SEC = 60L;
    public static final long OFFLINE_EXPIRY_NANOS = OFFLINE_EXPIRY_SEC * 1_000_000_000L;
    public static final long MODEL_SWITCH_WAIT_NANOS = 15_000_000_000L;

    public enum ActionKind {
        NONE,
        EXPIRED,
        DISPATCH_MODEL_SWITCH,
        APPLY_REMOTE_STATE
    }

    public record Action(ActionKind kind, MrtConsoleSnapshot snapshot, long token, String message) {
        public static final Action NONE = new Action(ActionKind.NONE, null, 0L, "");
    }

    private final LongSupplier clockNanos;

    private long nextToken;
    private long activeToken;
    private MrtConsoleSnapshot snapshot;
    private boolean switchModel;
    private long createdNanos;
    private boolean modelSwitchDispatched;
    private long modelSwitchStartedNanos;

    public PendingRemoteRestore() {
        this(System::nanoTime);
    }

    public PendingRemoteRestore(LongSupplier clockNanos) {
        this.clockNanos = Objects.requireNonNull(clockNanos, "clockNanos");
    }

    /** Queues a new deferred remote restore, replacing any previously pending restore. */
    public synchronized long begin(MrtConsoleSnapshot target, boolean shouldSwitchModel) {
        if (target == null) {
            cancel();
            return 0L;
        }
        this.activeToken = ++nextToken;
        this.snapshot = target;
        this.switchModel = shouldSwitchModel;
        this.createdNanos = clockNanos.getAsLong();
        this.modelSwitchDispatched = false;
        this.modelSwitchStartedNanos = 0L;
        return this.activeToken;
    }

    /** Cancels any pending restore immediately. */
    public synchronized void cancel() {
        this.activeToken = 0L;
        this.snapshot = null;
        this.switchModel = false;
        this.modelSwitchDispatched = false;
        this.modelSwitchStartedNanos = 0L;
    }

    /** Returns whether a restore is currently pending (and not past offline expiry). */
    public synchronized boolean isPending() {
        return pendingSnapshot() != null;
    }

    /**
     * Returns the pending snapshot while active and unexpired, or {@code null}
     * if no restore is pending or the offline wait window has already elapsed.
     */
    public synchronized MrtConsoleSnapshot pendingSnapshot() {
        if (snapshot == null) {
            return null;
        }
        if (!modelSwitchDispatched && (clockNanos.getAsLong() - createdNanos) >= OFFLINE_EXPIRY_NANOS) {
            return null;
        }
        return snapshot;
    }

    /**
     * Evaluates the latest bridge reply (including unreachable/disconnected polls)
     * and returns the next action the console should execute.
     */
    public synchronized Action advance(MrtReply reply) {
        if (snapshot == null) {
            return Action.NONE;
        }
        long now = clockNanos.getAsLong();
        boolean connected = reply != null && reply.reachable() && reply.connected() && reply.state() != null;

        if (!modelSwitchDispatched && (now - createdNanos) >= OFFLINE_EXPIRY_NANOS) {
            long tok = activeToken;
            clearLocked();
            return new Action(
                    ActionKind.EXPIRED,
                    null,
                    tok,
                    "Saved A2A restore expired after " + OFFLINE_EXPIRY_SEC + "s offline");
        }

        if (!connected) {
            return Action.NONE;
        }
        MrtState st = reply.state();
        if (st.loading()) {
            return Action.NONE;
        }

        boolean needModelSwitch = switchModel
                && !snapshot.modelName().isBlank()
                && !snapshot.modelName().equals(st.model())
                && (st.localModels().isEmpty() || st.localModels().contains(snapshot.modelName()));

        if (needModelSwitch && !modelSwitchDispatched) {
            modelSwitchDispatched = true;
            modelSwitchStartedNanos = now;
            return new Action(ActionKind.DISPATCH_MODEL_SWITCH, snapshot, activeToken, "");
        }

        if (modelSwitchDispatched && needModelSwitch) {
            if ((now - modelSwitchStartedNanos) < MODEL_SWITCH_WAIT_NANOS) {
                return Action.NONE;
            }
        }

        MrtConsoleSnapshot toApply = snapshot;
        long tok = activeToken;
        clearLocked();
        return new Action(ActionKind.APPLY_REMOTE_STATE, toApply, tok, "");
    }

    /**
     * Called when an async model-switch request for {@code token} fails: if this
     * restore is still current, consumes it and returns an apply action for the
     * remaining preset/knob/role state.
     */
    public synchronized Action onModelSwitchFailed(long token) {
        if (snapshot == null || activeToken != token) {
            return Action.NONE;
        }
        MrtConsoleSnapshot toApply = snapshot;
        clearLocked();
        return new Action(ActionKind.APPLY_REMOTE_STATE, toApply, token, "");
    }

    /** Returns {@code true} if {@code token} matches the currently pending restore. */
    public synchronized boolean isCurrent(long token) {
        return snapshot != null && activeToken == token;
    }

    private void clearLocked() {
        this.activeToken = 0L;
        this.snapshot = null;
        this.switchModel = false;
        this.modelSwitchDispatched = false;
        this.modelSwitchStartedNanos = 0L;
    }
}
