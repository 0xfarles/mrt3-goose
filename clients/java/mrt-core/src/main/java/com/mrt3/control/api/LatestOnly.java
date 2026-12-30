package com.mrt3.control.api;

import java.util.function.BinaryOperator;

/**
 * Latest-value coalescer: keeps at most one request in flight and one waiting
 * value behind it (optionally merged via {@code merge}), preventing slider
 * drags or rapid LFO ticks from building up HTTP backlogs.
 *
 * <p>Thread-confined: {@link #offer} and the {@code whenAnswered} callback must
 * run on the same thread (e.g. Swing EDT or the driver delivery thread).
 */
public final class LatestOnly<T> {

    @FunctionalInterface
    public interface Sender<T> {
        boolean send(T value, Runnable whenAnswered);
    }

    private final Sender<T> sender;
    private final BinaryOperator<T> merge;
    private boolean inFlight;
    private T sent;
    private T waiting;

    public LatestOnly(Sender<T> sender) {
        this(sender, (older, newer) -> newer);
    }

    public LatestOnly(Sender<T> sender, BinaryOperator<T> merge) {
        this.sender = sender;
        this.merge = merge;
    }

    public void offer(T value) {
        if (inFlight) {
            waiting = waiting == null ? value : merge.apply(waiting, value);
            return;
        }
        inFlight = true;
        sent = value;
        if (!sender.send(value, this::answered)) {
            inFlight = false;
            waiting = null;
        }
    }

    private void answered() {
        inFlight = false;
        T next = waiting;
        waiting = null;
        if (next != null && !next.equals(sent)) {
            offer(next);
        }
    }

    public boolean busy() {
        return inFlight;
    }

    public void dropWaiting() {
        waiting = null;
    }

    /** Drops and returns the waiting coalesced value, or {@code null} if none was waiting. */
    public T takeWaiting() {
        T dropped = waiting;
        waiting = null;
        return dropped;
    }
}
