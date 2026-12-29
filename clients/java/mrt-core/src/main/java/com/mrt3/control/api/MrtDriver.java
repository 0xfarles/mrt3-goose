package com.mrt3.control.api;

import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.RejectedExecutionException;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.function.Consumer;
import java.util.function.Function;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.mrt3.control.model.MrtReply;

/**
 * Single-worker asynchronous door to {@link MrtApi}.
 *
 * <p>All HTTP requests serialize cleanly on one daemon thread and deliver
 * replies via an injected {@code deliver} executor (e.g.
 * {@code SwingUtilities::invokeLater} in {@code mrt-ui}, or
 * {@code Runnable::run} in headless apps and tests). Listener exceptions are
 * isolated so {@code onDone} callbacks (such as {@link LatestOnly} releases)
 * always execute.
 */
public final class MrtDriver implements AutoCloseable {

    private static final Logger LOG = LoggerFactory.getLogger(MrtDriver.class);

    private final MrtApi api;
    private final Consumer<Runnable> deliver;
    private final ScheduledExecutorService worker;
    private final List<Consumer<MrtReply>> listeners = new CopyOnWriteArrayList<>();

    private volatile MrtReply latestReply = MrtReply.unreachable("not polled yet");
    private ScheduledFuture<?> pollFuture;

    /** Headless / inline delivery constructor. */
    public MrtDriver(MrtApi api) {
        this(api, Runnable::run);
    }

    /** Custom delivery executor constructor (pass {@code SwingUtilities::invokeLater} from Swing). */
    public MrtDriver(MrtApi api, Consumer<Runnable> deliver) {
        this.api = api;
        this.deliver = deliver == null ? Runnable::run : deliver;
        this.worker = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "mrt-core-driver");
            t.setDaemon(true);
            return t;
        });
    }

    public void addStateListener(Consumer<MrtReply> listener) {
        if (listener != null) {
            listeners.add(listener);
        }
    }

    public void removeStateListener(Consumer<MrtReply> listener) {
        listeners.remove(listener);
    }

    public MrtReply latestReply() {
        return latestReply;
    }

    public boolean submit(Function<MrtApi, MrtReply> request, Consumer<MrtReply> onDone) {
        try {
            worker.execute(() -> runRequest(request, onDone));
            return true;
        } catch (RejectedExecutionException e) {
            return false;
        }
    }

    public boolean submit(Function<MrtApi, MrtReply> request) {
        return submit(request, null);
    }

    public synchronized void startPolling(long periodMillis) {
        if (pollFuture != null) {
            return;
        }
        long period = Math.max(100L, periodMillis);
        pollFuture = worker.scheduleWithFixedDelay(
                () -> runRequest(MrtApi::status, null),
                0L, period, TimeUnit.MILLISECONDS);
    }

    public synchronized void stopPolling() {
        if (pollFuture != null) {
            pollFuture.cancel(false);
            pollFuture = null;
        }
    }

    private void runRequest(Function<MrtApi, MrtReply> request, Consumer<MrtReply> onDone) {
        MrtReply reply;
        try {
            reply = request.apply(api);
        } catch (RuntimeException e) {
            reply = MrtReply.unreachable(e.toString());
        }
        latestReply = reply;
        MrtReply delivered = reply;
        deliver.accept(() -> {
            for (Consumer<MrtReply> listener : listeners) {
                try {
                    listener.accept(delivered);
                } catch (RuntimeException e) {
                    LOG.warn("MrtDriver state listener threw exception", e);
                }
            }
            if (onDone != null) {
                try {
                    onDone.accept(delivered);
                } catch (RuntimeException e) {
                    LOG.warn("MrtDriver onDone callback threw exception", e);
                }
            }
        });
    }

    /** Drains pending worker tasks (for tests; never call from a UI EDT). */
    public void awaitIdle() {
        try {
            worker.submit(() -> { }).get(10, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } catch (ExecutionException | TimeoutException e) {
            throw new IllegalStateException("MrtDriver did not drain", e);
        }
    }

    @Override
    public void close() {
        stopPolling();
        worker.shutdownNow();
    }
}
