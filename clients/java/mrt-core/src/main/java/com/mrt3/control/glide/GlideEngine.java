package com.mrt3.control.glide;

import java.util.List;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.Executors;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.ScheduledFuture;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;
import java.util.function.DoubleSupplier;
import java.util.function.Supplier;

import com.mrt3.control.api.MrtDriver;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.preset.PresetLadder;
import com.mrt3.control.spi.TriggerEvent;
import com.mrt3.control.spi.TriggerTarget;

/**
 * Deterministic LFO &amp; Type-II Glide preset scheduler for Hello A2A.
 *
 * <p>Evaluates the configured {@link LfoShape} over a {@link PresetLadder}'s
 * discrete rungs or smooth interpolated stepping stones, enforces a minimum
 * dwell time ({@code minDwellSec}) plus boundary hysteresis so MRT3 always
 * settles into each musical pocket, and emits atomic {@code selectPreset}
 * commands through {@link MrtDriver}.
 */
public final class GlideEngine implements TriggerTarget, AutoCloseable {

    private static final int PREVIEW_SAMPLES = 96;
    private static final double HYSTERESIS = 0.03;

    private final MrtDriver driver;
    private final DoubleSupplier clockSeconds;
    private final Consumer<Runnable> deliver;
    private final Supplier<Set<MrtRole>> activeRolesSupplier;
    private final ScheduledExecutorService scheduler;
    private final List<Consumer<GlideSnapshot>> listeners = new CopyOnWriteArrayList<>();

    private PresetLadder ladder;
    private GlideConfig config = GlideConfig.DEFAULT;

    private boolean running;
    private boolean holding;
    private double elapsedSec;
    private double lastTickSec = Double.NaN;
    private double lastSwitchSec = Double.NEGATIVE_INFINITY;
    private double normalizedPos;
    private int activeStepIndex;
    private String activePresetId = "";

    private Random walkRng = new Random(GlideConfig.DEFAULT.randomSeed());
    private double walkPos = 0.5;
    private double[] previewCurve = new double[PREVIEW_SAMPLES];

    private ScheduledFuture<?> tickTask;

    public GlideEngine(MrtDriver driver, Supplier<Set<MrtRole>> activeRolesSupplier, Consumer<Runnable> deliver) {
        this(driver, activeRolesSupplier, () -> System.nanoTime() / 1_000_000_000.0, deliver);
    }

    public GlideEngine(
            MrtDriver driver,
            Supplier<Set<MrtRole>> activeRolesSupplier,
            DoubleSupplier clockSeconds,
            Consumer<Runnable> deliver) {
        this.driver = driver;
        this.activeRolesSupplier = activeRolesSupplier == null ? () -> null : activeRolesSupplier;
        this.clockSeconds = clockSeconds;
        this.deliver = deliver == null ? Runnable::run : deliver;
        this.scheduler = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "mrt-glide-engine");
            t.setDaemon(true);
            return t;
        });
        recomputePreviewLocked();
    }

    public void addListener(Consumer<GlideSnapshot> listener) {
        if (listener != null) {
            listeners.add(listener);
            GlideSnapshot snap = snapshot();
            deliver.accept(() -> listener.accept(snap));
        }
    }

    public void removeListener(Consumer<GlideSnapshot> listener) {
        listeners.remove(listener);
    }

    public synchronized void setLadder(PresetLadder nextLadder) {
        this.ladder = nextLadder;
        List<String> steps = stepsLocked();
        if (steps.isEmpty()) {
            this.activeStepIndex = 0;
            this.activePresetId = "";
        } else {
            this.activeStepIndex = Math.min(this.activeStepIndex, steps.size() - 1);
            this.activePresetId = steps.get(this.activeStepIndex);
        }
        recomputePreviewLocked();
        notifyListenersLocked();
    }

    public synchronized PresetLadder ladder() {
        return ladder;
    }

    public synchronized void setConfig(GlideConfig nextConfig) {
        if (nextConfig == null) {
            return;
        }
        boolean shapeChanged = nextConfig.shape() != this.config.shape()
                || nextConfig.randomSeed() != this.config.randomSeed();
        this.config = nextConfig;
        if (shapeChanged) {
            this.walkRng = new Random(nextConfig.randomSeed());
            this.walkPos = 0.5;
        }
        recomputePreviewLocked();
        notifyListenersLocked();
    }

    public synchronized GlideConfig config() {
        return config;
    }

    public synchronized void start() {
        if (stepsLocked().isEmpty()) {
            return;
        }
        double now = clockSeconds.getAsDouble();
        this.running = true;
        this.holding = false;
        this.lastTickSec = now;
        ensureTickScheduledLocked();
        evaluateAndDispatchLocked(now, true);
        notifyListenersLocked();
    }

    public synchronized void stop() {
        this.running = false;
        this.holding = false;
        this.lastTickSec = Double.NaN;
        cancelTickLocked();
        notifyListenersLocked();
    }

    public synchronized void toggleHold() {
        if (!running) {
            return;
        }
        this.holding = !this.holding;
        this.lastTickSec = clockSeconds.getAsDouble();
        notifyListenersLocked();
    }

    public synchronized void setHolding(boolean hold) {
        if (!running) {
            return;
        }
        this.holding = hold;
        this.lastTickSec = clockSeconds.getAsDouble();
        notifyListenersLocked();
    }

    public synchronized void resetHome() {
        this.elapsedSec = 0.0;
        this.walkRng = new Random(config.randomSeed());
        this.walkPos = 0.5;
        this.lastSwitchSec = Double.NEGATIVE_INFINITY;
        double now = clockSeconds.getAsDouble();
        this.lastTickSec = now;
        evaluateAndDispatchLocked(now, running);
        notifyListenersLocked();
    }

    /** Manually steps the playhead up or down by {@code deltaSteps} and immediately dispatches. */
    public synchronized void nudge(int deltaSteps) {
        List<String> steps = stepsLocked();
        if (steps.isEmpty()) {
            return;
        }
        int nextIdx = Math.max(0, Math.min(steps.size() - 1, activeStepIndex + deltaSteps));
        this.activeStepIndex = nextIdx;
        this.normalizedPos = steps.size() == 1 ? 0.0 : (double) nextIdx / (steps.size() - 1);
        this.walkPos = this.normalizedPos;
        this.lastSwitchSec = clockSeconds.getAsDouble();
        dispatchStepLocked(steps.get(nextIdx));
        notifyListenersLocked();
    }

    /** Jump directly to a discrete rung index (0-based) on the current ladder. */
    public synchronized void jumpToRung(int rungIndex) {
        if (ladder == null || ladder.rungs().isEmpty()) {
            return;
        }
        int clamped = Math.max(0, Math.min(ladder.rungs().size() - 1, rungIndex));
        var rung = ladder.rungs().get(clamped);
        this.normalizedPos = rung.energy();
        this.walkPos = rung.energy();
        List<String> steps = stepsLocked();
        if (!steps.isEmpty()) {
            this.activeStepIndex = Math.max(0, Math.min(steps.size() - 1,
                    (int) Math.round(rung.energy() * (steps.size() - 1))));
        }
        this.lastSwitchSec = clockSeconds.getAsDouble();
        dispatchStepLocked(rung.presetId());
        notifyListenersLocked();
    }

    /**
     * Advances the engine to the current {@code clockSeconds} value. Called
     * automatically at 10 Hz when running, and callable directly in unit tests
     * with a deterministic clock.
     */
    public synchronized void tick() {
        if (!running) {
            return;
        }
        double now = clockSeconds.getAsDouble();
        if (Double.isNaN(lastTickSec)) {
            lastTickSec = now;
        }
        double dt = Math.max(0.0, now - lastTickSec);
        lastTickSec = now;
        if (!holding) {
            elapsedSec += dt;
            if (config.shape() == LfoShape.RANDOM_WALK && dt > 0.0) {
                double stepScale = Math.sqrt(dt / Math.max(1.0, config.periodSec())) * 0.85;
                double meanPull = (0.5 - walkPos) * 0.08 * dt;
                walkPos = Math.max(0.0, Math.min(1.0, walkPos + meanPull + walkRng.nextGaussian() * stepScale));
            }
            evaluateAndDispatchLocked(now, false);
        }
        notifyListenersLocked();
    }

    @Override
    public void onTrigger(TriggerEvent event) {
        if (event == null) {
            return;
        }
        switch (event.kind()) {
            case NEXT_RUNG -> nudge(1);
            case PREV_RUNG -> nudge(-1);
            case JUMP_RUNG -> jumpToRung(event.index());
            case TOGGLE_GLIDE -> {
                synchronized (this) {
                    if (running) {
                        stop();
                    } else {
                        start();
                    }
                }
            }
            case HOLD_GLIDE -> toggleHold();
            case TOGGLE_PLAY -> {
                var latest = driver.latestReply();
                boolean playing = latest != null && latest.state() != null && latest.state().playing();
                driver.submit(playing ? com.mrt3.control.api.MrtApi::stop : com.mrt3.control.api.MrtApi::play);
            }
            case SET_ENERGY -> setDirectEnergy(event.value());
        }
    }

    private synchronized void setDirectEnergy(double energy) {
        List<String> steps = stepsLocked();
        if (steps.isEmpty()) {
            return;
        }
        double clamped = Math.max(0.0, Math.min(1.0, energy));
        this.normalizedPos = clamped;
        int idx = (int) Math.round(clamped * (steps.size() - 1));
        double now = clockSeconds.getAsDouble();
        if (idx != activeStepIndex && (now - lastSwitchSec) >= config.minDwellSec()) {
            activeStepIndex = idx;
            lastSwitchSec = now;
            dispatchStepLocked(steps.get(idx));
        }
        notifyListenersLocked();
    }

    public synchronized GlideSnapshot snapshot() {
        List<String> steps = stepsLocked();
        double now = clockSeconds.getAsDouble();
        double sinceSwitch = Double.isFinite(lastSwitchSec) ? Math.max(0.0, now - lastSwitchSec) : 0.0;
        String rungLabel = ladder == null ? "" : ladder.nearestRungLabel(normalizedPos);
        return new GlideSnapshot(
                running,
                holding,
                config,
                normalizedPos,
                activeStepIndex,
                steps.size(),
                activePresetId,
                rungLabel,
                elapsedSec,
                sinceSwitch,
                previewCurve);
    }

    @Override
    public void close() {
        stop();
        scheduler.shutdownNow();
    }

    // -------------------------------------------------------------- internals

    private void evaluateAndDispatchLocked(double nowSec, boolean forceDispatch) {
        List<String> steps = stepsLocked();
        if (steps.isEmpty()) {
            return;
        }
        double raw = config.shape() == LfoShape.RANDOM_WALK
                ? walkPos
                : config.shape().evaluate(elapsedSec, config.periodSec());
        double mapped = config.minPos() + raw * (config.maxPos() - config.minPos());
        this.normalizedPos = Math.max(0.0, Math.min(1.0, mapped));

        int n = steps.size();
        int targetIdx = n == 1 ? 0 : (int) Math.round(normalizedPos * (n - 1));
        targetIdx = Math.max(0, Math.min(n - 1, targetIdx));

        if (!forceDispatch && targetIdx != activeStepIndex) {
            // Apply boundary hysteresis so noise right near a midpoint doesn't ping-pong
            double currentCenter = n == 1 ? 0.0 : (double) activeStepIndex / (n - 1);
            double halfBin = n == 1 ? 1.0 : 0.5 / (n - 1);
            if (Math.abs(normalizedPos - currentCenter) < halfBin + HYSTERESIS) {
                return;
            }
            if ((nowSec - lastSwitchSec) < config.minDwellSec()) {
                return;
            }
        }

        if (forceDispatch || targetIdx != activeStepIndex || !steps.get(targetIdx).equals(activePresetId)) {
            this.activeStepIndex = targetIdx;
            this.lastSwitchSec = nowSec;
            dispatchStepLocked(steps.get(targetIdx));
        }
    }

    private void dispatchStepLocked(String presetId) {
        this.activePresetId = presetId;
        if (driver == null || presetId == null || presetId.isBlank()) {
            return;
        }
        Set<MrtRole> pinned = config.pinRoles() ? activeRolesSupplier.get() : null;
        driver.submit(api -> api.selectPreset(presetId, pinned));
    }

    private List<String> stepsLocked() {
        return ladder == null ? List.of() : ladder.effectiveSteps(config.useGlideStones());
    }

    private void recomputePreviewLocked() {
        double[] curve = new double[PREVIEW_SAMPLES];
        if (config.shape() == LfoShape.RANDOM_WALK) {
            Random previewRng = new Random(config.randomSeed());
            double pos = 0.5;
            double dt = config.periodSec() / PREVIEW_SAMPLES;
            double stepScale = Math.sqrt(dt / Math.max(1.0, config.periodSec())) * 0.85;
            for (int i = 0; i < PREVIEW_SAMPLES; i++) {
                curve[i] = config.minPos() + pos * (config.maxPos() - config.minPos());
                pos = Math.max(0.0, Math.min(1.0,
                        pos + (0.5 - pos) * 0.08 * dt + previewRng.nextGaussian() * stepScale));
            }
        } else {
            for (int i = 0; i < PREVIEW_SAMPLES; i++) {
                double t = (config.periodSec() * i) / (PREVIEW_SAMPLES - 1);
                double raw = config.shape().evaluate(t, config.periodSec());
                curve[i] = config.minPos() + raw * (config.maxPos() - config.minPos());
            }
        }
        this.previewCurve = curve;
    }

    private void ensureTickScheduledLocked() {
        if (tickTask != null && !tickTask.isCancelled()) {
            return;
        }
        tickTask = scheduler.scheduleAtFixedRate(this::tick, 100L, 100L, TimeUnit.MILLISECONDS);
    }

    private void cancelTickLocked() {
        if (tickTask != null) {
            tickTask.cancel(false);
            tickTask = null;
        }
    }

    private void notifyListenersLocked() {
        if (listeners.isEmpty()) {
            return;
        }
        GlideSnapshot snap = snapshot();
        deliver.accept(() -> {
            for (Consumer<GlideSnapshot> listener : listeners) {
                listener.accept(snap);
            }
        });
    }
}
