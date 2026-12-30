package com.mrt3.control.glide;

import java.util.List;
import java.util.Objects;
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

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.mrt3.control.api.LatestOnly;
import com.mrt3.control.api.MrtApi;
import com.mrt3.control.api.MrtDriver;
import com.mrt3.control.model.MrtReply;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.preset.PresetLadder;
import com.mrt3.control.spi.TriggerEvent;
import com.mrt3.control.spi.TriggerTarget;

/**
 * Deterministic LFO &amp; Type-II Glide preset scheduler for Hello A2A.
 *
 * <p>Key guarantees:
 * <ul>
 *   <li>Accumulates continuous cycle {@code phase} so changing {@code periodSec}
 *       mid-glide bends tempo seamlessly with zero position jump.</li>
 *   <li>Resets one-shot ramps ({@link LfoShape#RAMP_UP}, {@link LfoShape#RAMP_DOWN})
 *       on {@link #start()} so consecutive builds/releases always run cleanly.</li>
 *   <li>Holds manual rung/step moves during active glide for {@value #MANUAL_HOLD_SEC} s,
 *       then eases smoothly back to the LFO over {@value #MANUAL_EASE_SEC} s.</li>
 *   <li>Coalesces preset dispatches via {@link LatestOnly}, inspects {@link MrtReply}
 *       (clearing {@code activePresetId} on failure/non-apply), and invokes external
 *       suppliers and listeners strictly outside {@code synchronized (this)}.</li>
 * </ul>
 */
public final class GlideEngine implements TriggerTarget, AutoCloseable {

    private static final Logger LOG = LoggerFactory.getLogger(GlideEngine.class);
    private static final int PREVIEW_SAMPLES = 96;
    private static final double HYSTERESIS = 0.03;

    public static final double MANUAL_HOLD_SEC = 20.0;
    public static final double MANUAL_EASE_SEC = 8.0;

    private record PresetDispatch(String presetId, boolean pinRoles, boolean takeover, String owner) {
    }

    private final MrtDriver driver;
    private final DoubleSupplier clockSeconds;
    private final Consumer<Runnable> deliver;
    @SuppressWarnings("unused")
    private final Supplier<Set<MrtRole>> activeRolesSupplier;
    private final ScheduledExecutorService scheduler;
    private final List<Consumer<GlideSnapshot>> listeners = new CopyOnWriteArrayList<>();

    private final Object dispatchLock = new Object();
    private final LatestOnly<PresetDispatch> presetCoalescer;

    private PresetLadder ladder;
    private GlideConfig config = GlideConfig.DEFAULT;

    private boolean running;
    private boolean holding;
    private double elapsedSec;
    private double phase;
    private int previewCycle;
    private double lastTickSec = Double.NaN;
    private double lastSwitchSec = Double.NEGATIVE_INFINITY;
    private double normalizedPos;
    private int activeStepIndex;
    private String activePresetId = "";

    private long ownedPromptEpoch;
    private boolean hasOwnedPromptEpoch;
    private boolean nextTickRequiresTakeover;
    private String supersededByOwner = "";
    private String failedPresetId = "";
    private double lastFailedAtSec = Double.NEGATIVE_INFINITY;
    private long dispatchSeq;

    private boolean manualOverrideActive;
    private double manualOverridePos;
    private double manualHoldUntilSec;
    private double manualEaseEndSec;

    private boolean transitionActive;
    private double transitionStartPos;
    private double transitionStartSec;
    private double transitionEndSec;

    private boolean rungWalkActive;
    private int rungWalkStartStep;
    private int rungWalkTargetStep;
    private String rungWalkTargetPresetId = "";
    private double rungWalkStartSec;
    private double rungWalkEndSec;
    private boolean rungWalkEngageManualOnFinish;

    private double pendingEnergyTarget = Double.NaN;
    private ScheduledFuture<?> energyFlushTask;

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
        this.presetCoalescer = new LatestOnly<>(
                this::sendCoalescedPreset,
                (older, newer) -> new PresetDispatch(
                        newer.presetId(),
                        newer.pinRoles(),
                        older.takeover() || newer.takeover(),
                        newer.takeover() ? newer.owner() : older.owner()));
        recomputePreviewLocked();
    }

    public void addListener(Consumer<GlideSnapshot> listener) {
        if (listener != null) {
            listeners.add(listener);
            GlideSnapshot snap = snapshot();
            deliver.accept(() -> {
                try {
                    listener.accept(snap);
                } catch (RuntimeException e) {
                    LOG.warn("GlideEngine listener threw on register", e);
                }
            });
        }
    }

    public void removeListener(Consumer<GlideSnapshot> listener) {
        listeners.remove(listener);
    }

    public void setLadder(PresetLadder nextLadder) {
        GlideSnapshot snap;
        synchronized (this) {
            boolean changed = !Objects.equals(
                    this.ladder == null ? null : this.ladder.id(),
                    nextLadder == null ? null : nextLadder.id());
            this.ladder = nextLadder;
            List<String> steps = stepsLocked();
            if (steps.isEmpty()) {
                this.activeStepIndex = 0;
                this.activePresetId = "";
            } else if (changed) {
                // Clear activePresetId so the new ladder's first step always dispatches
                this.activeStepIndex = 0;
                this.activePresetId = "";
                this.manualOverrideActive = false;
                this.transitionActive = false;
                this.rungWalkActive = false;
                if (!running) {
                    cancelTickLocked();
                }
                this.pendingEnergyTarget = Double.NaN;
            } else {
                this.activeStepIndex = Math.min(this.activeStepIndex, steps.size() - 1);
            }
            recomputePreviewLocked();
            snap = snapshotLocked();
        }
        deliverSnapshot(snap);
    }

    public synchronized PresetLadder ladder() {
        return ladder;
    }

    public void setConfig(GlideConfig nextConfig) {
        if (nextConfig == null) {
            return;
        }
        GlideSnapshot snap;
        synchronized (this) {
            boolean shapeChanged = nextConfig.shape() != this.config.shape()
                    || nextConfig.randomSeed() != this.config.randomSeed();
            boolean boundsChanged = Math.abs(nextConfig.minPos() - this.config.minPos()) > 1e-6
                    || Math.abs(nextConfig.maxPos() - this.config.maxPos()) > 1e-6;
            double prevPos = this.normalizedPos;
            this.config = nextConfig;
            if (shapeChanged) {
                this.walkRng = new Random(nextConfig.randomSeed());
                this.walkPos = 0.5;
                if (nextConfig.shape().isOneShotRamp()) {
                    this.previewCycle = 0;
                }
            }
            if (!nextConfig.smoothTransitions()) {
                this.transitionActive = false;
                if (this.rungWalkActive) {
                    this.rungWalkActive = false;
                    if (!running) {
                        cancelTickLocked();
                    }
                }
            } else if (running && (shapeChanged || boundsChanged) && !manualOverrideActive) {
                engageTransitionLocked(clockSeconds.getAsDouble(), prevPos, nextConfig.transitionSec());
            }
            recomputePreviewLocked();
            snap = snapshotLocked();
        }
        deliverSnapshot(snap);
    }

    public synchronized GlideConfig config() {
        return config;
    }

    public void start() {
        PresetDispatch dispatch;
        GlideSnapshot snap;
        synchronized (this) {
            if (stepsLocked().isEmpty()) {
                return;
            }
            double now = clockSeconds.getAsDouble();
            double prevPos = this.normalizedPos;
            boolean hadActivePreset = !this.activePresetId.isBlank();
            if (config.shape().isOneShotRamp()) {
                // Always restart Build/Release one-shot ramps cleanly from t = 0
                this.elapsedSec = 0.0;
                this.phase = 0.0;
                this.previewCycle = 0;
                this.lastSwitchSec = Double.NEGATIVE_INFINITY;
                recomputePreviewLocked();
            }
            this.manualOverrideActive = false;
            this.rungWalkActive = false;
            this.pendingEnergyTarget = Double.NaN;
            this.running = true;
            this.holding = false;
            this.supersededByOwner = "";
            this.failedPresetId = "";
            this.lastTickSec = now;
            ensureTickScheduledLocked();
            double targetPos0 = evaluateRawLfoPosLocked();
            if (config.smoothTransitions() && hadActivePreset && Math.abs(targetPos0 - prevPos) > 0.05) {
                engageTransitionLocked(now, prevPos, config.transitionSec());
                this.nextTickRequiresTakeover = true;
                dispatch = evaluateAndDispatchLocked(now, false, true);
            } else {
                this.transitionActive = false;
                dispatch = evaluateAndDispatchLocked(now, true, true);
            }
            snap = snapshotLocked();
        }
        dispatchOutsideLock(dispatch);
        deliverSnapshot(snap);
    }

    public void stop() {
        GlideSnapshot snap;
        synchronized (this) {
            this.running = false;
            this.holding = false;
            this.manualOverrideActive = false;
            this.transitionActive = false;
            this.rungWalkActive = false;
            this.supersededByOwner = "";
            this.failedPresetId = "";
            this.nextTickRequiresTakeover = false;
            this.lastTickSec = Double.NaN;
            cancelTickLocked();
            snap = snapshotLocked();
        }
        synchronized (dispatchLock) {
            presetCoalescer.dropWaiting();
        }
        deliverSnapshot(snap);
    }

    public void toggleHold() {
        GlideSnapshot snap;
        synchronized (this) {
            if (!running) {
                return;
            }
            this.holding = !this.holding;
            if (!this.holding && !this.supersededByOwner.isBlank()) {
                this.supersededByOwner = "";
                this.nextTickRequiresTakeover = true;
            }
            this.lastTickSec = clockSeconds.getAsDouble();
            snap = snapshotLocked();
        }
        deliverSnapshot(snap);
    }

    public void setHolding(boolean hold) {
        GlideSnapshot snap;
        synchronized (this) {
            if (!running) {
                return;
            }
            this.holding = hold;
            if (!this.holding && !this.supersededByOwner.isBlank()) {
                this.supersededByOwner = "";
                this.nextTickRequiresTakeover = true;
            }
            this.lastTickSec = clockSeconds.getAsDouble();
            snap = snapshotLocked();
        }
        deliverSnapshot(snap);
    }

    public void resetHome() {
        PresetDispatch dispatch;
        GlideSnapshot snap;
        synchronized (this) {
            double prevPos = this.normalizedPos;
            this.elapsedSec = 0.0;
            this.phase = 0.0;
            this.previewCycle = 0;
            this.walkRng = new Random(config.randomSeed());
            this.walkPos = 0.5;
            this.manualOverrideActive = false;
            this.rungWalkActive = false;
            this.pendingEnergyTarget = Double.NaN;
            this.supersededByOwner = "";
            this.failedPresetId = "";
            double now = clockSeconds.getAsDouble();
            this.lastTickSec = now;
            recomputePreviewLocked();
            double homePos = evaluateRawLfoPosLocked();
            if (running && config.smoothTransitions() && Math.abs(homePos - prevPos) > 0.05) {
                engageTransitionLocked(now, prevPos, config.transitionSec());
                this.nextTickRequiresTakeover = true;
                dispatch = evaluateAndDispatchLocked(now, false, true);
            } else {
                this.transitionActive = false;
                this.lastSwitchSec = Double.NEGATIVE_INFINITY;
                dispatch = evaluateAndDispatchLocked(now, running, running);
            }
            snap = snapshotLocked();
        }
        dispatchOutsideLock(dispatch);
        deliverSnapshot(snap);
    }

    /** Manually steps the playhead up or down by {@code deltaSteps} and immediately dispatches. */
    public void nudge(int deltaSteps) {
        PresetDispatch dispatch;
        GlideSnapshot snap;
        synchronized (this) {
            List<String> steps = stepsLocked();
            if (steps.isEmpty()) {
                return;
            }
            int nextIdx = Math.max(0, Math.min(steps.size() - 1, activeStepIndex + deltaSteps));
            this.activeStepIndex = nextIdx;
            this.normalizedPos = steps.size() == 1 ? 0.0 : (double) nextIdx / (steps.size() - 1);
            this.walkPos = this.normalizedPos;
            double now = clockSeconds.getAsDouble();
            this.lastSwitchSec = now;
            this.pendingEnergyTarget = Double.NaN;
            this.transitionActive = false;
            this.rungWalkActive = false;
            this.holding = false;
            if (!running) {
                cancelTickLocked();
            }
            if (running) {
                engageManualOverrideLocked(now, this.normalizedPos);
            }
            dispatch = markDispatchLocked(steps.get(nextIdx), true, "ladder");
            snap = snapshotLocked();
        }
        dispatchOutsideLock(dispatch);
        deliverSnapshot(snap);
    }

    /**
     * Moves to a discrete rung index (0-based) on the current ladder. When
     * {@link GlideConfig#smoothTransitions()} and {@link GlideConfig#useGlideStones()}
     * are enabled and the ladder has intermediate SLERP stepping stones between the
     * current position and the target rung, walks smoothly across those stepping
     * stones over {@link GlideConfig#transitionSec()}; otherwise jumps immediately.
     */
    public void jumpToRung(int rungIndex) {
        jumpToRung(rungIndex, "ladder");
    }

    /** Moves to a discrete rung index with an explicit bridge takeover {@code owner} label. */
    public void jumpToRung(int rungIndex, String owner) {
        String resolvedOwner = (owner == null || owner.isBlank()) ? "ladder" : owner.trim();
        PresetDispatch dispatch;
        GlideSnapshot snap;
        synchronized (this) {
            if (ladder == null || rungIndex < 0 || rungIndex >= ladder.rungs().size()) {
                return;
            }
            var rung = ladder.rungs().get(rungIndex);
            List<String> steps = stepsLocked();
            int mappedStep = ladder.stepIndexForRung(rungIndex, config.useGlideStones());
            int targetStep = steps.isEmpty() ? 0 : Math.max(0, Math.min(steps.size() - 1, mappedStep));
            double now = clockSeconds.getAsDouble();
            this.pendingEnergyTarget = Double.NaN;
            this.transitionActive = false;
            this.holding = false;

            boolean canWalkStones = config.smoothTransitions()
                    && config.useGlideStones()
                    && steps.size() >= 3
                    && !activePresetId.isBlank()
                    && Math.abs(targetStep - activeStepIndex) >= 2;

            if (canWalkStones) {
                int firstDir = Integer.compare(targetStep, activeStepIndex);
                int firstStep = activeStepIndex + firstDir;
                this.rungWalkActive = true;
                this.rungWalkStartStep = activeStepIndex;
                this.rungWalkTargetStep = targetStep;
                this.rungWalkTargetPresetId = rung.presetId();
                this.rungWalkStartSec = now;
                this.rungWalkEndSec = now + config.transitionSec();
                this.rungWalkEngageManualOnFinish = running;
                this.activeStepIndex = firstStep;
                this.normalizedPos = (double) firstStep / (steps.size() - 1);
                this.walkPos = this.normalizedPos;
                this.lastSwitchSec = now;
                if (running) {
                    engageManualOverrideLocked(now, this.normalizedPos);
                }
                ensureTickScheduledLocked();
                dispatch = markDispatchLocked(steps.get(firstStep), true, resolvedOwner);
            } else {
                this.rungWalkActive = false;
                if (!running) {
                    cancelTickLocked();
                }
                if (!steps.isEmpty()) {
                    this.activeStepIndex = targetStep;
                    this.normalizedPos = steps.size() == 1
                            ? rung.energy()
                            : (double) this.activeStepIndex / (steps.size() - 1);
                } else {
                    this.normalizedPos = rung.energy();
                }
                this.walkPos = this.normalizedPos;
                this.lastSwitchSec = now;
                if (running) {
                    engageManualOverrideLocked(now, this.normalizedPos);
                }
                dispatch = markDispatchLocked(rung.presetId(), true, resolvedOwner);
            }
            snap = snapshotLocked();
        }
        dispatchOutsideLock(dispatch);
        deliverSnapshot(snap);
    }

    /** Steps up or down by discrete ladder rungs (distinct from fine stone {@link #nudge}). */
    public void stepRung(int deltaRungs) {
        int targetRung;
        synchronized (this) {
            if (ladder == null || ladder.rungs().isEmpty()) {
                return;
            }
            int cur = ladder.nearestRungIndex(normalizedPos);
            if (cur < 0) {
                cur = 0;
            }
            targetRung = Math.max(0, Math.min(ladder.rungs().size() - 1, cur + deltaRungs));
        }
        jumpToRung(targetRung);
    }

    /**
     * Advances the engine to the current {@code clockSeconds} value. Called
     * automatically at 10 Hz when running, and callable directly in unit tests
     * with a deterministic clock.
     */
    public void tick() {
        PresetDispatch dispatch = null;
        GlideSnapshot snap = null;
        synchronized (this) {
            double now = clockSeconds.getAsDouble();
            if (!Double.isNaN(pendingEnergyTarget)
                    && (now - lastSwitchSec) >= config.minDwellSec()) {
                double target = pendingEnergyTarget;
                pendingEnergyTarget = Double.NaN;
                dispatch = applyEnergyLocked(target, now);
                snap = snapshotLocked();
            }
            if (rungWalkActive) {
                PresetDispatch walkDispatch = tickRungWalkLocked(now);
                if (walkDispatch != null) {
                    dispatch = walkDispatch;
                }
                if (!rungWalkActive && !running) {
                    cancelTickLocked();
                }
                snap = snapshotLocked();
            }
            if (running) {
                if (Double.isNaN(lastTickSec)) {
                    lastTickSec = now;
                }
                double dt = Math.max(0.0, now - lastTickSec);
                lastTickSec = now;
                if (!holding && !rungWalkActive) {
                    elapsedSec += dt;
                    double p = Math.max(1.0, config.periodSec());
                    phase += dt / p;
                    if (!config.shape().isOneShotRamp()) {
                        int nextCycle = (int) Math.floor(phase);
                        if (nextCycle != previewCycle) {
                            previewCycle = nextCycle;
                            recomputePreviewLocked();
                        }
                    }
                    if (config.shape() == LfoShape.RANDOM_WALK && dt > 0.0) {
                        double stepScale = Math.sqrt(dt / p) * 0.85;
                        double meanPull = (0.5 - walkPos) * 0.08 * dt;
                        walkPos = Math.max(0.0, Math.min(1.0,
                                walkPos + meanPull + walkRng.nextGaussian() * stepScale));
                    }
                    PresetDispatch lfoDispatch = evaluateAndDispatchLocked(now, false, false);
                    if (lfoDispatch != null) {
                        dispatch = lfoDispatch;
                    }
                }
                snap = snapshotLocked();
            }
        }
        dispatchOutsideLock(dispatch);
        if (snap != null) {
            deliverSnapshot(snap);
        }
    }

    @Override
    public void onTrigger(TriggerEvent event) {
        if (event == null) {
            return;
        }
        switch (event.kind()) {
            case NEXT_RUNG -> stepRung(1);
            case PREV_RUNG -> stepRung(-1);
            case NEXT_STEP -> nudge(1);
            case PREV_STEP -> nudge(-1);
            case JUMP_RUNG -> jumpToRung(event.index());
            case TOGGLE_GLIDE -> {
                boolean wasRunning;
                synchronized (this) {
                    wasRunning = running;
                }
                if (wasRunning) {
                    stop();
                } else {
                    start();
                }
            }
            case HOLD_GLIDE -> toggleHold();
            case HOLD_ON -> setHolding(true);
            case HOLD_OFF -> setHolding(false);
            case TOGGLE_PLAY -> {
                var latest = driver == null ? null : driver.latestReply();
                boolean playing = latest != null && latest.state() != null && latest.state().playing();
                if (driver != null) {
                    driver.submit(playing ? MrtApi::stop : MrtApi::play);
                }
            }
            case SET_ENERGY -> setDirectEnergy(event.value());
        }
    }

    private void setDirectEnergy(double energy) {
        PresetDispatch dispatch = null;
        GlideSnapshot snap;
        synchronized (this) {
            List<String> steps = stepsLocked();
            if (steps.isEmpty()) {
                return;
            }
            double clamped = Math.max(0.0, Math.min(1.0, energy));
            double now = clockSeconds.getAsDouble();
            this.normalizedPos = clamped;
            this.transitionActive = false;
            this.rungWalkActive = false;
            if (running) {
                engageManualOverrideLocked(now, clamped);
            }
            int idx = (int) Math.round(clamped * (steps.size() - 1));
            if (idx == activeStepIndex && steps.get(idx).equals(activePresetId)) {
                this.pendingEnergyTarget = Double.NaN;
            } else if ((now - lastSwitchSec) >= config.minDwellSec()) {
                this.pendingEnergyTarget = Double.NaN;
                dispatch = applyEnergyLocked(clamped, now);
            } else {
                // Save trailing energy target so final pedal resting position is never lost
                this.pendingEnergyTarget = clamped;
                long delayMs = Math.max(25L,
                        (long) Math.ceil((config.minDwellSec() - (now - lastSwitchSec)) * 1000.0) + 15L);
                scheduleEnergyFlushLocked(delayMs);
            }
            snap = snapshotLocked();
        }
        dispatchOutsideLock(dispatch);
        deliverSnapshot(snap);
    }

    public synchronized GlideSnapshot snapshot() {
        return snapshotLocked();
    }

    /**
     * Monotonic counter incremented on every actual bridge preset dispatch
     * (never by {@link #markActivePreset(String)} or configuration changes).
     */
    public synchronized long dispatchSeq() {
        return dispatchSeq;
    }

    /**
     * Marks {@code presetId} as the engine's active preset (and aligns
     * {@code activeStepIndex} / {@code normalizedPos} when it appears in the
     * current ladder) WITHOUT dispatching anything to Hello A2A (Review 3,
     * Q2.2 invariant 2).
     */
    public void markActivePreset(String presetId) {
        GlideSnapshot snap;
        synchronized (this) {
            String cleanId = presetId == null ? "" : presetId.trim();
            this.activePresetId = cleanId;
            this.rungWalkActive = false;
            this.transitionActive = false;
            this.pendingEnergyTarget = Double.NaN;
            this.failedPresetId = "";
            if (!running) {
                cancelTickLocked();
            }
            if (!cleanId.isBlank() && ladder != null) {
                List<String> steps = stepsLocked();
                int stepIdx = steps.indexOf(cleanId);
                if (stepIdx >= 0) {
                    this.activeStepIndex = stepIdx;
                    this.normalizedPos = steps.size() <= 1
                            ? 0.0
                            : (double) stepIdx / (steps.size() - 1);
                    this.walkPos = this.normalizedPos;
                } else {
                    var rungs = ladder.rungs();
                    for (int r = 0; r < rungs.size(); r++) {
                        if (cleanId.equals(rungs.get(r).presetId())) {
                            int mapped = ladder.stepIndexForRung(r, config.useGlideStones());
                            if (!steps.isEmpty()) {
                                this.activeStepIndex = Math.max(0, Math.min(steps.size() - 1, mapped));
                                this.normalizedPos = steps.size() == 1
                                        ? rungs.get(r).energy()
                                        : (double) this.activeStepIndex / (steps.size() - 1);
                            } else {
                                this.normalizedPos = rungs.get(r).energy();
                            }
                            this.walkPos = this.normalizedPos;
                            break;
                        }
                    }
                }
            }
            snap = snapshotLocked();
        }
        deliverSnapshot(snap);
    }

    @Override
    public void close() {
        stop();
        synchronized (this) {
            if (energyFlushTask != null) {
                energyFlushTask.cancel(false);
                energyFlushTask = null;
            }
        }
        synchronized (dispatchLock) {
            presetCoalescer.dropWaiting();
        }
        scheduler.shutdownNow();
    }

    // -------------------------------------------------------------- internals

    private void safeTick() {
        try {
            tick();
        } catch (Throwable t) {
            LOG.warn("GlideEngine tick threw unexpectedly", t);
        }
    }

    private void engageManualOverrideLocked(double nowSec, double targetPos) {
        this.manualOverrideActive = true;
        this.transitionActive = false;
        this.manualOverridePos = Math.max(0.0, Math.min(1.0, targetPos));
        this.manualHoldUntilSec = nowSec + MANUAL_HOLD_SEC;
        this.manualEaseEndSec = this.manualHoldUntilSec + MANUAL_EASE_SEC;
    }

    private void engageTransitionLocked(double nowSec, double fromPos, double durationSec) {
        this.transitionActive = true;
        this.transitionStartPos = Math.max(0.0, Math.min(1.0, fromPos));
        this.transitionStartSec = nowSec;
        this.transitionEndSec = nowSec + Math.max(0.5, durationSec);
    }

    private double evaluateRawLfoPosLocked() {
        double raw = config.shape() == LfoShape.RANDOM_WALK
                ? walkPos
                : config.shape().evaluatePhase(phase);
        return Math.max(0.0, Math.min(1.0, config.minPos() + raw * (config.maxPos() - config.minPos())));
    }

    private PresetDispatch tickRungWalkLocked(double nowSec) {
        List<String> steps = stepsLocked();
        if (!rungWalkActive || steps.isEmpty()) {
            this.rungWalkActive = false;
            return null;
        }
        int lastIdx = steps.size() - 1;
        int clampedTarget = Math.max(0, Math.min(lastIdx, rungWalkTargetStep));
        boolean finished = nowSec >= rungWalkEndSec;
        double u = finished
                ? 1.0
                : Math.max(0.0, Math.min(1.0,
                        (nowSec - rungWalkStartSec) / Math.max(0.1, rungWalkEndSec - rungWalkStartSec)));
        double blend = finished ? 1.0 : (0.5 - 0.5 * Math.cos(Math.PI * u));
        double exactStep = rungWalkStartStep + (clampedTarget - rungWalkStartStep) * blend;
        int nextStep = finished ? clampedTarget : Math.max(0, Math.min(lastIdx, (int) Math.round(exactStep)));

        // Never move backward relative to walk direction
        int dir = Integer.compare(clampedTarget, rungWalkStartStep);
        if (dir > 0) {
            nextStep = Math.max(activeStepIndex, nextStep);
        } else if (dir < 0) {
            nextStep = Math.min(activeStepIndex, nextStep);
        }

        this.normalizedPos = lastIdx == 0 ? 0.0 : (double) nextStep / lastIdx;
        this.walkPos = this.normalizedPos;

        if (finished) {
            this.rungWalkActive = false;
            this.activeStepIndex = clampedTarget;
            this.normalizedPos = lastIdx == 0 ? 0.0 : (double) clampedTarget / lastIdx;
            this.walkPos = this.normalizedPos;
            this.lastSwitchSec = nowSec;
            if (rungWalkEngageManualOnFinish && running) {
                engageManualOverrideLocked(nowSec, this.normalizedPos);
            }
            String finalId = (rungWalkTargetPresetId != null && !rungWalkTargetPresetId.isBlank())
                    ? rungWalkTargetPresetId
                    : steps.get(clampedTarget);
            if (!finalId.equals(activePresetId)) {
                return markDispatchLocked(finalId, false, "ladder");
            }
            return null;
        }

        if (nextStep != activeStepIndex) {
            this.activeStepIndex = nextStep;
            this.lastSwitchSec = nowSec;
            if (running) {
                this.manualOverridePos = this.normalizedPos;
            }
            String stoneId = steps.get(nextStep);
            if (!stoneId.equals(activePresetId)) {
                return markDispatchLocked(stoneId, false, "ladder");
            }
        }
        return null;
    }

    private PresetDispatch applyEnergyLocked(double clampedEnergy, double nowSec) {
        List<String> steps = stepsLocked();
        if (steps.isEmpty()) {
            return null;
        }
        this.normalizedPos = clampedEnergy;
        int idx = (int) Math.round(clampedEnergy * (steps.size() - 1));
        if (idx != activeStepIndex || !steps.get(idx).equals(activePresetId)) {
            this.activeStepIndex = idx;
            this.lastSwitchSec = nowSec;
            return markDispatchLocked(steps.get(idx), true, "ladder");
        }
        return null;
    }

    private PresetDispatch evaluateAndDispatchLocked(
            double nowSec, boolean forceDispatch, boolean takeover) {
        List<String> steps = stepsLocked();
        if (steps.isEmpty()) {
            return null;
        }
        double lfoPos = evaluateRawLfoPosLocked();

        if (manualOverrideActive && !forceDispatch) {
            if (nowSec < manualHoldUntilSec) {
                this.normalizedPos = manualOverridePos;
                return null;
            } else if (nowSec < manualEaseEndSec) {
                double u = (nowSec - manualHoldUntilSec) / Math.max(0.1, manualEaseEndSec - manualHoldUntilSec);
                double blend = 0.5 - 0.5 * Math.cos(Math.PI * Math.max(0.0, Math.min(1.0, u)));
                this.normalizedPos = manualOverridePos + (lfoPos - manualOverridePos) * blend;
            } else {
                manualOverrideActive = false;
                this.normalizedPos = lfoPos;
            }
        } else if (transitionActive && !forceDispatch) {
            if (nowSec < transitionEndSec) {
                double u = (nowSec - transitionStartSec) / Math.max(0.1, transitionEndSec - transitionStartSec);
                double blend = 0.5 - 0.5 * Math.cos(Math.PI * Math.max(0.0, Math.min(1.0, u)));
                this.normalizedPos = transitionStartPos + (lfoPos - transitionStartPos) * blend;
            } else {
                transitionActive = false;
                this.normalizedPos = lfoPos;
            }
        } else {
            this.normalizedPos = lfoPos;
        }

        int n = steps.size();
        int targetIdx = n == 1 ? 0 : (int) Math.round(normalizedPos * (n - 1));
        targetIdx = Math.max(0, Math.min(n - 1, targetIdx));

        if (!forceDispatch && targetIdx != activeStepIndex) {
            double currentCenter = n == 1 ? 0.0 : (double) activeStepIndex / (n - 1);
            double halfBin = n == 1 ? 1.0 : 0.5 / (n - 1);
            if (Math.abs(normalizedPos - currentCenter) < halfBin + HYSTERESIS) {
                return null;
            }
            if ((nowSec - lastSwitchSec) < config.minDwellSec()) {
                return null;
            }
        }

        String targetPreset = steps.get(targetIdx);
        boolean retryDue = !forceDispatch
                && targetIdx == activeStepIndex
                && targetPreset.equals(activePresetId)
                && targetPreset.equals(failedPresetId)
                && (nowSec - lastFailedAtSec) >= config.minDwellSec();

        if (forceDispatch || targetIdx != activeStepIndex || !targetPreset.equals(activePresetId) || retryDue) {
            this.activeStepIndex = targetIdx;
            this.lastSwitchSec = nowSec;
            if (retryDue) {
                this.lastFailedAtSec = nowSec;
            }
            boolean isTakeover = takeover || this.nextTickRequiresTakeover;
            return markDispatchLocked(targetPreset, isTakeover, "ladder");
        }
        return null;
    }

    private PresetDispatch markDispatchLocked(String presetId, boolean takeover, String owner) {
        this.activePresetId = presetId == null ? "" : presetId;
        this.failedPresetId = "";
        if (takeover) {
            this.supersededByOwner = "";
            this.nextTickRequiresTakeover = false;
        }
        if (driver == null || presetId == null || presetId.isBlank()) {
            return null;
        }
        this.dispatchSeq++;
        return new PresetDispatch(presetId, config.pinRoles(), takeover, owner);
    }

    private void dispatchOutsideLock(PresetDispatch dispatch) {
        if (dispatch == null || driver == null) {
            return;
        }
        synchronized (dispatchLock) {
            presetCoalescer.offer(dispatch);
        }
    }

    private boolean sendCoalescedPreset(PresetDispatch req, Runnable answered) {
        Long ifEpoch = null;
        if (!req.takeover()) {
            synchronized (this) {
                if (hasOwnedPromptEpoch) {
                    ifEpoch = ownedPromptEpoch;
                }
            }
        }
        Long finalIfEpoch = ifEpoch;
        return driver.submit(
                api -> api.selectPreset(req.presetId(), null, req.pinRoles(), req.owner(), finalIfEpoch),
                reply -> {
                    handlePresetReply(req, reply);
                    synchronized (dispatchLock) {
                        answered.run();
                    }
                });
    }

    private void handlePresetReply(PresetDispatch req, MrtReply reply) {
        if (reply != null && reply.superseded()) {
            String newOwner = reply.promptOwner().isBlank() ? "external" : reply.promptOwner();
            LOG.info("GlideEngine preset '{}' superseded by '{}' (epoch {})",
                    req.presetId(), newOwner, reply.promptEpoch());
            GlideSnapshot snap;
            synchronized (this) {
                this.supersededByOwner = newOwner;
                this.holding = true;
                this.rungWalkActive = false;
                this.failedPresetId = "";
                if (!running) {
                    cancelTickLocked();
                }
                snap = snapshotLocked();
            }
            synchronized (dispatchLock) {
                presetCoalescer.dropWaiting();
            }
            deliverSnapshot(snap);
            return;
        }

        boolean failed = reply == null || !reply.ok() || Boolean.FALSE.equals(reply.applied());
        if (!failed) {
            synchronized (this) {
                if (req.takeover() && reply.promptEpoch() > 0) {
                    this.ownedPromptEpoch = reply.promptEpoch();
                    this.hasOwnedPromptEpoch = true;
                }
                this.supersededByOwner = "";
                if (req.presetId().equals(this.failedPresetId)) {
                    this.failedPresetId = "";
                }
            }
            return;
        }

        LOG.warn("GlideEngine preset '{}' did not apply: {}",
                req.presetId(), reply == null ? "null reply" : reply.describe());
        synchronized (this) {
            if (req.takeover() && reply != null && reply.promptEpoch() > 0) {
                this.ownedPromptEpoch = reply.promptEpoch();
                this.hasOwnedPromptEpoch = true;
            }
            if (req.presetId().equals(this.activePresetId)) {
                this.failedPresetId = req.presetId();
                this.lastFailedAtSec = clockSeconds.getAsDouble();
            }
        }
    }

    private List<String> stepsLocked() {
        return ladder == null ? List.of() : ladder.effectiveSteps(config.useGlideStones());
    }

    private GlideSnapshot snapshotLocked() {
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
                previewCurve,
                phase,
                transitionActive || rungWalkActive,
                supersededByOwner);
    }

    private void recomputePreviewLocked() {
        double[] curve = new double[PREVIEW_SAMPLES];
        if (config.shape() == LfoShape.RANDOM_WALK) {
            Random previewRng = new Random(config.randomSeed() + 31L * previewCycle);
            double pos = 0.5;
            double dt = config.periodSec() / PREVIEW_SAMPLES;
            double stepScale = Math.sqrt(dt / Math.max(1.0, config.periodSec())) * 0.85;
            for (int i = 0; i < PREVIEW_SAMPLES; i++) {
                curve[i] = config.minPos() + pos * (config.maxPos() - config.minPos());
                pos = Math.max(0.0, Math.min(1.0,
                        pos + (0.5 - pos) * 0.08 * dt + previewRng.nextGaussian() * stepScale));
            }
        } else {
            double baseCycle = config.shape().isOneShotRamp() ? 0.0 : previewCycle;
            for (int i = 0; i < PREVIEW_SAMPLES; i++) {
                double p = baseCycle + (double) i / (PREVIEW_SAMPLES - 1);
                double raw = config.shape().evaluatePhase(p);
                curve[i] = config.minPos() + raw * (config.maxPos() - config.minPos());
            }
        }
        this.previewCurve = curve;
    }

    private void ensureTickScheduledLocked() {
        if (tickTask != null && !tickTask.isCancelled() && !tickTask.isDone()) {
            return;
        }
        tickTask = scheduler.scheduleAtFixedRate(this::safeTick, 100L, 100L, TimeUnit.MILLISECONDS);
    }

    private void cancelTickLocked() {
        if (tickTask != null) {
            tickTask.cancel(false);
            tickTask = null;
        }
    }

    private void scheduleEnergyFlushLocked(long delayMs) {
        if (energyFlushTask != null && !energyFlushTask.isDone()) {
            energyFlushTask.cancel(false);
        }
        try {
            energyFlushTask = scheduler.schedule(this::safeTick, delayMs, TimeUnit.MILLISECONDS);
        } catch (RuntimeException ignored) {
            // scheduler shutting down
        }
    }

    private void deliverSnapshot(GlideSnapshot snap) {
        if (snap == null || listeners.isEmpty()) {
            return;
        }
        deliver.accept(() -> {
            for (Consumer<GlideSnapshot> listener : listeners) {
                try {
                    listener.accept(snap);
                } catch (RuntimeException e) {
                    LOG.warn("GlideEngine listener threw exception", e);
                }
            }
        });
    }
}
