package com.mrt3.control.glide;

import java.util.Collections;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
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

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.mrt3.control.api.LatestOnly;
import com.mrt3.control.api.MrtApi;
import com.mrt3.control.api.MrtDriver;
import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtProfile;
import com.mrt3.control.model.MrtProfiles;
import com.mrt3.control.model.MrtReply;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.spi.TriggerEvent;
import com.mrt3.control.spi.TriggerTarget;

/**
 * Continuous LFO &amp; Expression-Pedal parameter morphing engine interpolating
 * Hello A2A's lock-free atomic knobs between two {@link MrtProfile} endpoints.
 *
 * <p>Key guarantees:
 * <ul>
 *   <li>Continuously interpolates {@link MrtProfiles#INTERPOLATED_KNOBS} quantized
 *       onto each knob's native step grid, transmitting only changed diffs at
 *       {@link KnobGlideConfig#minUpdateSec()} (~3 Hz max) — zero bridge spam.</li>
 *   <li>Applies hysteresis across {@code [0.35, 0.65]} for discrete switches
 *       ({@link MrtKnob#STYLE_RESOLUTION} and optional {@code B+D+K <-> Auto} roles)
 *       so they never chatter around midpoint crossings.</li>
 *   <li>Never enables {@link MrtKnob#MIRROR_MODE} ({@code batch = 2}), preserving
 *       zero extra GPU ms on 8-bit MLX.</li>
 *   <li>Holds manual slider edits or nudges for {@value #MANUAL_HOLD_SEC} s and
 *       eases back smoothly over {@value #MANUAL_EASE_SEC} s so the LFO never
 *       fights the player's hand.</li>
 *   <li>Implements {@link TriggerTarget} so MIDI footswitches and Fractal
 *       expression pedals ({@link TriggerEvent.Kind#SET_ENERGY}) plug straight in.</li>
 * </ul>
 */
public final class KnobGlideEngine implements TriggerTarget, AutoCloseable {

    private static final Logger LOG = LoggerFactory.getLogger(KnobGlideEngine.class);
    private static final int PREVIEW_SAMPLES = 96;
    private static final double NUDGE_STEP = 0.10;
    private static final double COARSE_STEP = 0.25;

    public static final double MANUAL_HOLD_SEC = 15.0;
    public static final double MANUAL_EASE_SEC = 6.0;

    private record KnobDispatch(Map<MrtKnob, Double> knobs, Set<MrtRole> roles) {
        boolean isEmpty() {
            return (knobs == null || knobs.isEmpty()) && roles == null;
        }
    }

    private final MrtDriver driver;
    private final DoubleSupplier clockSeconds;
    private final Consumer<Runnable> deliver;
    private final ScheduledExecutorService scheduler;
    private final List<Consumer<KnobGlideSnapshot>> listeners = new CopyOnWriteArrayList<>();

    private final Object dispatchLock = new Object();
    private final LatestOnly<KnobDispatch> coalescer;

    private MrtProfile fromProfile = MrtProfiles.TIGHT_POCKET;
    private MrtProfile toProfile = MrtProfiles.TYPE2_SPACE;
    private KnobGlideConfig config = KnobGlideConfig.DEFAULT;

    private boolean running;
    private boolean holding;
    private double elapsedSec;
    private double phase;
    private int previewCycle;
    private double lastTickSec = Double.NaN;
    private double lastSendSec = Double.NEGATIVE_INFINITY;
    private double normalizedPos;

    private final EnumMap<MrtKnob, Double> lastSentKnobs = new EnumMap<>(MrtKnob.class);
    private Set<MrtRole> lastSentRoles;
    private Map<MrtKnob, Double> currentKnobs;
    private Set<MrtRole> currentRoles;

    private boolean manualOverrideActive;
    private double manualOverridePos;
    private double manualHoldUntilSec;
    private double manualEaseEndSec;

    private boolean lfoMorphActive;
    private Map<MrtKnob, Double> lfoMorphStartKnobs;
    private double lfoMorphStartPos;
    private double lfoMorphStartSec;
    private double lfoMorphEndSec;

    private boolean targetMorphActive;
    private Map<MrtKnob, Double> targetMorphStartKnobs;
    private Map<MrtKnob, Double> targetMorphEndKnobs;
    private Set<MrtRole> targetMorphRoles;
    private boolean targetMorphRolesSent;
    private double targetMorphStartSec;
    private double targetMorphEndSec;
    private Consumer<Boolean> targetMorphOnComplete;

    private double pendingPosTarget = Double.NaN;
    private ScheduledFuture<?> posFlushTask;

    private Random walkRng = new Random(KnobGlideConfig.DEFAULT.randomSeed());
    private double walkPos = 0.5;
    private double[] previewCurve = new double[PREVIEW_SAMPLES];

    private ScheduledFuture<?> tickTask;

    public KnobGlideEngine(MrtDriver driver, Consumer<Runnable> deliver) {
        this(driver, () -> System.nanoTime() / 1_000_000_000.0, deliver);
    }

    public KnobGlideEngine(
            MrtDriver driver,
            DoubleSupplier clockSeconds,
            Consumer<Runnable> deliver) {
        this.driver = driver;
        this.clockSeconds = clockSeconds;
        this.deliver = deliver == null ? Runnable::run : deliver;
        this.scheduler = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "mrt-knob-glide-engine");
            t.setDaemon(true);
            return t;
        });
        this.coalescer = new LatestOnly<>(this::sendCoalesced, KnobGlideEngine::mergeDispatches);
        this.currentKnobs = MrtProfiles.interpolateKnobs(fromProfile, toProfile, 0.0, null);
        this.currentRoles = config.switchRoles()
                ? MrtProfiles.resolveInterpolatedRoles(fromProfile, toProfile, 0.0, null)
                : null;
        recomputePreviewLocked();
    }

    public void addListener(Consumer<KnobGlideSnapshot> listener) {
        if (listener != null) {
            listeners.add(listener);
            KnobGlideSnapshot snap = snapshot();
            deliver.accept(() -> {
                try {
                    listener.accept(snap);
                } catch (RuntimeException e) {
                    LOG.warn("KnobGlideEngine listener threw on register", e);
                }
            });
        }
    }

    public void removeListener(Consumer<KnobGlideSnapshot> listener) {
        listeners.remove(listener);
    }

    public void setEndpoints(MrtProfile from, MrtProfile to) {
        Objects.requireNonNull(from, "from");
        Objects.requireNonNull(to, "to");
        KnobDispatch dispatch = null;
        KnobGlideSnapshot snap;
        synchronized (this) {
            boolean changed = !from.equals(this.fromProfile) || !to.equals(this.toProfile);
            Map<MrtKnob, Double> prevKnobs = changed ? captureLiveKnobsLocked(false) : null;
            double prevPos = this.normalizedPos;
            this.fromProfile = from;
            this.toProfile = to;
            if (changed) {
                if (running && config.smoothTransitions() && !manualOverrideActive) {
                    double now = clockSeconds.getAsDouble();
                    engageLfoMorphLocked(now, prevKnobs, prevPos, config.transitionSec());
                    dispatch = evaluateAndDispatchLocked(now, false);
                } else {
                    this.lfoMorphActive = false;
                    this.lastSentKnobs.clear();
                    this.lastSentRoles = null;
                    this.currentKnobs = MrtProfiles.interpolateKnobs(fromProfile, toProfile, normalizedPos, null);
                    this.currentRoles = config.switchRoles()
                            ? MrtProfiles.resolveInterpolatedRoles(fromProfile, toProfile, normalizedPos, null)
                            : null;
                    if (running) {
                        dispatch = evaluateAndDispatchLocked(clockSeconds.getAsDouble(), true);
                    }
                }
            }
            snap = snapshotLocked();
        }
        dispatchOutsideLock(dispatch);
        deliverSnapshot(snap);
    }

    public void swapEndpoints() {
        MrtProfile a;
        MrtProfile b;
        synchronized (this) {
            a = this.fromProfile;
            b = this.toProfile;
        }
        setEndpoints(b, a);
    }

    public synchronized MrtProfile fromProfile() {
        return fromProfile;
    }

    public synchronized MrtProfile toProfile() {
        return toProfile;
    }

    public void setConfig(KnobGlideConfig nextConfig) {
        if (nextConfig == null) {
            return;
        }
        KnobDispatch dispatch = null;
        Consumer<Boolean> completed = null;
        KnobGlideSnapshot snap;
        synchronized (this) {
            boolean shapeChanged = nextConfig.shape() != this.config.shape()
                    || nextConfig.randomSeed() != this.config.randomSeed();
            boolean boundsChanged = Math.abs(nextConfig.minPos() - this.config.minPos()) > 1e-6
                    || Math.abs(nextConfig.maxPos() - this.config.maxPos()) > 1e-6;
            boolean rolesToggledOn = !this.config.switchRoles() && nextConfig.switchRoles();
            Map<MrtKnob, Double> prevKnobs = (shapeChanged || boundsChanged) ? captureLiveKnobsLocked(false) : null;
            double prevPos = this.normalizedPos;
            this.config = nextConfig;
            if (shapeChanged) {
                this.walkRng = new Random(nextConfig.randomSeed());
                this.walkPos = 0.5;
                if (nextConfig.shape().isOneShotRamp()) {
                    this.previewCycle = 0;
                }
            }
            if (!nextConfig.switchRoles()) {
                this.currentRoles = null;
                this.lastSentRoles = null;
            } else if (rolesToggledOn) {
                this.lastSentRoles = null;
                this.currentRoles = MrtProfiles.resolveInterpolatedRoles(fromProfile, toProfile, normalizedPos, null);
            }
            if (!nextConfig.smoothTransitions()) {
                this.lfoMorphActive = false;
                if (this.targetMorphActive) {
                    double now = clockSeconds.getAsDouble();
                    dispatch = finishTargetMorphLocked(now);
                    completed = consumeTargetMorphCallbackLocked();
                }
            } else if (running && (shapeChanged || boundsChanged) && !manualOverrideActive) {
                engageLfoMorphLocked(clockSeconds.getAsDouble(), prevKnobs, prevPos, nextConfig.transitionSec());
            }
            recomputePreviewLocked();
            snap = snapshotLocked();
        }
        dispatchOutsideLock(dispatch);
        runSafely(completed, true);
        deliverSnapshot(snap);
    }

    public synchronized KnobGlideConfig config() {
        return config;
    }

    public void start() {
        KnobDispatch dispatch;
        Consumer<Boolean> cancelled;
        KnobGlideSnapshot snap;
        synchronized (this) {
            double now = clockSeconds.getAsDouble();
            Map<MrtKnob, Double> prevKnobs = captureLiveKnobsLocked(true);
            boolean hasPrevState = !lastSentKnobs.isEmpty() || targetMorphActive || hasDriverKnobsLocked();
            double prevPos = this.normalizedPos;
            cancelled = clearTargetMorphLocked();
            if (config.shape().isOneShotRamp()) {
                this.elapsedSec = 0.0;
                this.phase = 0.0;
                this.previewCycle = 0;
                recomputePreviewLocked();
            }
            this.manualOverrideActive = false;
            this.pendingPosTarget = Double.NaN;
            this.running = true;
            this.holding = false;
            this.lastTickSec = now;
            ensureTickScheduledLocked();

            double startPos = evaluateRawLfoPosLocked();
            Map<MrtKnob, Double> startTargetKnobs = MrtProfiles.interpolateKnobs(
                    fromProfile, toProfile, startPos, prevKnobs.get(MrtKnob.STYLE_RESOLUTION));
            if (config.smoothTransitions() && hasPrevState && knobsDifferLocked(prevKnobs, startTargetKnobs)) {
                seedLastSentFromLocked(prevKnobs);
                engageLfoMorphLocked(now, prevKnobs, prevPos, config.transitionSec());
                this.lastSendSec = now;
                this.currentKnobs = Collections.unmodifiableMap(new EnumMap<>(prevKnobs));
                dispatch = null;
            } else {
                this.lfoMorphActive = false;
                this.lastSendSec = Double.NEGATIVE_INFINITY;
                this.lastSentKnobs.clear();
                this.lastSentRoles = null;
                dispatch = evaluateAndDispatchLocked(now, true);
            }
            snap = snapshotLocked();
        }
        runSafely(cancelled, false);
        dispatchOutsideLock(dispatch);
        deliverSnapshot(snap);
    }

    public void stop() {
        Consumer<Boolean> cancelled;
        KnobGlideSnapshot snap;
        synchronized (this) {
            this.running = false;
            this.holding = false;
            this.manualOverrideActive = false;
            this.lfoMorphActive = false;
            cancelled = clearTargetMorphLocked();
            this.lastTickSec = Double.NaN;
            cancelTickLocked();
            snap = snapshotLocked();
        }
        KnobDispatch dropped;
        synchronized (dispatchLock) {
            dropped = coalescer.takeWaiting();
        }
        if (dropped != null) {
            synchronized (this) {
                forgetDroppedLocked(dropped, null);
            }
        }
        runSafely(cancelled, false);
        deliverSnapshot(snap);
    }

    public void toggleHold() {
        KnobGlideSnapshot snap;
        synchronized (this) {
            if (!running) {
                return;
            }
            this.holding = !this.holding;
            this.lastTickSec = clockSeconds.getAsDouble();
            snap = snapshotLocked();
        }
        deliverSnapshot(snap);
    }

    public void setHolding(boolean hold) {
        KnobGlideSnapshot snap;
        synchronized (this) {
            if (!running) {
                return;
            }
            this.holding = hold;
            this.lastTickSec = clockSeconds.getAsDouble();
            snap = snapshotLocked();
        }
        deliverSnapshot(snap);
    }

    public void resetHome() {
        KnobDispatch dispatch;
        Consumer<Boolean> cancelled;
        KnobGlideSnapshot snap;
        synchronized (this) {
            Map<MrtKnob, Double> prevKnobs = captureLiveKnobsLocked(false);
            double prevPos = this.normalizedPos;
            cancelled = clearTargetMorphLocked();
            this.elapsedSec = 0.0;
            this.phase = 0.0;
            this.previewCycle = 0;
            this.walkRng = new Random(config.randomSeed());
            this.walkPos = 0.5;
            this.manualOverrideActive = false;
            this.pendingPosTarget = Double.NaN;
            double now = clockSeconds.getAsDouble();
            this.lastTickSec = now;
            recomputePreviewLocked();
            double homePos = evaluateRawLfoPosLocked();
            Map<MrtKnob, Double> homeKnobs = MrtProfiles.interpolateKnobs(
                    fromProfile, toProfile, homePos, prevKnobs.get(MrtKnob.STYLE_RESOLUTION));
            if (running && config.smoothTransitions() && knobsDifferLocked(prevKnobs, homeKnobs)) {
                engageLfoMorphLocked(now, prevKnobs, prevPos, config.transitionSec());
                dispatch = evaluateAndDispatchLocked(now, false);
            } else {
                this.lfoMorphActive = false;
                this.lastSendSec = Double.NEGATIVE_INFINITY;
                this.lastSentKnobs.clear();
                this.lastSentRoles = null;
                dispatch = evaluateAndDispatchLocked(now, running);
            }
            snap = snapshotLocked();
        }
        runSafely(cancelled, false);
        dispatchOutsideLock(dispatch);
        deliverSnapshot(snap);
    }

    /** Manually nudges normalized morph position by {@code delta} and dispatches immediately. */
    public void nudge(double delta) {
        KnobDispatch dispatch;
        Consumer<Boolean> cancelled;
        KnobGlideSnapshot snap;
        synchronized (this) {
            double nextPos = clamp01(this.normalizedPos + delta);
            double now = clockSeconds.getAsDouble();
            this.normalizedPos = nextPos;
            this.walkPos = nextPos;
            this.pendingPosTarget = Double.NaN;
            this.lfoMorphActive = false;
            cancelled = clearTargetMorphLocked();
            if (running) {
                engageManualOverrideLocked(now, nextPos);
            }
            dispatch = applyPositionLocked(nextPos, now, true);
            snap = snapshotLocked();
        }
        runSafely(cancelled, false);
        dispatchOutsideLock(dispatch);
        deliverSnapshot(snap);
    }

    /**
     * Stops any active glide and recalls a full {@link MrtProfile} cleanly
     * (gliding smoothly across {@link KnobGlideConfig#transitionSec()} when
     * {@link KnobGlideConfig#smoothTransitions()} is enabled, or snapping
     * instantaneously when disabled).
     */
    public void applyProfile(MrtProfile profile) {
        if (profile == null) {
            return;
        }
        synchronized (this) {
            if (profile.equals(fromProfile)) {
                this.normalizedPos = 0.0;
            } else if (profile.equals(toProfile)) {
                this.normalizedPos = 1.0;
            }
        }
        transitionTo(profile.knobs(), profile.roles(), true, null);
    }

    /**
     * Transitions the bridge knobs (and optional roles) toward {@code targetKnobs}.
     * When {@link KnobGlideConfig#smoothTransitions()} is enabled and live knobs
     * differ from {@code targetKnobs}, smoothly glides every continuous knob on a
     * timer over {@link KnobGlideConfig#transitionSec()} (e.g. {@code Temp 1.10 -> 1.00}),
     * invoking {@code onComplete} exactly once with {@code true} when the target is
     * reached or {@code false} if superseded or cancelled. When disabled, applies immediately.
     *
     * @param stopLfo {@code true} to stop any running LFO (profiles / live defaults);
     *                {@code false} to preserve a held LFO phase (Groove Lock).
     */
    public void transitionTo(
            Map<MrtKnob, Double> targetKnobs,
            Set<MrtRole> targetRoles,
            boolean stopLfo,
            Consumer<Boolean> onComplete) {
        KnobGlideConfig cfg = config();
        transitionTo(targetKnobs, targetRoles, stopLfo, cfg.smoothTransitions(), cfg.transitionSec(), onComplete);
    }

    /**
     * Full overload allowing callers (e.g. preset Style-Strength dip/bloom) to
     * specify explicit smoothing and duration independently of {@link KnobGlideConfig}.
     * {@code onComplete}, if non-null, is invoked exactly once outside the lock with
     * {@code true} on arrival or {@code false} when superseded or cancelled.
     */
    public void transitionTo(
            Map<MrtKnob, Double> targetKnobs,
            Set<MrtRole> targetRoles,
            boolean stopLfo,
            boolean smooth,
            double durationSec,
            Consumer<Boolean> onComplete) {
        if ((targetKnobs == null || targetKnobs.isEmpty()) && targetRoles == null) {
            runSafely(onComplete, true);
            return;
        }
        KnobDispatch dispatch = null;
        Consumer<Boolean> superseded;
        Consumer<Boolean> immediateComplete = null;
        KnobGlideSnapshot snap;
        synchronized (this) {
            double now = clockSeconds.getAsDouble();
            Map<MrtKnob, Double> prevKnobs = captureLiveKnobsLocked(true);
            boolean hasPrevState = !lastSentKnobs.isEmpty() || running || targetMorphActive || hasDriverKnobsLocked();

            if (stopLfo) {
                this.running = false;
                this.holding = false;
                this.manualOverrideActive = false;
                this.pendingPosTarget = Double.NaN;
                this.lastTickSec = Double.NaN;
            }
            this.lfoMorphActive = false;
            superseded = clearTargetMorphLocked();

            EnumMap<MrtKnob, Double> cleanTargets = new EnumMap<>(MrtKnob.class);
            if (targetKnobs != null) {
                for (Map.Entry<MrtKnob, Double> e : targetKnobs.entrySet()) {
                    if (e.getKey() != null && e.getValue() != null && Double.isFinite(e.getValue())) {
                        cleanTargets.put(e.getKey(), e.getKey().atStep(e.getKey().toStep(e.getValue())));
                    }
                }
            }
            Set<MrtRole> cleanRoles = targetRoles == null ? null : Set.copyOf(targetRoles);

            double clampedDur = Double.isFinite(durationSec) ? Math.max(0.5, Math.min(30.0, durationSec)) : 0.0;
            boolean shouldMorph = smooth
                    && clampedDur > 0.0
                    && hasPrevState
                    && !cleanTargets.isEmpty()
                    && knobsDifferLocked(prevKnobs, cleanTargets);

            if (!shouldMorph) {
                if (!running) {
                    cancelTickLocked();
                }
                if (!cleanTargets.isEmpty()) {
                    this.lastSentKnobs.putAll(cleanTargets);
                    EnumMap<MrtKnob, Double> merged = new EnumMap<>(MrtKnob.class);
                    if (this.currentKnobs != null) {
                        merged.putAll(this.currentKnobs);
                    }
                    merged.putAll(cleanTargets);
                    this.currentKnobs = Collections.unmodifiableMap(merged);
                }
                if (cleanRoles != null) {
                    this.lastSentRoles = cleanRoles;
                    this.currentRoles = cleanRoles;
                }
                this.lastSendSec = now;
                dispatch = new KnobDispatch(
                        cleanTargets.isEmpty() ? null : Collections.unmodifiableMap(cleanTargets),
                        cleanRoles);
                immediateComplete = onComplete;
            } else {
                seedLastSentFromLocked(prevKnobs);
                this.targetMorphActive = true;
                this.targetMorphStartKnobs = Collections.unmodifiableMap(new EnumMap<>(prevKnobs));
                this.targetMorphEndKnobs = Collections.unmodifiableMap(cleanTargets);
                this.targetMorphRoles = cleanRoles;
                this.targetMorphRolesSent = (cleanRoles == null);
                this.targetMorphStartSec = now;
                this.targetMorphEndSec = now + clampedDur;
                this.targetMorphOnComplete = onComplete;

                // Apply any boolean safety toggles (e.g. MIRROR_MODE=0) immediately on frame 0
                EnumMap<MrtKnob, Double> immediateToggles = new EnumMap<>(MrtKnob.class);
                for (Map.Entry<MrtKnob, Double> e : cleanTargets.entrySet()) {
                    if (e.getKey().isToggle()) {
                        Double prev = lastSentKnobs.get(e.getKey());
                        if (prev == null || Math.abs(prev - e.getValue()) > 1e-6) {
                            immediateToggles.put(e.getKey(), e.getValue());
                        }
                    }
                }
                if (!immediateToggles.isEmpty()) {
                    lastSentKnobs.putAll(immediateToggles);
                    dispatch = new KnobDispatch(Collections.unmodifiableMap(immediateToggles), null);
                }
                this.currentKnobs = Collections.unmodifiableMap(new EnumMap<>(prevKnobs));
                this.lastSendSec = now;
                ensureTickScheduledLocked();
            }
            snap = snapshotLocked();
        }
        runSafely(superseded, false);
        dispatchOutsideLock(dispatch);
        runSafely(immediateComplete, true);
        deliverSnapshot(snap);
    }

    /**
     * Called when the operator manually drags a knob slider: cancels any active
     * profile/target morph immediately and holds any running LFO off the bridge
     * for {@value #MANUAL_HOLD_SEC} s so the player's hand is never fought.
     */
    public void notifyManualKnobEdit(MrtKnob knob, double value) {
        Consumer<Boolean> cancelled = null;
        KnobGlideSnapshot snap = null;
        synchronized (this) {
            if (knob != null && Double.isFinite(value)) {
                double clamped = knob.clamp(value);
                lastSentKnobs.put(knob, clamped);
                EnumMap<MrtKnob, Double> updated = new EnumMap<>(MrtKnob.class);
                if (currentKnobs != null) {
                    updated.putAll(currentKnobs);
                }
                updated.put(knob, clamped);
                currentKnobs = Collections.unmodifiableMap(updated);
            }
            if (targetMorphActive) {
                cancelled = clearTargetMorphLocked();
                if (!running) {
                    cancelTickLocked();
                }
                snap = snapshotLocked();
            }
            if (running) {
                this.lfoMorphActive = false;
                engageManualOverrideLocked(clockSeconds.getAsDouble(), normalizedPos);
                snap = snapshotLocked();
            }
        }
        KnobDispatch dropped;
        synchronized (dispatchLock) {
            dropped = coalescer.takeWaiting();
        }
        if (dropped != null) {
            synchronized (this) {
                forgetDroppedLocked(dropped, knob);
            }
        }
        runSafely(cancelled, false);
        deliverSnapshot(snap);
    }

    /**
     * Advances the engine to the current {@code clockSeconds} value. Called
     * automatically at 10 Hz when running or morphing, and callable directly in
     * unit tests with a deterministic clock.
     */
    public void tick() {
        KnobDispatch dispatch = null;
        Consumer<Boolean> completed = null;
        KnobGlideSnapshot snap = null;
        synchronized (this) {
            double now = clockSeconds.getAsDouble();
            if (!Double.isNaN(pendingPosTarget)
                    && (now - lastSendSec) >= config.minUpdateSec()) {
                double target = pendingPosTarget;
                pendingPosTarget = Double.NaN;
                dispatch = applyPositionLocked(target, now, false);
                snap = snapshotLocked();
            }
            if (targetMorphActive) {
                KnobDispatch morphDispatch = tickTargetMorphLocked(now);
                if (morphDispatch != null) {
                    dispatch = dispatch == null ? morphDispatch : mergeDispatches(dispatch, morphDispatch);
                }
                if (!targetMorphActive) {
                    completed = consumeTargetMorphCallbackLocked();
                    if (!running) {
                        cancelTickLocked();
                    }
                }
                snap = snapshotLocked();
            }
            if (running) {
                if (Double.isNaN(lastTickSec)) {
                    lastTickSec = now;
                }
                double dt = Math.max(0.0, now - lastTickSec);
                lastTickSec = now;
                if (!holding && !targetMorphActive) {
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
                        walkPos = clamp01(walkPos + meanPull + walkRng.nextGaussian() * stepScale);
                    }
                    KnobDispatch lfoDispatch = evaluateAndDispatchLocked(now, false);
                    if (lfoDispatch != null) {
                        dispatch = dispatch == null ? lfoDispatch : mergeDispatches(dispatch, lfoDispatch);
                    }
                }
                snap = snapshotLocked();
            }
        }
        dispatchOutsideLock(dispatch);
        runSafely(completed, true);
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
            case NEXT_STEP -> nudge(NUDGE_STEP);
            case PREV_STEP -> nudge(-NUDGE_STEP);
            case NEXT_RUNG -> nudge(COARSE_STEP);
            case PREV_RUNG -> nudge(-COARSE_STEP);
            case JUMP_RUNG -> {
                int idx = event.index();
                if (idx >= 0 && idx < MrtProfiles.LIVE_PROFILES.size()) {
                    applyProfile(MrtProfiles.LIVE_PROFILES.get(idx));
                }
            }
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
            case SET_ENERGY -> setDirectPosition(event.value());
        }
    }

    /** Directly sets the morph position {@code [0, 1]} (e.g., Fractal expression pedal). */
    public void setDirectPosition(double pos) {
        KnobDispatch dispatch = null;
        Consumer<Boolean> cancelled;
        KnobGlideSnapshot snap;
        synchronized (this) {
            double clamped = clamp01(pos);
            double now = clockSeconds.getAsDouble();
            this.normalizedPos = clamped;
            this.walkPos = clamped;
            this.lfoMorphActive = false;
            cancelled = clearTargetMorphLocked();
            if (running) {
                engageManualOverrideLocked(now, clamped);
            }
            if ((now - lastSendSec) >= config.minUpdateSec()) {
                this.pendingPosTarget = Double.NaN;
                dispatch = applyPositionLocked(clamped, now, false);
            } else {
                this.pendingPosTarget = clamped;
                long delayMs = Math.max(25L,
                        (long) Math.ceil((config.minUpdateSec() - (now - lastSendSec)) * 1000.0) + 15L);
                schedulePosFlushLocked(delayMs);
                // Keep UI readout responsive while waiting for rate throttle
                Double curK = currentKnobs == null ? null : currentKnobs.get(MrtKnob.STYLE_RESOLUTION);
                this.currentKnobs = MrtProfiles.interpolateKnobs(fromProfile, toProfile, clamped, curK);
                this.currentRoles = config.switchRoles()
                        ? MrtProfiles.resolveInterpolatedRoles(fromProfile, toProfile, clamped, lastSentRoles)
                        : null;
            }
            snap = snapshotLocked();
        }
        runSafely(cancelled, false);
        dispatchOutsideLock(dispatch);
        deliverSnapshot(snap);
    }

    public synchronized KnobGlideSnapshot snapshot() {
        return snapshotLocked();
    }

    @Override
    public void close() {
        stop();
        synchronized (this) {
            if (posFlushTask != null) {
                posFlushTask.cancel(false);
                posFlushTask = null;
            }
        }
        synchronized (dispatchLock) {
            coalescer.dropWaiting();
        }
        scheduler.shutdownNow();
    }

    // -------------------------------------------------------------- internals

    private void safeTick() {
        try {
            tick();
        } catch (Throwable t) {
            LOG.warn("KnobGlideEngine tick threw unexpectedly", t);
        }
    }

    private void engageManualOverrideLocked(double nowSec, double targetPos) {
        this.manualOverrideActive = true;
        this.lfoMorphActive = false;
        this.manualOverridePos = clamp01(targetPos);
        this.manualHoldUntilSec = nowSec + MANUAL_HOLD_SEC;
        this.manualEaseEndSec = this.manualHoldUntilSec + MANUAL_EASE_SEC;
    }

    private void engageLfoMorphLocked(
            double nowSec, Map<MrtKnob, Double> startKnobs, double startPos, double durationSec) {
        this.lfoMorphActive = true;
        this.lfoMorphStartKnobs = startKnobs == null ? Map.of() : Collections.unmodifiableMap(new EnumMap<>(startKnobs));
        this.lfoMorphStartPos = clamp01(startPos);
        this.lfoMorphStartSec = nowSec;
        this.lfoMorphEndSec = nowSec + Math.max(0.5, durationSec);
    }

    private Consumer<Boolean> clearTargetMorphLocked() {
        Consumer<Boolean> pending = this.targetMorphOnComplete;
        this.targetMorphActive = false;
        this.targetMorphStartKnobs = null;
        this.targetMorphEndKnobs = null;
        this.targetMorphRoles = null;
        this.targetMorphRolesSent = true;
        this.targetMorphOnComplete = null;
        return pending;
    }

    private void forgetDroppedLocked(KnobDispatch dropped, MrtKnob preserveKnob) {
        if (dropped == null) {
            return;
        }
        if (dropped.knobs() != null) {
            for (Map.Entry<MrtKnob, Double> e : dropped.knobs().entrySet()) {
                MrtKnob k = e.getKey();
                Double droppedVal = e.getValue();
                if (k == preserveKnob || k == null || droppedVal == null) {
                    continue;
                }
                Double recorded = lastSentKnobs.get(k);
                if (recorded != null && Math.abs(recorded - droppedVal) < 1e-9) {
                    lastSentKnobs.remove(k);
                }
            }
        }
        if (dropped.roles() != null && Objects.equals(lastSentRoles, dropped.roles())) {
            lastSentRoles = null;
        }
    }

    private Consumer<Boolean> consumeTargetMorphCallbackLocked() {
        Consumer<Boolean> cb = this.targetMorphOnComplete;
        this.targetMorphOnComplete = null;
        return cb;
    }

    private boolean hasDriverKnobsLocked() {
        if (driver == null) {
            return false;
        }
        MrtReply latest = driver.latestReply();
        return latest != null
                && latest.reachable()
                && latest.connected()
                && latest.state() != null
                && !latest.state().knobs().isEmpty();
    }

    private Map<MrtKnob, Double> captureLiveKnobsLocked(boolean preferDriverState) {
        EnumMap<MrtKnob, Double> live = new EnumMap<>(MrtKnob.class);
        if (currentKnobs != null) {
            for (Map.Entry<MrtKnob, Double> e : currentKnobs.entrySet()) {
                if (e.getKey() != null && e.getValue() != null && Double.isFinite(e.getValue())) {
                    live.put(e.getKey(), e.getValue());
                }
            }
        }
        for (Map.Entry<MrtKnob, Double> e : lastSentKnobs.entrySet()) {
            if (e.getKey() != null && e.getValue() != null && Double.isFinite(e.getValue())) {
                live.put(e.getKey(), e.getValue());
            }
        }
        if (preferDriverState && !running && !targetMorphActive && driver != null) {
            MrtReply latest = driver.latestReply();
            if (latest != null && latest.reachable() && latest.connected() && latest.state() != null) {
                for (Map.Entry<MrtKnob, Double> e : latest.state().knobs().entrySet()) {
                    if (e.getKey() != null && e.getValue() != null && Double.isFinite(e.getValue())) {
                        live.put(e.getKey(), e.getValue());
                    }
                }
            }
        }
        return live;
    }

    private void seedLastSentFromLocked(Map<MrtKnob, Double> knobs) {
        if (knobs == null) {
            return;
        }
        for (Map.Entry<MrtKnob, Double> e : knobs.entrySet()) {
            if (e.getKey() != null && e.getValue() != null && Double.isFinite(e.getValue())) {
                lastSentKnobs.put(e.getKey(), e.getKey().atStep(e.getKey().toStep(e.getValue())));
            }
        }
    }

    private static boolean knobsDifferLocked(Map<MrtKnob, Double> start, Map<MrtKnob, Double> target) {
        if (start == null || start.isEmpty() || target == null || target.isEmpty()) {
            return false;
        }
        for (Map.Entry<MrtKnob, Double> e : target.entrySet()) {
            MrtKnob knob = e.getKey();
            if (knob.isToggle()) {
                continue;
            }
            Double a = start.get(knob);
            Double b = e.getValue();
            if (a == null || b == null || !Double.isFinite(a) || !Double.isFinite(b)) {
                continue;
            }
            double qa = knob.atStep(knob.toStep(a));
            double qb = knob.atStep(knob.toStep(b));
            if (Math.abs(qa - qb) > knob.step() * 0.5) {
                return true;
            }
        }
        return false;
    }

    private double evaluateRawLfoPosLocked() {
        double raw = config.shape() == LfoShape.RANDOM_WALK
                ? walkPos
                : config.shape().evaluatePhase(phase);
        return clamp01(config.minPos() + raw * (config.maxPos() - config.minPos()));
    }

    private KnobDispatch tickTargetMorphLocked(double nowSec) {
        if (!targetMorphActive) {
            return null;
        }
        boolean finished = nowSec >= targetMorphEndSec;
        double u = finished
                ? 1.0
                : clamp01((nowSec - targetMorphStartSec) / Math.max(0.1, targetMorphEndSec - targetMorphStartSec));
        double blend = finished ? 1.0 : (0.5 - 0.5 * Math.cos(Math.PI * u));

        Double curK = lastSentKnobs.get(MrtKnob.STYLE_RESOLUTION);
        if (curK == null && currentKnobs != null) {
            curK = currentKnobs.get(MrtKnob.STYLE_RESOLUTION);
        }
        Map<MrtKnob, Double> stepKnobs = finished
                ? targetMorphEndKnobs
                : MrtProfiles.interpolateKnobMaps(targetMorphStartKnobs, targetMorphEndKnobs, blend, curK);

        EnumMap<MrtKnob, Double> mergedCurrent = new EnumMap<>(MrtKnob.class);
        if (currentKnobs != null) {
            mergedCurrent.putAll(currentKnobs);
        }
        mergedCurrent.putAll(stepKnobs);
        this.currentKnobs = Collections.unmodifiableMap(mergedCurrent);

        if (!finished && (nowSec - lastSendSec) < config.minUpdateSec()) {
            return null;
        }

        Set<MrtRole> roleDelta = null;
        if (!targetMorphRolesSent && (finished || blend >= 0.50)) {
            roleDelta = targetMorphRoles;
            targetMorphRolesSent = true;
            this.currentRoles = roleDelta;
        }
        if (finished) {
            this.targetMorphActive = false;
        }
        return emitKnobDiffLocked(stepKnobs, roleDelta, nowSec, false);
    }

    private KnobDispatch finishTargetMorphLocked(double nowSec) {
        if (!targetMorphActive) {
            return null;
        }
        Map<MrtKnob, Double> endKnobs = targetMorphEndKnobs;
        Set<MrtRole> roleDelta = targetMorphRolesSent ? null : targetMorphRoles;
        this.targetMorphActive = false;
        this.targetMorphRolesSent = true;
        if (endKnobs != null) {
            EnumMap<MrtKnob, Double> merged = new EnumMap<>(MrtKnob.class);
            if (currentKnobs != null) {
                merged.putAll(currentKnobs);
            }
            merged.putAll(endKnobs);
            this.currentKnobs = Collections.unmodifiableMap(merged);
        }
        if (roleDelta != null) {
            this.currentRoles = roleDelta;
        }
        return emitKnobDiffLocked(endKnobs == null ? Map.of() : endKnobs, roleDelta, nowSec, false);
    }

    private KnobDispatch evaluateAndDispatchLocked(double nowSec, boolean forceDispatch) {
        double lfoPos = evaluateRawLfoPosLocked();
        boolean morphJustFinished = false;
        double morphBlend = 1.0;

        if (manualOverrideActive && !forceDispatch) {
            if (nowSec < manualHoldUntilSec) {
                this.normalizedPos = manualOverridePos;
                return null;
            } else if (nowSec < manualEaseEndSec) {
                double u = (nowSec - manualHoldUntilSec) / Math.max(0.1, manualEaseEndSec - manualHoldUntilSec);
                double blend = 0.5 - 0.5 * Math.cos(Math.PI * clamp01(u));
                this.normalizedPos = manualOverridePos + (lfoPos - manualOverridePos) * blend;
            } else {
                manualOverrideActive = false;
                this.normalizedPos = lfoPos;
            }
        } else if (lfoMorphActive && !forceDispatch) {
            if (nowSec < lfoMorphEndSec) {
                double u = clamp01((nowSec - lfoMorphStartSec) / Math.max(0.1, lfoMorphEndSec - lfoMorphStartSec));
                morphBlend = 0.5 - 0.5 * Math.cos(Math.PI * u);
                this.normalizedPos = lfoMorphStartPos + (lfoPos - lfoMorphStartPos) * morphBlend;
            } else {
                lfoMorphActive = false;
                morphJustFinished = true;
                this.normalizedPos = lfoPos;
            }
        } else {
            this.lfoMorphActive = false;
            this.normalizedPos = lfoPos;
        }

        if (lfoMorphActive && !forceDispatch) {
            Double curK = lastSentKnobs.get(MrtKnob.STYLE_RESOLUTION);
            if (curK == null && currentKnobs != null) {
                curK = currentKnobs.get(MrtKnob.STYLE_RESOLUTION);
            }
            Map<MrtKnob, Double> lfoTargetKnobs = MrtProfiles.interpolateKnobs(fromProfile, toProfile, lfoPos, curK);
            Map<MrtKnob, Double> blendedKnobs = MrtProfiles.interpolateKnobMaps(
                    lfoMorphStartKnobs, lfoTargetKnobs, morphBlend, curK);
            Set<MrtRole> targetRoles = config.switchRoles()
                    ? MrtProfiles.resolveInterpolatedRoles(fromProfile, toProfile, normalizedPos, lastSentRoles)
                    : null;
            this.currentKnobs = blendedKnobs;
            this.currentRoles = targetRoles;
            if ((nowSec - lastSendSec) < config.minUpdateSec()) {
                return null;
            }
            return emitKnobDiffLocked(blendedKnobs, targetRoles, nowSec, false);
        }

        if (!forceDispatch && !morphJustFinished && (nowSec - lastSendSec) < config.minUpdateSec()) {
            Double curK = currentKnobs == null ? null : currentKnobs.get(MrtKnob.STYLE_RESOLUTION);
            this.currentKnobs = MrtProfiles.interpolateKnobs(fromProfile, toProfile, normalizedPos, curK);
            this.currentRoles = config.switchRoles()
                    ? MrtProfiles.resolveInterpolatedRoles(fromProfile, toProfile, normalizedPos, lastSentRoles)
                    : null;
            return null;
        }
        return applyPositionLocked(normalizedPos, nowSec, forceDispatch);
    }

    private KnobDispatch applyPositionLocked(double pos, double nowSec, boolean forceAll) {
        Double curK = lastSentKnobs.get(MrtKnob.STYLE_RESOLUTION);
        if (curK == null && currentKnobs != null) {
            curK = currentKnobs.get(MrtKnob.STYLE_RESOLUTION);
        }
        Map<MrtKnob, Double> targetKnobs = MrtProfiles.interpolateKnobs(fromProfile, toProfile, pos, curK);
        Set<MrtRole> targetRoles = config.switchRoles()
                ? MrtProfiles.resolveInterpolatedRoles(fromProfile, toProfile, pos, lastSentRoles)
                : null;

        this.currentKnobs = targetKnobs;
        this.currentRoles = targetRoles;

        return emitKnobDiffLocked(targetKnobs, targetRoles, nowSec, forceAll);
    }

    private KnobDispatch emitKnobDiffLocked(
            Map<MrtKnob, Double> targetKnobs,
            Set<MrtRole> targetRoles,
            double nowSec,
            boolean forceAll) {
        EnumMap<MrtKnob, Double> deltaKnobs = new EnumMap<>(MrtKnob.class);
        for (Map.Entry<MrtKnob, Double> e : targetKnobs.entrySet()) {
            Double prev = lastSentKnobs.get(e.getKey());
            if (forceAll || prev == null || Math.abs(prev - e.getValue()) > 1e-6) {
                deltaKnobs.put(e.getKey(), e.getValue());
            }
        }

        Set<MrtRole> roleDelta = null;
        if (targetRoles != null && (forceAll || !Objects.equals(lastSentRoles, targetRoles))) {
            roleDelta = targetRoles;
        }

        if (deltaKnobs.isEmpty() && roleDelta == null) {
            return null;
        }

        lastSentKnobs.putAll(deltaKnobs);
        if (roleDelta != null) {
            lastSentRoles = roleDelta;
        }
        this.lastSendSec = nowSec;
        if (driver == null) {
            return null;
        }
        return new KnobDispatch(
                deltaKnobs.isEmpty() ? null : Collections.unmodifiableMap(deltaKnobs),
                roleDelta);
    }

    private static void runSafely(Consumer<Boolean> task, boolean completed) {
        if (task == null) {
            return;
        }
        try {
            task.accept(completed);
        } catch (RuntimeException e) {
            LOG.warn("KnobGlideEngine transition completion callback threw", e);
        }
    }

    private static KnobDispatch mergeDispatches(KnobDispatch older, KnobDispatch newer) {
        EnumMap<MrtKnob, Double> mergedKnobs = new EnumMap<>(MrtKnob.class);
        if (older.knobs() != null) {
            mergedKnobs.putAll(older.knobs());
        }
        if (newer.knobs() != null) {
            mergedKnobs.putAll(newer.knobs());
        }
        Set<MrtRole> mergedRoles = newer.roles() != null ? newer.roles() : older.roles();
        return new KnobDispatch(
                mergedKnobs.isEmpty() ? null : Collections.unmodifiableMap(mergedKnobs),
                mergedRoles);
    }

    private void dispatchOutsideLock(KnobDispatch dispatch) {
        if (dispatch == null || dispatch.isEmpty() || driver == null) {
            return;
        }
        synchronized (dispatchLock) {
            coalescer.offer(dispatch);
        }
    }

    private boolean sendCoalesced(KnobDispatch req, Runnable answered) {
        return driver.submit(
                api -> {
                    MrtReply reply = null;
                    if (req.knobs() != null && !req.knobs().isEmpty()) {
                        reply = api.knobs(req.knobs());
                        if (!reply.ok()) {
                            return reply;
                        }
                    }
                    if (req.roles() != null) {
                        reply = api.roles(req.roles());
                    }
                    return reply != null ? reply : api.status();
                },
                reply -> {
                    synchronized (dispatchLock) {
                        answered.run();
                    }
                    if (reply == null || !reply.ok()) {
                        LOG.warn("KnobGlideEngine dispatch failed: {}",
                                reply == null ? "null reply" : reply.describe());
                        synchronized (this) {
                            lastSentKnobs.clear();
                            lastSentRoles = null;
                        }
                    }
                });
    }

    private KnobGlideSnapshot snapshotLocked() {
        double now = clockSeconds.getAsDouble();
        double sinceSend = Double.isFinite(lastSendSec) ? Math.max(0.0, now - lastSendSec) : 0.0;
        return new KnobGlideSnapshot(
                running,
                holding,
                config,
                fromProfile,
                toProfile,
                normalizedPos,
                currentKnobs,
                currentRoles,
                elapsedSec,
                sinceSend,
                previewCurve,
                phase,
                lfoMorphActive || targetMorphActive);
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
                pos = clamp01(pos + (0.5 - pos) * 0.08 * dt + previewRng.nextGaussian() * stepScale);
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

    private void schedulePosFlushLocked(long delayMs) {
        if (posFlushTask != null && !posFlushTask.isDone()) {
            posFlushTask.cancel(false);
        }
        try {
            posFlushTask = scheduler.schedule(this::safeTick, delayMs, TimeUnit.MILLISECONDS);
        } catch (RuntimeException ignored) {
            // scheduler shutting down
        }
    }

    private void deliverSnapshot(KnobGlideSnapshot snap) {
        if (snap == null || listeners.isEmpty()) {
            return;
        }
        deliver.accept(() -> {
            for (Consumer<KnobGlideSnapshot> listener : listeners) {
                try {
                    listener.accept(snap);
                } catch (RuntimeException e) {
                    LOG.warn("KnobGlideEngine listener threw", e);
                }
            }
        });
    }

    private static double clamp01(double v) {
        return Math.max(0.0, Math.min(1.0, v));
    }
}
