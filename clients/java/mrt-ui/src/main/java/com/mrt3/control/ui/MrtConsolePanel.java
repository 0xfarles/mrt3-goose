package com.mrt3.control.ui;

import java.awt.BorderLayout;
import java.awt.Dimension;
import java.awt.GridLayout;
import java.awt.KeyboardFocusManager;
import java.awt.Rectangle;
import java.awt.event.ActionEvent;
import java.awt.event.KeyEvent;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.Consumer;

import javax.swing.AbstractAction;
import javax.swing.ActionMap;
import javax.swing.BorderFactory;
import javax.swing.InputMap;
import javax.swing.JComponent;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.KeyStroke;
import javax.swing.Scrollable;
import javax.swing.SwingUtilities;
import javax.swing.text.JTextComponent;

import com.mrt3.control.api.MrtApi;
import com.mrt3.control.api.MrtDriver;
import com.mrt3.control.glide.GlideEngine;
import com.mrt3.control.glide.GlideSnapshot;
import com.mrt3.control.glide.KnobGlideEngine;
import com.mrt3.control.glide.KnobGlideSnapshot;
import com.mrt3.control.model.MrtConsoleSnapshot;
import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtProfile;
import com.mrt3.control.model.MrtProfiles;
import com.mrt3.control.model.MrtReply;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.model.MrtState;
import com.mrt3.control.model.PendingRemoteRestore;
import com.mrt3.control.preset.PresetLadder;
import com.mrt3.control.preset.PresetStore;

/**
 * Root embeddable Swing control panel for Magenta RealTime 3 (Hello A2A).
 *
 * <p>Drop directly into any Java host window ({@code javabot}, JamHunter
 * Portal) or run inside {@link MrtStandaloneApp}. Supports both {@link LayoutMode#FULL}
 * (wide studio console) and {@link LayoutMode#COMPACT} (vertical dock).
 *
 * <p><b>Lifecycle:</b> {@link #close()} unregisters this panel's listeners from
 * {@code driver} and {@code glideEngine} without closing host-owned objects.
 */
public final class MrtConsolePanel extends JPanel implements AutoCloseable {

    private static final long serialVersionUID = 1L;

    public enum LayoutMode {
        FULL,
        COMPACT
    }

    private final MrtDriver driver;
    private final PresetStore presetStore;
    private final GlideEngine glideEngine;
    private final KnobGlideEngine knobGlideEngine;
    private final boolean ownsKnobGlideEngine;
    private final boolean fallbackToDemoLadders;
    private final String bridgeNote;

    private final TransportBar transportBar;
    private final LadderPanel ladderPanel;
    private final GlideControlPanel glidePanel;
    private final KnobGlidePanel knobGlidePanel;
    private final RoleAndKnobDeck knobDeck;

    private final Consumer<MrtReply> driverListener = this::onDriverReply;
    private final Consumer<GlideSnapshot> glideListener = this::onGlideSnapshot;
    private final Consumer<KnobGlideSnapshot> knobGlideListener = this::onKnobGlideSnapshot;

    private record GrooveLockRestore(
            Map<MrtKnob, Double> knobs,
            Set<MrtRole> roles,
            boolean heldPromptGlide,
            boolean heldKnobGlide) {
    }

    private final List<Runnable> settingsChangeListeners = new CopyOnWriteArrayList<>();
    private final PendingRemoteRestore pendingRestore;

    private volatile MrtReply lastReply = MrtReply.unreachable("starting");
    private volatile MrtState lastConnectedState;
    private volatile String pendingLadderId = "";
    private volatile long restoreGlideDispatchSeq;
    private String lastPersistentStateKey = "";
    private GlideSnapshot lastGlide;
    private KnobGlideSnapshot lastKnobGlide;
    private volatile GrooveLockRestore grooveLockRestore;
    private int presetTransitionGen;
    private Double presetDipRestoreStyle;
    private volatile boolean presetStyleDipEnabled;
    private String actionMessage = "";
    private boolean closed;

    public MrtConsolePanel(
            MrtDriver driver,
            PresetStore presetStore,
            GlideEngine glideEngine,
            LayoutMode mode,
            String bridgeNote,
            boolean fallbackToDemoLadders) {
        this(driver, presetStore, glideEngine, null, mode, bridgeNote, fallbackToDemoLadders, System::nanoTime);
    }

    /**
     * Full constructor accepting an optional host-owned {@link KnobGlideEngine}.
     * When {@code knobGlideEngine} is {@code null}, this panel creates and owns
     * an internal instance that is closed automatically in {@link #close()}.
     */
    public MrtConsolePanel(
            MrtDriver driver,
            PresetStore presetStore,
            GlideEngine glideEngine,
            KnobGlideEngine knobGlideEngine,
            LayoutMode mode,
            String bridgeNote,
            boolean fallbackToDemoLadders) {
        this(driver, presetStore, glideEngine, knobGlideEngine, mode, bridgeNote,
                fallbackToDemoLadders, System::nanoTime);
    }

    /** Package-private constructor accepting a deterministic nanosecond clock for unit tests. */
    MrtConsolePanel(
            MrtDriver driver,
            PresetStore presetStore,
            GlideEngine glideEngine,
            KnobGlideEngine knobGlideEngine,
            LayoutMode mode,
            String bridgeNote,
            boolean fallbackToDemoLadders,
            java.util.function.LongSupplier restoreClockNanos) {
        super(new BorderLayout(0, 10));
        this.driver = driver;
        this.presetStore = presetStore;
        this.glideEngine = glideEngine;
        this.pendingRestore = new PendingRemoteRestore(
                restoreClockNanos == null ? System::nanoTime : restoreClockNanos);
        this.ownsKnobGlideEngine = (knobGlideEngine == null);
        this.knobGlideEngine = knobGlideEngine != null
                ? knobGlideEngine
                : new KnobGlideEngine(driver, SwingUtilities::invokeLater);
        this.bridgeNote = bridgeNote == null ? "" : bridgeNote;
        this.fallbackToDemoLadders = fallbackToDemoLadders;
        boolean compact = mode == LayoutMode.COMPACT;

        setBackground(ThemeSupport.BG_APP);
        setBorder(BorderFactory.createEmptyBorder(10, 10, 10, 10));

        this.knobDeck = new RoleAndKnobDeck(
                driver,
                this::setActionMessage,
                this::applyProfile,
                this::setGrooveLock,
                this::onManualKnobEdit,
                this::onManualRoleEdit,
                compact);
        this.transportBar = new TransportBar(
                () -> runSimple("play", MrtApi::play),
                () -> runSimple("stop", MrtApi::stop),
                () -> runSimple("reset", MrtApi::resetModel),
                this::onSelectModel,
                this::applyLiveDefaults,
                compact);
        this.ladderPanel = new LadderPanel(
                this::onLadderSelected,
                this::onRungClicked,
                pinned -> glideEngine.setConfig(glideEngine.config().withPinRoles(pinned)),
                this::onPresetSelected,
                this::onSendTextPrompt,
                this::reloadLadders);
        this.glidePanel = new GlideControlPanel(glideEngine);
        this.knobGlidePanel = new KnobGlidePanel(this.knobGlideEngine, this::fireSettingsChanged);

        JPanel body = new JPanel(new BorderLayout(0, 10));
        body.setOpaque(false);

        if (compact) {
            JPanel upper = new JPanel(new BorderLayout(0, 10));
            upper.setOpaque(false);
            upper.add(ladderPanel, BorderLayout.NORTH);
            upper.add(glidePanel, BorderLayout.CENTER);

            JPanel lower = new JPanel(new BorderLayout(0, 10));
            lower.setOpaque(false);
            lower.add(knobGlidePanel, BorderLayout.NORTH);
            lower.add(knobDeck, BorderLayout.CENTER);

            body.add(upper, BorderLayout.NORTH);
            body.add(lower, BorderLayout.CENTER);
        } else {
            JPanel heroDeck = new JPanel(new GridLayout(1, 2, 10, 0));
            heroDeck.setOpaque(false);
            heroDeck.add(ladderPanel);
            heroDeck.add(glidePanel);

            JPanel lower = new JPanel(new BorderLayout(0, 10));
            lower.setOpaque(false);
            lower.add(knobGlidePanel, BorderLayout.NORTH);
            lower.add(knobDeck, BorderLayout.CENTER);

            body.add(heroDeck, BorderLayout.NORTH);
            body.add(lower, BorderLayout.CENTER);
        }

        JPanel scrollContent = new ViewportWidthPanel();
        scrollContent.setOpaque(false);
        scrollContent.setBorder(BorderFactory.createEmptyBorder(0, 0, 0, 4));
        scrollContent.add(body, BorderLayout.NORTH);

        JScrollPane scroll = new JScrollPane(scrollContent,
                JScrollPane.VERTICAL_SCROLLBAR_AS_NEEDED,
                JScrollPane.HORIZONTAL_SCROLLBAR_NEVER);
        scroll.setBorder(BorderFactory.createEmptyBorder());
        scroll.setOpaque(false);
        scroll.getViewport().setOpaque(false);
        scroll.getVerticalScrollBar().setUnitIncrement(16);

        add(transportBar, BorderLayout.NORTH);
        add(scroll, BorderLayout.CENTER);

        reloadLaddersOnEdt();
        installKeyboardShortcuts();

        driver.addStateListener(driverListener);
        glideEngine.addListener(glideListener);
        this.knobGlideEngine.addListener(knobGlideListener);
        refreshAll();
    }

    /**
     * Registers a listener notified on the EDT when console configuration or
     * live settings change (useful for host auto-save debouncing).
     */
    public void addSettingsChangeListener(Runnable listener) {
        if (listener != null) {
            settingsChangeListeners.add(listener);
        }
    }

    public void removeSettingsChangeListener(Runnable listener) {
        settingsChangeListeners.remove(listener);
    }

    private void fireSettingsChanged() {
        if (closed || settingsChangeListeners.isEmpty()) {
            return;
        }
        runOnEdt(() -> {
            if (closed) {
                return;
            }
            for (Runnable r : settingsChangeListeners) {
                try {
                    r.run();
                } catch (RuntimeException ignored) {
                    // isolate host listener failures
                }
            }
        });
    }

    /**
     * Captures an immutable, JSON-serializable snapshot of the complete console
     * configuration and last known live Hello A2A state (strictly excluding
     * hardware {@link MrtKnob#IO_OFFSET_FRAMES}). Safe to call from any thread,
     * including shutdown hooks or background timers, even after Hello A2A has
     * disconnected.
     */
    public MrtConsoleSnapshot captureSnapshot() {
        cancelPendingRestoreIfLadderDispatched();
        MrtConsoleSnapshot pendingSnap = pendingRestore.pendingSnapshot();
        MrtState st = lastConnectedState;
        GrooveLockRestore gl = this.grooveLockRestore;

        String modelName;
        String presetId = "";
        String textPrompt = "";
        Map<String, Double> savedKnobs;
        List<String> savedRoles;

        if (pendingSnap != null) {
            modelName = !pendingSnap.modelName().isBlank()
                    ? pendingSnap.modelName()
                    : (st == null ? "" : st.model());
            presetId = pendingSnap.presetId();
            textPrompt = pendingSnap.textPrompt();
            savedKnobs = !pendingSnap.knobs().isEmpty()
                    ? pendingSnap.knobs()
                    : (st == null ? Map.of() : MrtConsoleSnapshot.extractPersistableKnobs(st.knobs()));
            savedRoles = pendingSnap.roles() != null
                    ? pendingSnap.roles()
                    : MrtConsoleSnapshot.encodeRoles(st != null ? st.roles() : knobDeck.activeRoles());
        } else {
            modelName = st == null ? "" : st.model();
            if (st != null) {
                if ("text".equalsIgnoreCase(st.promptKind())) {
                    textPrompt = st.prompt();
                } else if (!st.promptId().isBlank() && !PresetStore.isGlideStone(st.promptId())) {
                    presetId = st.promptId();
                }
            }
            if (st == null) {
                savedKnobs = Map.of();
            } else if (gl != null && gl.knobs() != null && !gl.knobs().isEmpty()) {
                EnumMap<MrtKnob, Double> preLock = new EnumMap<>(MrtKnob.class);
                preLock.putAll(st.knobs());
                preLock.putAll(gl.knobs());
                savedKnobs = MrtConsoleSnapshot.extractPersistableKnobs(preLock);
            } else {
                savedKnobs = MrtConsoleSnapshot.extractPersistableKnobs(st.knobs());
            }
            Set<MrtRole> liveRoles = (gl != null && gl.roles() != null)
                    ? gl.roles()
                    : (st != null ? st.roles() : knobDeck.activeRoles());
            savedRoles = MrtConsoleSnapshot.encodeRoles(liveRoles);
        }

        PresetLadder curLadder = glideEngine.ladder();
        String ladderId = curLadder != null ? curLadder.id() : pendingLadderId;
        var promptCfg = glideEngine.config();
        var knobCfg = knobGlideEngine.config();
        var fromProf = knobGlideEngine.fromProfile();
        var toProf = knobGlideEngine.toProfile();

        return new MrtConsoleSnapshot(
                MrtConsoleSnapshot.CURRENT_SCHEMA_VERSION,
                modelName,
                ladderId,
                presetId,
                textPrompt,
                promptCfg.pinRoles(),
                promptCfg,
                fromProf == null ? MrtProfiles.TIGHT_POCKET.id() : fromProf.id(),
                toProf == null ? MrtProfiles.TYPE2_SPACE.id() : toProf.id(),
                knobCfg,
                savedKnobs,
                savedRoles,
                knobGlidePanel.isExpanded(),
                knobDeck.isAdvancedExpanded());
    }

    /**
     * Restores a previously captured {@link MrtConsoleSnapshot}. Local UI &amp;
     * LFO configurations restore immediately; remote Hello A2A state (optional
     * model switch, preset/prompt, knobs excluding {@code I/O Offset}, and
     * roles) applies in deterministic order as soon as Hello A2A reports
     * {@code connected && !loading}. Never auto-starts transport or LFOs.
     */
    public void restoreSnapshot(MrtConsoleSnapshot snapshot, boolean switchModel) {
        if (snapshot == null) {
            return;
        }
        runOnEdt(() -> {
            if (closed) {
                return;
            }
            cancelPresetDipState();
            clearGrooveLockState();
            glideEngine.stop();
            knobGlideEngine.stop();

            // 1. Restore Prompt Glide config & Pin Roles
            var promptCfg = snapshot.promptGlide().withPinRoles(snapshot.pinRoles());
            glideEngine.setConfig(promptCfg);
            ladderPanel.setPinRolesSelected(snapshot.pinRoles());
            glidePanel.syncFromEngine();

            // 2. Restore Creativity / Knob Glide endpoints & config
            MrtProfile fromProf = MrtProfiles.byId(snapshot.knobGlideFromId());
            MrtProfile toProf = MrtProfiles.byId(snapshot.knobGlideToId());
            if (fromProf != null && toProf != null) {
                knobGlideEngine.setEndpoints(fromProf, toProf);
            }
            knobGlideEngine.setConfig(snapshot.knobGlide());
            knobGlidePanel.syncFromEngine();

            // 3. Restore selected ladder & drawer expansion states
            this.pendingLadderId = snapshot.ladderId();
            if (!snapshot.ladderId().isBlank()) {
                PresetLadder matched = ladderPanel.selectLadderById(snapshot.ladderId());
                if (matched != null) {
                    glideEngine.setLadder(matched);
                }
            }
            knobGlidePanel.setExpanded(snapshot.knobGlideExpanded());
            knobDeck.setAdvancedExpanded(snapshot.advancedKnobsExpanded());

            // 4. Queue ordered Hello A2A state restore (runs now if connected, else on connect up to 60s)
            this.restoreGlideDispatchSeq = glideEngine.dispatchSeq();
            this.pendingRestore.begin(snapshot, switchModel);
            advancePendingRestoreOnEdt(lastReply);
        });
    }

    private void cancelPendingRestoreIfLadderDispatched() {
        if (pendingRestore.isPending() && glideEngine.dispatchSeq() != restoreGlideDispatchSeq) {
            pendingRestore.cancel();
        }
    }

    private void advancePendingRestoreOnEdt(MrtReply reply) {
        if (closed) {
            return;
        }
        cancelPendingRestoreIfLadderDispatched();
        PendingRemoteRestore.Action action = pendingRestore.advance(reply);
        switch (action.kind()) {
            case NONE -> { }
            case EXPIRED -> setActionMessage(action.message());
            case DISPATCH_MODEL_SWITCH -> {
                long token = action.token();
                String targetModel = action.snapshot().modelName();
                driver.submit(api -> api.selectModel(targetModel), modelReply -> runOnEdt(() -> {
                    if (closed || !pendingRestore.isCurrent(token)) {
                        return;
                    }
                    transportBar.onModelSwitchReply(modelReply.ok());
                    if (!modelReply.ok()) {
                        setActionMessage("Restore model switch failed: " + modelReply.describe());
                        PendingRemoteRestore.Action fallback = pendingRestore.onModelSwitchFailed(token);
                        if (fallback.kind() == PendingRemoteRestore.ActionKind.APPLY_REMOTE_STATE) {
                            applyRestoredRemoteStateOnEdt(fallback.snapshot());
                        }
                    } else {
                        advancePendingRestoreOnEdt(modelReply);
                    }
                }));
            }
            case APPLY_REMOTE_STATE -> applyRestoredRemoteStateOnEdt(action.snapshot());
        }
    }

    private static boolean isRestoreFailure(MrtReply r) {
        return r != null && (!r.ok() || Boolean.FALSE.equals(r.applied()));
    }

    private void applyRestoredRemoteStateOnEdt(MrtConsoleSnapshot snap) {
        if (snap == null) {
            return;
        }
        Map<MrtKnob, Double> targetKnobs = snap.resolveKnobs();
        Set<MrtRole> targetRoles = snap.resolveRoles();
        String targetPreset = snap.presetId();
        String targetText = snap.textPrompt();

        if (targetKnobs.isEmpty() && targetRoles == null && targetPreset.isBlank() && targetText.isBlank()) {
            return;
        }

        driver.submit(api -> {
            MrtReply firstFailure = null;
            MrtReply last = null;
            if (!targetPreset.isBlank() && !PresetStore.isGlideStone(targetPreset)) {
                MrtReply pr = api.selectPreset(targetPreset, targetRoles, false, "restore", null);
                last = pr;
                if (isRestoreFailure(pr)) {
                    firstFailure = pr;
                }
            } else if (!targetText.isBlank()) {
                MrtReply pr = api.prompt(targetText, "restore");
                last = pr;
                if (isRestoreFailure(pr)) {
                    firstFailure = pr;
                }
            } else {
                MrtReply cr = api.claim("restore");
                last = cr;
                if (isRestoreFailure(cr)) {
                    firstFailure = cr;
                }
            }
            if (!targetKnobs.isEmpty()) {
                MrtReply kr = api.knobs(targetKnobs);
                if (kr != null) {
                    last = kr;
                    if (firstFailure == null && isRestoreFailure(kr)) {
                        firstFailure = kr;
                    }
                }
            }
            if (targetRoles != null) {
                MrtReply rr = api.roles(targetRoles);
                if (rr != null) {
                    last = rr;
                    if (firstFailure == null && isRestoreFailure(rr)) {
                        firstFailure = rr;
                    }
                }
            }
            if (firstFailure != null) {
                MrtState latestState = (last != null && last.state() != null)
                        ? last.state()
                        : firstFailure.state();
                return new MrtReply(
                        firstFailure.reachable(),
                        firstFailure.httpStatus(),
                        firstFailure.ok(),
                        firstFailure.error(),
                        last != null ? last.connected() : firstFailure.connected(),
                        firstFailure.applied(),
                        latestState,
                        firstFailure.rawBody(),
                        firstFailure.superseded(),
                        last != null && last.promptEpoch() > 0 ? last.promptEpoch() : firstFailure.promptEpoch(),
                        last != null && !last.promptOwner().isBlank() ? last.promptOwner() : firstFailure.promptOwner());
            }
            return last != null ? last : api.status();
        }, reply -> runOnEdt(() -> {
            if (closed || reply == null) {
                return;
            }
            if (!reply.ok()) {
                setActionMessage("Failed to restore saved A2A state: " + reply.describe());
            } else if (Boolean.FALSE.equals(reply.applied())) {
                String label = !targetPreset.isBlank() ? ("preset '" + targetPreset + "'") : "text prompt";
                setActionMessage("Saved " + label + " was not applied by Hello A2A");
            }
        }));
    }

    /**
     * Returns the Creativity / Knob Glide engine so host apps (e.g.
     * {@code practice-studio}) can bind Beat-1 sections, MIDI triggers, or
     * expression pedals ({@code TriggerEvent.energy(0..1)}) directly.
     */
    public KnobGlideEngine knobGlideEngine() {
        return knobGlideEngine;
    }

    /**
     * Stops any active Knob Glide and applies a named realtime {@link MrtProfile}
     * (knobs + optional roles) cleanly. Safe to call from any thread.
     */
    public void applyProfile(MrtProfile profile) {
        if (profile != null) {
            pendingRestore.cancel();
            cancelPresetDipState();
            clearGrooveLockState();
            knobGlideEngine.applyProfile(profile);
        }
    }

    /** Returns {@code true} while Groove Lock is engaged. */
    public boolean isGrooveLockActive() {
        return grooveLockRestore != null;
    }

    /** Toggles Groove Lock on or off (safe from any thread). */
    public void toggleGrooveLock() {
        runOnEdt(() -> setGrooveLock(!isGrooveLockActive()));
    }

    /**
     * Engages or releases sticky Groove Lock: holds active LFOs and applies
     * {@link MrtProfiles#GROOVE_LOCK_KNOBS} (pinning {@code B+D+K} if currently
     * in {@code Auto}), restoring the exact prior knobs, roles, and LFO hold
     * states when toggled back off.
     */
    public void setGrooveLock(boolean lock) {
        runOnEdt(() -> {
            if (closed) {
                return;
            }
            if (lock == (grooveLockRestore != null)) {
                knobDeck.setGrooveLockSelected(lock);
                return;
            }
            if (lock) {
                pendingRestore.cancel();
                cancelPresetDipState();
                MrtState st = (lastReply != null && lastReply.reachable() && lastReply.connected())
                        ? lastReply.state()
                        : null;
                EnumMap<MrtKnob, Double> savedKnobs = new EnumMap<>(MrtKnob.class);
                for (MrtKnob k : MrtProfiles.GROOVE_LOCK_KNOBS.keySet()) {
                    Double cur = st != null ? st.knobs().get(k) : null;
                    if (cur != null && Double.isFinite(cur)) {
                        savedKnobs.put(k, cur);
                    } else {
                        Double def = MrtProfiles.LIVE_CALIBRATED.get(k);
                        if (def != null) {
                            savedKnobs.put(k, def);
                        }
                    }
                }
                Set<MrtRole> currentRoles = st != null ? st.roles() : knobDeck.activeRoles();
                Set<MrtRole> savedRoles = currentRoles == null ? null : Set.copyOf(currentRoles);
                Set<MrtRole> lockedRoles = (currentRoles == null || currentRoles.isEmpty())
                        ? EnumSet.allOf(MrtRole.class)
                        : null;

                boolean heldPrompt = glideEngine.snapshot().running() && !glideEngine.snapshot().holding();
                boolean heldKnob = knobGlideEngine.snapshot().running() && !knobGlideEngine.snapshot().holding();
                if (heldPrompt) {
                    glideEngine.setHolding(true);
                }
                if (heldKnob) {
                    knobGlideEngine.setHolding(true);
                }
                grooveLockRestore = new GrooveLockRestore(savedKnobs, savedRoles, heldPrompt, heldKnob);
                knobDeck.setGrooveLockSelected(true);
                knobGlideEngine.transitionTo(MrtProfiles.GROOVE_LOCK_KNOBS, lockedRoles, false, null);
            } else {
                GrooveLockRestore restore = grooveLockRestore;
                grooveLockRestore = null;
                knobDeck.setGrooveLockSelected(false);
                if (restore != null) {
                    Consumer<Boolean> resumeLfos = completed -> runOnEdt(() -> {
                        if (!closed && grooveLockRestore == null) {
                            if (restore.heldPromptGlide()) {
                                glideEngine.setHolding(false);
                            }
                            if (restore.heldKnobGlide()) {
                                knobGlideEngine.setHolding(false);
                            }
                        }
                    });
                    knobGlideEngine.transitionTo(restore.knobs(), restore.roles(), false, resumeLfos);
                }
            }
        });
    }

    private void clearGrooveLockState() {
        runOnEdt(() -> {
            if (grooveLockRestore != null) {
                grooveLockRestore = null;
                knobDeck.setGrooveLockSelected(false);
            }
        });
    }

    /**
     * Overrides the {@code ✦ Random} button and {@code R} hotkey with a host
     * action (e.g. {@code practice-studio}'s Prompt Roulette filtered-table
     * randomizer). Pass {@code null} to restore built-in saved-preset randomizing.
     */
    public void setRandomPromptAction(Runnable action, String tooltip) {
        runOnEdt(() -> {
            if (!closed) {
                ladderPanel.setCustomRandomAction(action, tooltip);
            }
        });
    }

    /**
     * Returns the reported active role set, or {@code null} before Hello A2A
     * has reported initial roles (safe to call from any thread).
     */
    public Set<MrtRole> activeRoles() {
        return knobDeck.activeRoles();
    }

    /** Reloads ladder manifests from disk (safe to invoke from any thread). */
    public void reloadLadders() {
        runOnEdt(this::reloadLaddersOnEdt);
    }

    private void reloadLaddersOnEdt() {
        if (closed) {
            return;
        }
        presetStore.reload();
        List<PresetLadder> ladders = presetStore.ladders();
        if (ladders.isEmpty() && fallbackToDemoLadders) {
            ladders = PresetStore.demoLadders();
        }
        ladderPanel.setLadders(ladders);
        if (!ladders.isEmpty()) {
            PresetLadder current = glideEngine.ladder();
            String desiredId = (pendingLadderId != null && !pendingLadderId.isBlank())
                    ? pendingLadderId
                    : (current != null ? current.id() : "");
            PresetLadder chosen = !desiredId.isBlank()
                    ? ladders.stream().filter(l -> l.id().equals(desiredId)).findFirst().orElse(ladders.get(0))
                    : ladders.get(0);
            ladderPanel.selectLadderById(chosen.id());
            glideEngine.setLadder(chosen);
        } else {
            glideEngine.setLadder(null);
        }
    }

    private void onManualKnobEdit(MrtKnob knob, double value) {
        pendingRestore.cancel();
        knobGlideEngine.notifyManualKnobEdit(knob, value);
    }

    private void onManualRoleEdit(Set<MrtRole> roles) {
        pendingRestore.cancel();
    }

    private void onSelectModel(String name) {
        pendingRestore.cancel();
        driver.submit(api -> api.selectModel(name), reply -> runOnEdt(() -> {
            if (closed) {
                return;
            }
            transportBar.onModelSwitchReply(reply.ok());
            setActionMessage(reply.ok() ? "" : "Failed to select model: " + reply.describe());
        }));
    }

    private void cancelPresetDipState() {
        runOnEdt(() -> {
            presetTransitionGen++;
            presetDipRestoreStyle = null;
        });
    }

    private void onLadderSelected(PresetLadder ladder) {
        cancelPresetDipState();
        this.pendingLadderId = ladder == null ? "" : ladder.id();
        glideEngine.setLadder(ladder);
        fireSettingsChanged();
    }

    private void onRungClicked(int rungIndex) {
        pendingRestore.cancel();
        cancelPresetDipState();
        glideEngine.jumpToRung(rungIndex);
    }

    /**
     * Triggers the {@code ✦ Random} action (host override if installed, else
     * picks a random non-glide saved preset and dispatches it live to Hello A2A).
     */
    public String selectRandomPreset() {
        return ladderPanel.triggerRandomPrompt();
    }

    static final double PRESET_DIP_STYLE_FLOOR = 0.4;

    /**
     * Returns whether console preset clicks dip Style Strength before swapping
     * when Smooth switch is enabled. Defaults to {@code false}.
     */
    public boolean isPresetStyleDipEnabled() {
        return presetStyleDipEnabled;
    }

    /** Enables or disables the Style Strength dip around console preset clicks. */
    public void setPresetStyleDipEnabled(boolean enabled) {
        this.presetStyleDipEnabled = enabled;
    }

    /**
     * Prepares the console for an external prompt takeover (e.g. Practice Studio's
     * Prompt Roulette Random action): stops {@link GlideEngine}, cancels any pending
     * restore, and cancels any active preset Style Strength dip.
     */
    public void beginExternalPromptTakeover() {
        pendingRestore.cancel();
        cancelPresetDipState();
        glideEngine.stop();
    }

    private void onPresetSelected(String presetId) {
        pendingRestore.cancel();
        glideEngine.stop();
        boolean pinRoles = ladderPanel.isPinRolesSelected();
        boolean smooth = glideEngine.config().smoothTransitions();
        MrtState st = (lastReply != null && lastReply.reachable() && lastReply.connected())
                ? lastReply.state()
                : null;
        double liveStyle = presetDipRestoreStyle != null
                ? presetDipRestoreStyle
                : (st != null && st.knobs().containsKey(MrtKnob.STYLE_STRENGTH)
                        ? st.knobs().get(MrtKnob.STYLE_STRENGTH)
                        : MrtProfiles.LIVE_CALIBRATED.get(MrtKnob.STYLE_STRENGTH));

        if (!presetStyleDipEnabled || !smooth || st == null || liveStyle <= PRESET_DIP_STYLE_FLOOR + 0.10) {
            presetTransitionGen++;
            presetDipRestoreStyle = null;
            dispatchPresetNow(presetId, pinRoles, null, null);
            return;
        }

        int myGen = ++presetTransitionGen;
        presetDipRestoreStyle = liveStyle;
        double totalSec = glideEngine.config().transitionSec();
        double dipSec = Math.max(0.5, totalSec * 0.35);
        double bloomSec = Math.max(0.5, totalSec * 0.65);

        // Claim prompt ownership immediately so any running morph stops before the dip finishes
        var claimEpochRef = new java.util.concurrent.atomic.AtomicReference<Long>();
        driver.submit(api -> api.claim("console-preset"), claimReply -> {
            if (claimReply != null && claimReply.ok() && claimReply.promptEpoch() > 0) {
                claimEpochRef.set(claimReply.promptEpoch());
            }
        });

        knobGlideEngine.transitionTo(
                Map.of(MrtKnob.STYLE_STRENGTH, PRESET_DIP_STYLE_FLOOR),
                null,
                false,
                true,
                dipSec,
                completed -> runOnEdt(() -> {
                    if (!Boolean.TRUE.equals(completed) || closed || presetTransitionGen != myGen) {
                        return;
                    }
                    dispatchPresetNow(presetId, pinRoles, claimEpochRef.get(), () -> runOnEdt(() -> {
                        if (closed || presetTransitionGen != myGen) {
                            return;
                        }
                        Double restore = presetDipRestoreStyle;
                        presetDipRestoreStyle = null;
                        if (restore != null) {
                            knobGlideEngine.transitionTo(
                                    Map.of(MrtKnob.STYLE_STRENGTH, restore),
                                    null,
                                    false,
                                    true,
                                    bloomSec,
                                    null);
                        }
                    }));
                }));
    }

    private void dispatchPresetNow(String presetId, boolean pinRoles, Long ifEpoch, Runnable afterApplied) {
        driver.submit(
                api -> api.selectPreset(presetId, null, pinRoles, "console-preset", ifEpoch),
                reply -> runOnEdt(() -> {
                    if (closed) {
                        return;
                    }
                    if (!reply.ok()) {
                        setActionMessage("Failed to select preset: " + reply.describe());
                    } else if (Boolean.FALSE.equals(reply.applied())) {
                        setActionMessage("Preset '" + presetId + "' was not applied by Hello A2A");
                    } else {
                        setActionMessage("");
                    }
                    if (afterApplied != null) {
                        afterApplied.run();
                    }
                }));
    }

    private void onSendTextPrompt(String text) {
        pendingRestore.cancel();
        runSimple("set prompt", api -> api.prompt(text, "text"));
    }

    private void applyLiveDefaults() {
        pendingRestore.cancel();
        cancelPresetDipState();
        clearGrooveLockState();
        knobGlideEngine.transitionTo(MrtProfiles.LIVE_CALIBRATED, null, true, null);
    }

    private void runSimple(String label, java.util.function.Function<MrtApi, MrtReply> fn) {
        driver.submit(fn, reply -> runOnEdt(() -> {
            if (closed) {
                return;
            }
            setActionMessage(reply.ok() ? "" : "Failed to " + label + ": " + reply.describe());
        }));
    }

    private void setActionMessage(String msg) {
        runOnEdt(() -> {
            if (closed) {
                return;
            }
            this.actionMessage = msg == null ? "" : msg;
            refreshAll();
        });
    }

    private void onDriverReply(MrtReply reply) {
        runOnEdt(() -> {
            if (closed) {
                return;
            }
            this.lastReply = reply;
            if (reply != null && reply.reachable() && reply.connected() && reply.state() != null) {
                this.lastConnectedState = reply.state();
                advancePendingRestoreOnEdt(reply);
                String nextKey = persistentStateKey(reply.state());
                if (!lastPersistentStateKey.isEmpty() && !lastPersistentStateKey.equals(nextKey)) {
                    fireSettingsChanged();
                }
                lastPersistentStateKey = nextKey;
            } else {
                advancePendingRestoreOnEdt(reply);
            }
            refreshAll();
        });
    }

    private static String persistentStateKey(MrtState st) {
        StringBuilder sb = new StringBuilder(128);
        sb.append(st.model()).append('|')
                .append(st.promptKind()).append('|')
                .append(st.promptId()).append('|')
                .append(st.prompt()).append('|')
                .append(st.roles()).append('|');
        for (MrtKnob k : MrtKnob.values()) {
            if (MrtConsoleSnapshot.isPersistableKnob(k)) {
                Double v = st.knobs().get(k);
                if (v != null && Double.isFinite(v)) {
                    sb.append(k.param()).append('=').append(k.toStep(v)).append(';');
                }
            }
        }
        return sb.toString();
    }

    private void onGlideSnapshot(GlideSnapshot snap) {
        runOnEdt(() -> {
            if (closed) {
                return;
            }
            cancelPendingRestoreIfLadderDispatched();
            boolean cfgChanged = this.lastGlide != null && snap != null
                    && !this.lastGlide.config().equals(snap.config());
            this.lastGlide = snap;
            refreshAll();
            if (cfgChanged) {
                fireSettingsChanged();
            }
        });
    }

    private void onKnobGlideSnapshot(KnobGlideSnapshot snap) {
        runOnEdt(() -> {
            if (closed) {
                return;
            }
            boolean cfgChanged = this.lastKnobGlide != null && snap != null
                    && (!this.lastKnobGlide.config().equals(snap.config())
                            || !java.util.Objects.equals(this.lastKnobGlide.fromProfile(), snap.fromProfile())
                            || !java.util.Objects.equals(this.lastKnobGlide.toProfile(), snap.toProfile()));
            this.lastKnobGlide = snap;
            refreshAll();
            if (cfgChanged) {
                fireSettingsChanged();
            }
        });
    }

    private void refreshAll() {
        boolean connected = lastReply != null && lastReply.reachable() && lastReply.connected();
        MrtState state = connected ? lastReply.state() : null;
        transportBar.update(lastReply, bridgeNote, actionMessage);
        knobDeck.updateState(connected, state);
        ladderPanel.updateState(
                connected,
                state,
                lastGlide == null ? "" : lastGlide.activePresetId(),
                lastGlide == null ? "" : lastGlide.activeRungLabel(),
                lastGlide == null ? 0 : lastGlide.activeStepIndex(),
                lastGlide == null ? 0 : lastGlide.totalSteps());
        glidePanel.update(lastGlide, glideEngine.ladder(), connected);
        knobGlidePanel.update(lastKnobGlide, connected);
    }

    private void installKeyboardShortcuts() {
        InputMap im = getInputMap(JComponent.WHEN_ANCESTOR_OF_FOCUSED_COMPONENT);
        ActionMap am = getActionMap();

        bindKey(im, am, KeyStroke.getKeyStroke(KeyEvent.VK_SPACE, 0), "mrt.togglePlay", () -> {
            MrtState st = lastReply != null ? lastReply.state() : null;
            if (st != null && st.playing()) {
                runSimple("stop", MrtApi::stop);
            } else {
                runSimple("play", MrtApi::play);
            }
        });
        for (int i = 0; i < 4; i++) {
            int rungIdx = i;
            bindKey(im, am, KeyStroke.getKeyStroke(KeyEvent.VK_1 + i, 0), "mrt.rung" + i,
                    () -> glideEngine.jumpToRung(rungIdx));
        }
        bindKey(im, am, KeyStroke.getKeyStroke(KeyEvent.VK_OPEN_BRACKET, 0), "mrt.prevStep",
                () -> glideEngine.nudge(-1));
        bindKey(im, am, KeyStroke.getKeyStroke(KeyEvent.VK_CLOSE_BRACKET, 0), "mrt.nextStep",
                () -> glideEngine.nudge(1));
        bindKey(im, am, KeyStroke.getKeyStroke(KeyEvent.VK_G, 0), "mrt.toggleGlide", () -> {
            if (glideEngine.snapshot().running()) {
                glideEngine.toggleHold();
            } else {
                glideEngine.start();
            }
        });
        bindKey(im, am, KeyStroke.getKeyStroke(KeyEvent.VK_B, 0), "mrt.blindReveal",
                transportBar::toggleBlindReveal);
        bindKey(im, am, KeyStroke.getKeyStroke(KeyEvent.VK_R, 0), "mrt.randomPreset",
                this::selectRandomPreset);
        bindKey(im, am, KeyStroke.getKeyStroke(KeyEvent.VK_L, 0), "mrt.grooveLock",
                this::toggleGrooveLock);
    }

    private static void bindKey(InputMap im, ActionMap am, KeyStroke ks, String name, Runnable action) {
        im.put(ks, name);
        am.put(name, new AbstractAction() {
            private static final long serialVersionUID = 1L;

            @Override
            public void actionPerformed(ActionEvent e) {
                var focusOwner = KeyboardFocusManager.getCurrentKeyboardFocusManager().getFocusOwner();
                if (focusOwner instanceof JTextComponent) {
                    return;
                }
                action.run();
            }
        });
    }

    private static void runOnEdt(Runnable task) {
        if (SwingUtilities.isEventDispatchThread()) {
            task.run();
        } else {
            SwingUtilities.invokeLater(task);
        }
    }

    /**
     * Detaches this panel from {@code driver} and {@code glideEngine} without
     * closing host-owned instances.
     */
    @Override
    public void close() {
        driver.removeStateListener(driverListener);
        glideEngine.removeListener(glideListener);
        knobGlideEngine.removeListener(knobGlideListener);
        if (ownsKnobGlideEngine) {
            knobGlideEngine.close();
        }
        runOnEdt(() -> closed = true);
    }

    /** Tracks JScrollPane viewport width cleanly so compact cards never clip under the vertical scrollbar. */
    private static final class ViewportWidthPanel extends JPanel implements Scrollable {
        private static final long serialVersionUID = 1L;

        ViewportWidthPanel() {
            super(new BorderLayout());
        }

        @Override
        public Dimension getPreferredScrollableViewportSize() {
            return getPreferredSize();
        }

        @Override
        public int getScrollableUnitIncrement(Rectangle visibleRect, int orientation, int direction) {
            return 16;
        }

        @Override
        public int getScrollableBlockIncrement(Rectangle visibleRect, int orientation, int direction) {
            return Math.max(48, visibleRect.height - 32);
        }

        @Override
        public boolean getScrollableTracksViewportWidth() {
            return true;
        }

        @Override
        public boolean getScrollableTracksViewportHeight() {
            return false;
        }
    }

    // ---- Package-private accessors for tests ----
    TransportBar transportBar() { return transportBar; }
    LadderPanel ladderPanel() { return ladderPanel; }
    GlideControlPanel glideControlPanel() { return glidePanel; }
    KnobGlidePanel knobGlidePanel() { return knobGlidePanel; }
    RoleAndKnobDeck knobDeck() { return knobDeck; }
}
