package com.mrt3.control.ui;

import java.awt.BorderLayout;
import java.awt.GridLayout;
import java.awt.KeyboardFocusManager;
import java.awt.event.ActionEvent;
import java.awt.event.KeyEvent;
import java.util.List;
import java.util.Set;
import java.util.function.Consumer;

import javax.swing.AbstractAction;
import javax.swing.ActionMap;
import javax.swing.BorderFactory;
import javax.swing.InputMap;
import javax.swing.JComponent;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.KeyStroke;
import javax.swing.SwingUtilities;
import javax.swing.text.JTextComponent;

import com.mrt3.control.api.MrtApi;
import com.mrt3.control.api.MrtDriver;
import com.mrt3.control.glide.GlideEngine;
import com.mrt3.control.glide.GlideSnapshot;
import com.mrt3.control.model.MrtProfiles;
import com.mrt3.control.model.MrtReply;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.model.MrtState;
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
    private final boolean fallbackToDemoLadders;
    private final String bridgeNote;

    private final TransportBar transportBar;
    private final LadderPanel ladderPanel;
    private final GlideControlPanel glidePanel;
    private final RoleAndKnobDeck knobDeck;

    private final Consumer<MrtReply> driverListener = this::onDriverReply;
    private final Consumer<GlideSnapshot> glideListener = this::onGlideSnapshot;

    private MrtReply lastReply = MrtReply.unreachable("starting");
    private GlideSnapshot lastGlide;
    private String actionMessage = "";
    private boolean closed;

    public MrtConsolePanel(
            MrtDriver driver,
            PresetStore presetStore,
            GlideEngine glideEngine,
            LayoutMode mode,
            String bridgeNote,
            boolean fallbackToDemoLadders) {
        super(new BorderLayout(0, 10));
        this.driver = driver;
        this.presetStore = presetStore;
        this.glideEngine = glideEngine;
        this.bridgeNote = bridgeNote == null ? "" : bridgeNote;
        this.fallbackToDemoLadders = fallbackToDemoLadders;
        boolean compact = mode == LayoutMode.COMPACT;

        setBackground(ThemeSupport.BG_APP);
        setBorder(BorderFactory.createEmptyBorder(10, 10, 10, 10));

        this.knobDeck = new RoleAndKnobDeck(driver, this::setActionMessage, compact);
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

        JPanel heroDeck = new JPanel(compact
                ? new GridLayout(2, 1, 0, 10)
                : new GridLayout(1, 2, 10, 0));
        heroDeck.setOpaque(false);
        heroDeck.add(ladderPanel);
        heroDeck.add(glidePanel);

        JPanel body = new JPanel(new BorderLayout(0, 10));
        body.setOpaque(false);
        body.add(heroDeck, BorderLayout.NORTH);
        body.add(knobDeck, BorderLayout.CENTER);

        JPanel scrollContent = new JPanel(new BorderLayout());
        scrollContent.setOpaque(false);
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
        refreshAll();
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
            PresetLadder chosen = current != null
                    ? ladders.stream().filter(l -> l.id().equals(current.id())).findFirst().orElse(ladders.get(0))
                    : ladders.get(0);
            glideEngine.setLadder(chosen);
        } else {
            glideEngine.setLadder(null);
        }
    }

    private void onSelectModel(String name) {
        driver.submit(api -> api.selectModel(name), reply -> runOnEdt(() -> {
            if (closed) {
                return;
            }
            transportBar.onModelSwitchReply(reply.ok());
            setActionMessage(reply.ok() ? "" : "Failed to select model: " + reply.describe());
        }));
    }

    private void onLadderSelected(PresetLadder ladder) {
        glideEngine.setLadder(ladder);
    }

    private void onRungClicked(int rungIndex) {
        glideEngine.jumpToRung(rungIndex);
    }

    private void onPresetSelected(String presetId) {
        Set<MrtRole> pinned = ladderPanel.isPinRolesSelected() ? knobDeck.activeRoles() : null;
        driver.submit(api -> api.selectPreset(presetId, pinned), reply -> runOnEdt(() -> {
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
        }));
    }

    private void onSendTextPrompt(String text) {
        runSimple("set prompt", api -> api.prompt(text));
    }

    private void applyLiveDefaults() {
        runSimple("apply live defaults", api -> api.knobs(MrtProfiles.LIVE_CALIBRATED));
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
            refreshAll();
        });
    }

    private void onGlideSnapshot(GlideSnapshot snap) {
        runOnEdt(() -> {
            if (closed) {
                return;
            }
            this.lastGlide = snap;
            refreshAll();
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
        runOnEdt(() -> closed = true);
    }

    // ---- Package-private accessors for tests ----
    TransportBar transportBar() { return transportBar; }
    LadderPanel ladderPanel() { return ladderPanel; }
    GlideControlPanel glideControlPanel() { return glidePanel; }
    RoleAndKnobDeck knobDeck() { return knobDeck; }
}
