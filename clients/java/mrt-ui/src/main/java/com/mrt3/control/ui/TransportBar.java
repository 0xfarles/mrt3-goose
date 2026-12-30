package com.mrt3.control.ui;

import java.awt.BorderLayout;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.GridLayout;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Deque;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.function.Consumer;

import javax.swing.BorderFactory;
import javax.swing.Box;
import javax.swing.DefaultComboBoxModel;
import javax.swing.JButton;
import javax.swing.JComboBox;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JToggleButton;

import com.mrt3.control.model.MrtProfiles;
import com.mrt3.control.model.MrtReply;
import com.mrt3.control.model.MrtState;
import com.mrt3.control.model.MrtTelemetry;

/**
 * Top transport, connection status, model selector (+ Blind A/B mode),
 * Live Defaults button, stereo I/O peak meters, silence countdown, and
 * {@code busyMs} / recent-resync GPU health pill.
 */
final class TransportBar extends JPanel {

    private static final long serialVersionUID = 1L;
    private static final long RESYNC_WINDOW_MS = 30_000L;
    private static final long SWITCH_FALLBACK_TIMEOUT_MS = 12_000L;

    private final StatusLight light = new StatusLight();
    private final JLabel statusLabel = new JLabel("Waiting for bridge…");
    private final JButton playBtn = new JButton("▶ Play");
    private final JButton stopBtn = new JButton("■ Stop");
    private final JButton resetBtn = new JButton("↺ Reset");

    private final JComboBox<String> modelCombo = new JComboBox<>();
    private final JToggleButton blindToggle = new JToggleButton("Blind A/B");
    private final JButton blindABtn = new JButton("Model A");
    private final JButton blindBBtn = new JButton("Model B");
    private final JButton revealBtn = new JButton("Reveal");
    private final JButton defaultsBtn = new JButton("★ Live Defaults");

    private final MeterStrip meters = new MeterStrip();
    private final JLabel healthLabel = new JLabel("GPU: -- ms");

    private final Runnable onPlay;
    private final Runnable onStop;
    private final Runnable onReset;
    private final Consumer<String> onSelectModel;
    private final Runnable onApplyLiveDefaults;
    private final boolean compact;

    private boolean syncing;
    private boolean lastConnected;
    private boolean lastLoading;
    private List<String> knownModels = List.of();
    private String actualModel = "";
    private boolean modelSwitchPending;
    private boolean sawLoadingDuringSwitch;
    private String pendingTargetModel = "";
    private long modelSwitchStartMs;

    private boolean blindActive;
    private boolean blindRevealed;
    private String blindSlotA = "";
    private String blindSlotB = "";
    private final Random rng = new Random();

    private final Deque<long[]> resyncHistory = new ArrayDeque<>();
    private long lastResyncTotal = -1L;

    TransportBar(
            Runnable onPlay,
            Runnable onStop,
            Runnable onReset,
            Consumer<String> onSelectModel,
            Runnable onApplyLiveDefaults,
            boolean compact) {
        super(new BorderLayout(0, 6));
        this.onPlay = onPlay;
        this.onStop = onStop;
        this.onReset = onReset;
        this.onSelectModel = onSelectModel;
        this.onApplyLiveDefaults = onApplyLiveDefaults;
        this.compact = compact;

        setBackground(ThemeSupport.BG_CARD);
        setBorder(ThemeSupport.cardBorder());
        build();
    }

    private void build() {
        statusLabel.setForeground(ThemeSupport.TEXT_PRIMARY);
        statusLabel.setFont(statusLabel.getFont().deriveFont(Font.BOLD, 12f));

        for (javax.swing.AbstractButton btn : List.of(
                playBtn, stopBtn, resetBtn, blindToggle, blindABtn, blindBBtn, revealBtn, defaultsBtn)) {
            btn.setFocusable(false);
        }

        playBtn.addActionListener(e -> onPlay.run());
        stopBtn.addActionListener(e -> onStop.run());
        resetBtn.addActionListener(e -> onReset.run());
        resetBtn.setToolTipText("Reset MRT3 audio ring buffers & streaming history");

        modelCombo.setFocusable(false);
        modelCombo.setPreferredSize(new Dimension(compact ? 190 : 235, 28));
        modelCombo.addActionListener(e -> {
            if (!syncing && !blindActive && !modelSwitchPending && !lastLoading) {
                String sel = (String) modelCombo.getSelectedItem();
                if (sel != null && !sel.isBlank() && !sel.equals(actualModel)) {
                    beginModelSwitch(sel);
                }
            }
        });

        blindToggle.setToolTipText("Hide model names behind randomized Model A / Model B buttons for honest ear tests");
        blindToggle.addActionListener(e -> toggleBlindMode());
        blindABtn.addActionListener(e -> {
            if (blindActive && !blindSlotA.isBlank() && !modelSwitchPending && !lastLoading) {
                beginModelSwitch(blindSlotA);
            }
        });
        blindBBtn.addActionListener(e -> {
            if (blindActive && !blindSlotB.isBlank() && !modelSwitchPending && !lastLoading) {
                beginModelSwitch(blindSlotB);
            }
        });
        revealBtn.addActionListener(e -> toggleBlindReveal());
        blindABtn.setVisible(false);
        blindBBtn.setVisible(false);
        revealBtn.setVisible(false);

        defaultsBtn.setToolTipText("Apply calibrated live A2A knobs (Coherence 1.0, Style k=4, Auto-Inc OFF, Input 1.2)");
        defaultsBtn.addActionListener(e -> onApplyLiveDefaults.run());

        JPanel left = new JPanel(new FlowLayout(FlowLayout.LEFT, 6, 0));
        left.setOpaque(false);
        left.add(light);
        left.add(statusLabel);
        left.add(Box.createHorizontalStrut(compact ? 4 : 8));
        left.add(playBtn);
        left.add(stopBtn);
        left.add(resetBtn);

        JPanel right = new JPanel(new FlowLayout(compact ? FlowLayout.LEFT : FlowLayout.RIGHT, 6, 0));
        right.setOpaque(false);
        right.add(modelCombo);
        right.add(blindABtn);
        right.add(blindBBtn);
        right.add(revealBtn);
        right.add(blindToggle);
        right.add(defaultsBtn);

        JPanel headerPanel;
        if (compact) {
            headerPanel = new JPanel(new GridLayout(2, 1, 0, 4));
            headerPanel.setOpaque(false);
            headerPanel.add(left);
            headerPanel.add(right);
        } else {
            headerPanel = new JPanel(new BorderLayout(8, 0));
            headerPanel.setOpaque(false);
            headerPanel.add(left, BorderLayout.WEST);
            headerPanel.add(right, BorderLayout.EAST);
        }

        healthLabel.setFont(healthLabel.getFont().deriveFont(Font.BOLD, 11.5f));
        healthLabel.setForeground(ThemeSupport.TEXT_MUTED);
        healthLabel.setBorder(BorderFactory.createEmptyBorder(0, 8, 0, 2));

        JPanel bottomRow = new JPanel(new BorderLayout(10, 0));
        bottomRow.setOpaque(false);
        bottomRow.add(meters, BorderLayout.CENTER);
        bottomRow.add(healthLabel, BorderLayout.EAST);

        add(headerPanel, BorderLayout.NORTH);
        add(bottomRow, BorderLayout.SOUTH);
    }

    private void beginModelSwitch(String targetModel) {
        modelSwitchPending = true;
        sawLoadingDuringSwitch = false;
        pendingTargetModel = targetModel;
        modelSwitchStartMs = System.currentTimeMillis();
        refreshModelControls(lastConnected, lastLoading);
        onSelectModel.accept(targetModel);
    }

    /** Called when an async model-select request returns from {@code MrtDriver}. */
    void onModelSwitchReply(boolean ok) {
        if (!ok) {
            modelSwitchPending = false;
            sawLoadingDuringSwitch = false;
            pendingTargetModel = "";
            refreshModelControls(lastConnected, lastLoading);
        }
    }

    void update(MrtReply reply, String bridgeNote, String actionMessage) {
        syncing = true;
        try {
            boolean connected = reply != null && reply.reachable() && reply.connected();
            MrtState state = connected ? reply.state() : null;
            boolean loading = state != null && state.loading();
            this.lastConnected = connected;
            this.lastLoading = loading;

            if (!connected) {
                modelSwitchPending = false;
                sawLoadingDuringSwitch = false;
                pendingTargetModel = "";
                resyncHistory.clear();
                lastResyncTotal = -1L;
            } else if (modelSwitchPending) {
                if (loading) {
                    sawLoadingDuringSwitch = true;
                } else {
                    boolean reachedTarget = !pendingTargetModel.isBlank()
                            && state != null
                            && pendingTargetModel.equals(state.model());
                    boolean timedOut = (System.currentTimeMillis() - modelSwitchStartMs) > SWITCH_FALLBACK_TIMEOUT_MS;
                    if (sawLoadingDuringSwitch || reachedTarget || timedOut) {
                        modelSwitchPending = false;
                        sawLoadingDuringSwitch = false;
                        pendingTargetModel = "";
                    }
                }
            }

            String actionSuffix = (actionMessage != null && !actionMessage.isBlank())
                    ? " • " + actionMessage
                    : "";
            if (reply == null || !reply.reachable()) {
                light.setState(StatusLight.State.DOWN);
                String base = bridgeNote != null && !bridgeNote.isBlank()
                        ? bridgeNote
                        : "Bridge offline (127.0.0.1:62422)";
                statusLabel.setText(base + actionSuffix);
            } else if (!connected) {
                light.setState(StatusLight.State.WAITING);
                statusLabel.setText("Bridge ready — open Hello A2A" + actionSuffix);
            } else if (loading || modelSwitchPending) {
                light.setState(StatusLight.State.LOADING);
                statusLabel.setText("Loading model…" + actionSuffix);
            } else if (state != null && state.playing()
                    && state.silenceCountdown() != null && state.silenceCountdown() > 0) {
                light.setState(StatusLight.State.LOADING);
                statusLabel.setText("Warming up (" + state.silenceCountdown() + "s)…");
            } else {
                light.setState(StatusLight.State.READY);
                String playWord = (state != null && state.playing()) ? "Playing" : "Connected";
                String note = !actionSuffix.isEmpty()
                        ? actionSuffix
                        : (state != null && !state.error().isBlank() ? " • " + state.error() : "");
                statusLabel.setText(playWord + note);
            }

            playBtn.setEnabled(connected && !loading && !modelSwitchPending);
            stopBtn.setEnabled(connected);
            resetBtn.setEnabled(connected && !loading && !modelSwitchPending);
            defaultsBtn.setEnabled(connected && !loading);

            if (state != null) {
                actualModel = state.model();
                if (!state.localModels().isEmpty() && !state.localModels().equals(knownModels)) {
                    knownModels = state.localModels();
                    modelCombo.setModel(new DefaultComboBoxModel<>(knownModels.toArray(String[]::new)));
                }
                if (!actualModel.isBlank()) {
                    modelCombo.setSelectedItem(actualModel);
                }

                boolean isCalibrated = MrtProfiles.matches(state.knobs(), MrtProfiles.LIVE_CALIBRATED);
                defaultsBtn.setForeground(isCalibrated ? ThemeSupport.STATUS_GREEN : ThemeSupport.TEXT_PRIMARY);
                playBtn.setForeground(state.playing() ? ThemeSupport.STATUS_GREEN : ThemeSupport.TEXT_PRIMARY);

                updateTelemetry(state.telemetry(), state.playing());
            } else {
                meters.setTelemetry(null);
                healthLabel.setText("GPU: -- ms");
                healthLabel.setForeground(ThemeSupport.TEXT_MUTED);
            }

            refreshModelControls(connected, loading);
        } finally {
            syncing = false;
        }
    }

    private void updateTelemetry(MrtTelemetry tel, boolean playing) {
        meters.setTelemetry(tel);
        if (tel == null || (!playing && tel.frameMs() <= 0.01 && tel.busyMs() <= 0.01)) {
            healthLabel.setText("GPU: idle  •  0 recent resyncs");
            healthLabel.setForeground(ThemeSupport.TEXT_MUTED);
            return;
        }

        long nowMs = tel.timestampMs() > 0 ? tel.timestampMs() : System.currentTimeMillis();
        long totalResyncs = Math.max(0L, tel.resyncEvents());
        if (lastResyncTotal >= 0 && totalResyncs < lastResyncTotal) {
            resyncHistory.clear();
        }
        lastResyncTotal = totalResyncs;
        resyncHistory.addLast(new long[] {nowMs, totalResyncs});
        while (resyncHistory.size() > 1 && (nowMs - resyncHistory.peekFirst()[0]) > RESYNC_WINDOW_MS) {
            resyncHistory.removeFirst();
        }
        long recentResyncs = resyncHistory.isEmpty()
                ? 0L
                : Math.max(0L, totalResyncs - resyncHistory.peekFirst()[1]);

        double busy = tel.busyMs() > 0.01 ? tel.busyMs() : tel.frameMs();
        String text = String.format(Locale.ROOT, "GPU: %.1f ms busy / 40 ms  •  %d resyncs (30s)",
                busy, recentResyncs);
        healthLabel.setText(text);
        if (recentResyncs > 0 || busy >= 36.0) {
            healthLabel.setForeground(ThemeSupport.STATUS_RED);
        } else if (busy >= 30.0) {
            healthLabel.setForeground(ThemeSupport.ACCENT_AMBER);
        } else {
            healthLabel.setForeground(ThemeSupport.STATUS_GREEN);
        }
    }

    void toggleBlindMode() {
        if (modelSwitchPending || lastLoading) {
            blindToggle.setSelected(blindActive);
            return;
        }
        if (!blindActive) {
            if (knownModels.size() < 2) {
                blindToggle.setSelected(false);
                return;
            }
            List<String> pair = pickBlindPair(knownModels, actualModel);
            Collections.shuffle(pair, rng);
            blindSlotA = pair.get(0);
            blindSlotB = pair.get(1);
            blindActive = true;
            blindRevealed = false;
            blindToggle.setSelected(true);
            beginModelSwitch(blindSlotA);
        } else {
            blindActive = false;
            blindRevealed = false;
            blindToggle.setSelected(false);
        }
        refreshModelControls(lastConnected, lastLoading);
    }

    void toggleBlindReveal() {
        if (!blindActive) {
            return;
        }
        blindRevealed = !blindRevealed;
        refreshModelControls(lastConnected, lastLoading);
    }

    private void refreshModelControls(boolean connected, boolean loading) {
        boolean locked = !connected || loading || modelSwitchPending;
        boolean canBlind = !locked && knownModels.size() >= 2;
        blindToggle.setEnabled(canBlind || (blindActive && !locked));
        modelCombo.setEnabled(!locked && !blindActive);

        modelCombo.setVisible(!blindActive);
        blindABtn.setVisible(blindActive);
        blindBBtn.setVisible(blindActive);
        revealBtn.setVisible(blindActive);
        if (!blindActive) {
            return;
        }
        blindABtn.setEnabled(!locked);
        blindBBtn.setEnabled(!locked);
        revealBtn.setEnabled(true);
        boolean aActive = actualModel.equals(blindSlotA);
        boolean bActive = actualModel.equals(blindSlotB);
        blindABtn.setText(blindRevealed ? "A: " + shortModel(blindSlotA) : (aActive ? "● Model A" : "Model A"));
        blindBBtn.setText(blindRevealed ? "B: " + shortModel(blindSlotB) : (bActive ? "● Model B" : "Model B"));
        blindABtn.setForeground(aActive ? ThemeSupport.ACCENT_TEAL : ThemeSupport.TEXT_PRIMARY);
        blindBBtn.setForeground(bActive ? ThemeSupport.ACCENT_TEAL : ThemeSupport.TEXT_PRIMARY);
        revealBtn.setText(blindRevealed ? "Hide" : "Reveal");
    }

    private static List<String> pickBlindPair(List<String> models, String current) {
        List<String> pair = new ArrayList<>(2);
        String stock = null;
        String custom = null;
        for (String m : models) {
            String low = m.toLowerCase(Locale.ROOT);
            if (stock == null && (low.contains("base") || low.contains("stock"))) {
                stock = m;
            } else if (custom == null) {
                custom = m;
            }
        }
        if (custom != null && stock != null) {
            pair.add(custom);
            pair.add(stock);
            return pair;
        }
        if (current != null && !current.isBlank() && models.contains(current)) {
            pair.add(current);
        }
        for (String m : models) {
            if (pair.size() < 2 && !pair.contains(m)) {
                pair.add(m);
            }
        }
        return pair;
    }

    private static String shortModel(String name) {
        if (name == null) {
            return "";
        }
        return name.length() <= 18 ? name : name.substring(0, 16) + "…";
    }

    // ---- Test accessors ----
    JButton playButton() { return playBtn; }
    JButton stopButton() { return stopBtn; }
    JButton liveDefaultsButton() { return defaultsBtn; }
    JComboBox<String> modelCombo() { return modelCombo; }
    JToggleButton blindToggleButton() { return blindToggle; }
    JButton blindAButton() { return blindABtn; }
    JButton blindBButton() { return blindBBtn; }
    JButton revealButton() { return revealBtn; }
    JLabel statusLabel() { return statusLabel; }
    JLabel healthLabel() { return healthLabel; }
    boolean isBlindActive() { return blindActive; }
    boolean isBlindRevealed() { return blindRevealed; }
    StatusLight statusLight() { return light; }
}
