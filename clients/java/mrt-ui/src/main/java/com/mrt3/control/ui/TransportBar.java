package com.mrt3.control.ui;

import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.util.ArrayList;
import java.util.Collections;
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
 * Live Defaults button, stereo I/O peak meters, and GPU frame-latency pill.
 */
final class TransportBar extends JPanel {

    private static final long serialVersionUID = 1L;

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

    private boolean syncing;
    private List<String> knownModels = List.of();
    private String actualModel = "";
    private boolean blindActive;
    private boolean blindRevealed;
    private String blindSlotA = "";
    private String blindSlotB = "";
    private final Random rng = new Random();

    TransportBar(
            Runnable onPlay,
            Runnable onStop,
            Runnable onReset,
            Consumer<String> onSelectModel,
            Runnable onApplyLiveDefaults) {
        super(new BorderLayout(0, 6));
        this.onPlay = onPlay;
        this.onStop = onStop;
        this.onReset = onReset;
        this.onSelectModel = onSelectModel;
        this.onApplyLiveDefaults = onApplyLiveDefaults;

        setBackground(ThemeSupport.BG_CARD);
        setBorder(ThemeSupport.cardBorder());
        build();
    }

    private void build() {
        statusLabel.setForeground(ThemeSupport.TEXT_PRIMARY);
        statusLabel.setFont(statusLabel.getFont().deriveFont(Font.BOLD, 12f));

        playBtn.addActionListener(e -> onPlay.run());
        stopBtn.addActionListener(e -> onStop.run());
        resetBtn.addActionListener(e -> onReset.run());
        resetBtn.setToolTipText("Reset MRT3 audio ring buffers & streaming history");

        modelCombo.setPreferredSize(new Dimension(235, 28));
        modelCombo.addActionListener(e -> {
            if (!syncing && !blindActive) {
                String sel = (String) modelCombo.getSelectedItem();
                if (sel != null && !sel.isBlank() && !sel.equals(actualModel)) {
                    onSelectModel.accept(sel);
                }
            }
        });

        blindToggle.setToolTipText("Hide model names behind randomized Model A / Model B buttons for honest ear tests");
        blindToggle.addActionListener(e -> toggleBlindMode());
        blindABtn.addActionListener(e -> {
            if (blindActive && !blindSlotA.isBlank()) {
                onSelectModel.accept(blindSlotA);
            }
        });
        blindBBtn.addActionListener(e -> {
            if (blindActive && !blindSlotB.isBlank()) {
                onSelectModel.accept(blindSlotB);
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
        left.add(Box.createHorizontalStrut(8));
        left.add(playBtn);
        left.add(stopBtn);
        left.add(resetBtn);

        JPanel right = new JPanel(new FlowLayout(FlowLayout.RIGHT, 6, 0));
        right.setOpaque(false);
        right.add(modelCombo);
        right.add(blindABtn);
        right.add(blindBBtn);
        right.add(revealBtn);
        right.add(blindToggle);
        right.add(defaultsBtn);

        JPanel topRow = new JPanel(new BorderLayout(8, 0));
        topRow.setOpaque(false);
        topRow.add(left, BorderLayout.WEST);
        topRow.add(right, BorderLayout.EAST);

        healthLabel.setFont(healthLabel.getFont().deriveFont(Font.BOLD, 11.5f));
        healthLabel.setForeground(ThemeSupport.TEXT_MUTED);
        healthLabel.setBorder(BorderFactory.createEmptyBorder(0, 8, 0, 2));

        JPanel bottomRow = new JPanel(new BorderLayout(10, 0));
        bottomRow.setOpaque(false);
        bottomRow.add(meters, BorderLayout.CENTER);
        bottomRow.add(healthLabel, BorderLayout.EAST);

        add(topRow, BorderLayout.NORTH);
        add(bottomRow, BorderLayout.SOUTH);
    }

    void update(MrtReply reply, String bridgeNote, String actionMessage) {
        syncing = true;
        try {
            boolean connected = reply != null && reply.reachable() && reply.connected();
            MrtState state = connected ? reply.state() : null;

            if (reply == null || !reply.reachable()) {
                light.setState(StatusLight.State.DOWN);
                statusLabel.setText(bridgeNote != null && !bridgeNote.isBlank()
                        ? bridgeNote
                        : "Bridge offline (127.0.0.1:62422)");
            } else if (!connected) {
                light.setState(StatusLight.State.WAITING);
                statusLabel.setText("Bridge ready — open Hello A2A");
            } else if (state != null && state.loading()) {
                light.setState(StatusLight.State.LOADING);
                statusLabel.setText("Loading model…");
            } else {
                light.setState(StatusLight.State.READY);
                String playWord = (state != null && state.playing()) ? "Playing" : "Connected";
                String note = (actionMessage != null && !actionMessage.isBlank())
                        ? " • " + actionMessage
                        : (state != null && !state.error().isBlank() ? " • " + state.error() : "");
                statusLabel.setText(playWord + note);
            }

            playBtn.setEnabled(connected && (state == null || !state.loading()));
            stopBtn.setEnabled(connected);
            resetBtn.setEnabled(connected && (state == null || !state.loading()));
            defaultsBtn.setEnabled(connected);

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

            boolean canBlind = connected && knownModels.size() >= 2;
            blindToggle.setEnabled(canBlind || blindActive);
            modelCombo.setEnabled(connected && !blindActive);
            refreshBlindUi(connected);
        } finally {
            syncing = false;
        }
    }

    private void updateTelemetry(MrtTelemetry tel, boolean playing) {
        meters.setTelemetry(tel);
        if (tel == null || (!playing && tel.frameMs() <= 0.01)) {
            healthLabel.setText("GPU: idle  •  0 resyncs");
            healthLabel.setForeground(ThemeSupport.TEXT_MUTED);
            return;
        }
        String text = String.format(Locale.ROOT, "GPU: %.1f ms / 40 ms  •  %d resyncs",
                tel.frameMs(), tel.resyncEvents());
        healthLabel.setText(text);
        if (tel.resyncEvents() > 0 || tel.frameMs() >= 38.0) {
            healthLabel.setForeground(ThemeSupport.STATUS_RED);
        } else if (tel.frameMs() >= 32.0) {
            healthLabel.setForeground(ThemeSupport.ACCENT_AMBER);
        } else {
            healthLabel.setForeground(ThemeSupport.STATUS_GREEN);
        }
    }

    void toggleBlindMode() {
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
            onSelectModel.accept(blindSlotA);
        } else {
            blindActive = false;
            blindRevealed = false;
            blindToggle.setSelected(false);
        }
        refreshBlindUi(true);
    }

    void toggleBlindReveal() {
        if (!blindActive) {
            return;
        }
        blindRevealed = !blindRevealed;
        refreshBlindUi(true);
    }

    private void refreshBlindUi(boolean connected) {
        modelCombo.setVisible(!blindActive);
        blindABtn.setVisible(blindActive);
        blindBBtn.setVisible(blindActive);
        revealBtn.setVisible(blindActive);
        if (!blindActive) {
            return;
        }
        blindABtn.setEnabled(connected);
        blindBBtn.setEnabled(connected);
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
    JToggleButton blindToggleButton() { return blindToggle; }
    JButton blindAButton() { return blindABtn; }
    JButton blindBButton() { return blindBBtn; }
    JButton revealButton() { return revealBtn; }
    boolean isBlindActive() { return blindActive; }
    boolean isBlindRevealed() { return blindRevealed; }
    StatusLight statusLight() { return light; }
}
