package com.mrt3.control.ui;

import java.awt.BorderLayout;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.GridBagConstraints;
import java.awt.GridBagLayout;
import java.awt.Insets;
import java.util.List;
import java.util.Locale;

import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JComboBox;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JSpinner;
import javax.swing.JToggleButton;
import javax.swing.SpinnerNumberModel;
import javax.swing.SwingConstants;

import com.mrt3.control.glide.KnobGlideConfig;
import com.mrt3.control.glide.KnobGlideEngine;
import com.mrt3.control.glide.KnobGlideSnapshot;
import com.mrt3.control.glide.LfoShape;
import com.mrt3.control.model.MrtProfile;
import com.mrt3.control.model.MrtProfiles;

/**
 * Collapsible LFO &amp; Expression-Pedal continuous Creativity / Knob Glide
 * widget interpolating Hello A2A's lock-free atomic knobs between any two
 * {@link MrtProfile} endpoints (e.g. {@code Tight Pocket -> Type-II Space}).
 */
final class KnobGlidePanel extends JPanel {

    private static final long serialVersionUID = 1L;

    private final KnobGlideEngine engine;
    private final JToggleButton collapseToggle = new JToggleButton("▾ CREATIVITY / KNOB GLIDE", true);
    private final JCheckBox switchRolesCheck = new JCheckBox("Switch Roles", true);
    private final JPanel bodyPanel = new JPanel(new BorderLayout(0, 7));

    private final JComboBox<MrtProfile> fromCombo = new JComboBox<>(
            MrtProfiles.LIVE_PROFILES.toArray(MrtProfile[]::new));
    private final JComboBox<MrtProfile> toCombo = new JComboBox<>(
            MrtProfiles.LIVE_PROFILES.toArray(MrtProfile[]::new));
    private final JButton swapBtn = new JButton("⇄");

    private final KnobGlideArcCanvas canvas = new KnobGlideArcCanvas();
    private final JComboBox<LfoShape> shapeCombo = new JComboBox<>(LfoShape.values());
    private final JSpinner periodSpinner = new JSpinner(new SpinnerNumberModel(75, 5, 600, 5));
    private final JSpinner rateSpinner = new JSpinner(new SpinnerNumberModel(0.35, 0.10, 5.0, 0.05));
    private final JSpinner minPctSpinner = new JSpinner(new SpinnerNumberModel(0, 0, 90, 10));
    private final JSpinner maxPctSpinner = new JSpinner(new SpinnerNumberModel(100, 10, 100, 10));
    private final JCheckBox smoothSwitchCheck = new JCheckBox("Smooth switch", true);
    private final JSpinner transitionSecSpinner = new JSpinner(new SpinnerNumberModel(6.0, 1.0, 30.0, 1.0));

    private final JButton startStopBtn = new JButton("▶ Start Glide");
    private final JButton holdBtn = new JButton("⏸ Hold");
    private final JButton prevBtn = new JButton("◀");
    private final JButton nextBtn = new JButton("▶");
    private final JButton homeBtn = new JButton("↺ Home");
    private final JLabel detailLabel = new JLabel("Ready");

    private volatile boolean expanded = true;
    private Runnable onLayoutChanged;
    private boolean syncing;

    KnobGlidePanel(KnobGlideEngine engine) {
        this(engine, null);
    }

    KnobGlidePanel(KnobGlideEngine engine, Runnable onLayoutChanged) {
        super(new BorderLayout(0, 6));
        this.engine = engine;
        this.onLayoutChanged = onLayoutChanged;

        setBackground(ThemeSupport.BG_CARD);
        setBorder(ThemeSupport.cardBorder());
        build();
        syncControlsFromEngine();
    }

    private void build() {
        collapseToggle.setFocusable(false);
        collapseToggle.setHorizontalAlignment(SwingConstants.LEFT);
        collapseToggle.setBorderPainted(false);
        collapseToggle.setContentAreaFilled(false);
        collapseToggle.setMargin(new Insets(0, 0, 0, 0));
        collapseToggle.setForeground(ThemeSupport.TEXT_MUTED);
        collapseToggle.setFont(ThemeSupport.sectionTitleFont(this));
        collapseToggle.addActionListener(e -> {
            setExpanded(collapseToggle.isSelected());
            if (!syncing && onLayoutChanged != null) {
                onLayoutChanged.run();
            }
        });

        switchRolesCheck.setFocusable(false);
        switchRolesCheck.setOpaque(false);
        switchRolesCheck.setForeground(ThemeSupport.TEXT_MUTED);
        switchRolesCheck.setToolTipText(
                "Switch between pinned roles and Auto with hysteresis across [35%, 65%] when endpoints differ");
        switchRolesCheck.addActionListener(e -> pushConfig());

        JPanel header = new JPanel(new BorderLayout());
        header.setOpaque(false);
        header.add(collapseToggle, BorderLayout.WEST);
        header.add(switchRolesCheck, BorderLayout.EAST);

        // ---- Endpoints (From -> To) ----
        fromCombo.setFocusable(false);
        toCombo.setFocusable(false);
        fromCombo.setPreferredSize(new Dimension(118, 26));
        toCombo.setPreferredSize(new Dimension(118, 26));
        fromCombo.setToolTipText("0% endpoint profile (bottom of LFO arc)");
        toCombo.setToolTipText("100% endpoint profile (top of LFO arc)");
        fromCombo.addActionListener(e -> pushEndpoints());
        toCombo.addActionListener(e -> pushEndpoints());

        swapBtn.setFocusable(false);
        swapBtn.setMargin(new Insets(2, 6, 2, 6));
        swapBtn.setToolTipText("Swap From and To endpoints");
        swapBtn.addActionListener(e -> {
            engine.swapEndpoints();
            syncEndpointsFromEngine();
        });

        JPanel endpoints = new JPanel(new GridBagLayout());
        endpoints.setOpaque(false);
        GridBagConstraints ec = new GridBagConstraints();
        ec.gridy = 0;
        ec.insets = new Insets(0, 2, 0, 4);
        ec.anchor = GridBagConstraints.LINE_START;

        ec.gridx = 0; ec.weightx = 0.0; ec.fill = GridBagConstraints.NONE;
        endpoints.add(mutedLabel("From"), ec);
        ec.gridx = 1; ec.weightx = 1.0; ec.fill = GridBagConstraints.HORIZONTAL;
        endpoints.add(fromCombo, ec);
        ec.gridx = 2; ec.weightx = 0.0; ec.fill = GridBagConstraints.NONE;
        endpoints.add(swapBtn, ec);
        ec.gridx = 3;
        endpoints.add(mutedLabel("To"), ec);
        ec.gridx = 4; ec.weightx = 1.0; ec.fill = GridBagConstraints.HORIZONTAL;
        ec.insets = new Insets(0, 2, 0, 0);
        endpoints.add(toCombo, ec);

        // ---- LFO shape, period, rate, bounds ----
        shapeCombo.setFocusable(false);
        shapeCombo.addActionListener(e -> pushConfig());
        periodSpinner.addChangeListener(e -> pushConfig());
        rateSpinner.addChangeListener(e -> pushConfig());
        minPctSpinner.addChangeListener(e -> pushConfig());
        maxPctSpinner.addChangeListener(e -> pushConfig());
        smoothSwitchCheck.setFocusable(false);
        smoothSwitchCheck.setOpaque(false);
        smoothSwitchCheck.setForeground(ThemeSupport.TEXT_MUTED);
        smoothSwitchCheck.setToolTipText(
                "Smoothly glide knobs on a timer when switching LFO shapes, endpoints, profiles, or Groove Lock "
                        + "(e.g. Temp 1.10 -> 1.00) instead of jumping");
        smoothSwitchCheck.addActionListener(e -> {
            transitionSecSpinner.setEnabled(smoothSwitchCheck.isSelected());
            pushConfig();
        });
        transitionSecSpinner.setToolTipText("Seconds to glide smoothly to each new knob target");
        transitionSecSpinner.addChangeListener(e -> pushConfig());

        JPanel params = new JPanel(new GridBagLayout());
        params.setOpaque(false);
        GridBagConstraints c = new GridBagConstraints();
        c.insets = new Insets(2, 3, 2, 3);
        c.anchor = GridBagConstraints.LINE_START;

        c.gridx = 0; c.gridy = 0;
        params.add(mutedLabel("Shape"), c);
        c.gridx = 1; c.weightx = 1.0; c.fill = GridBagConstraints.HORIZONTAL;
        params.add(shapeCombo, c);
        c.gridx = 2; c.weightx = 0.0; c.fill = GridBagConstraints.NONE;
        params.add(mutedLabel("Period (s)"), c);
        c.gridx = 3;
        params.add(periodSpinner, c);

        c.gridx = 0; c.gridy = 1;
        params.add(mutedLabel("Rate (s)"), c);
        c.gridx = 1; c.gridwidth = 3; c.fill = GridBagConstraints.HORIZONTAL;
        JPanel boundsRow = new JPanel(new FlowLayout(FlowLayout.LEFT, 4, 0));
        boundsRow.setOpaque(false);
        rateSpinner.setToolTipText("Minimum seconds between quantized knob updates (~0.35s = 3 Hz)");
        boundsRow.add(rateSpinner);
        boundsRow.add(mutedLabel("Min%"));
        boundsRow.add(minPctSpinner);
        boundsRow.add(mutedLabel("Max%"));
        boundsRow.add(maxPctSpinner);
        params.add(boundsRow, c);

        c.gridx = 0; c.gridy = 2; c.gridwidth = 4; c.fill = GridBagConstraints.HORIZONTAL;
        JPanel transitionRow = new JPanel(new FlowLayout(FlowLayout.LEFT, 4, 0));
        transitionRow.setOpaque(false);
        transitionRow.add(smoothSwitchCheck);
        transitionRow.add(mutedLabel("Glide (s)"));
        transitionRow.add(transitionSecSpinner);
        params.add(transitionRow, c);

        // ---- Transport actions ----
        for (JButton b : List.of(startStopBtn, holdBtn, prevBtn, nextBtn, homeBtn)) {
            b.setFocusable(false);
            b.setMargin(new Insets(3, 7, 3, 7));
        }
        startStopBtn.addActionListener(e -> {
            if (engine.snapshot().running()) {
                engine.stop();
            } else {
                engine.start();
            }
        });
        holdBtn.addActionListener(e -> engine.toggleHold());
        prevBtn.setToolTipText("Nudge morph -10% toward From profile");
        prevBtn.addActionListener(e -> engine.nudge(-0.10));
        nextBtn.setToolTipText("Nudge morph +10% toward To profile");
        nextBtn.addActionListener(e -> engine.nudge(0.10));
        homeBtn.setToolTipText("Reset knob glide arc back to t = 0");
        homeBtn.addActionListener(e -> engine.resetHome());

        JPanel actions = new JPanel(new FlowLayout(FlowLayout.LEFT, 3, 0));
        actions.setOpaque(false);
        actions.add(startStopBtn);
        actions.add(holdBtn);
        actions.add(prevBtn);
        actions.add(nextBtn);
        actions.add(homeBtn);

        detailLabel.setForeground(ThemeSupport.TEXT_MUTED);
        JPanel actionRow = new JPanel(new BorderLayout(6, 0));
        actionRow.setOpaque(false);
        actionRow.add(actions, BorderLayout.WEST);
        actionRow.add(detailLabel, BorderLayout.EAST);

        JPanel controls = new JPanel(new BorderLayout(0, 6));
        controls.setOpaque(false);
        controls.add(params, BorderLayout.NORTH);
        controls.add(actionRow, BorderLayout.SOUTH);

        bodyPanel.setOpaque(false);
        bodyPanel.add(endpoints, BorderLayout.NORTH);
        bodyPanel.add(canvas, BorderLayout.CENTER);
        bodyPanel.add(controls, BorderLayout.SOUTH);

        add(header, BorderLayout.NORTH);
        add(bodyPanel, BorderLayout.CENTER);
    }

    private void pushEndpoints() {
        if (syncing) {
            return;
        }
        MrtProfile from = (MrtProfile) fromCombo.getSelectedItem();
        MrtProfile to = (MrtProfile) toCombo.getSelectedItem();
        if (from != null && to != null) {
            engine.setEndpoints(from, to);
        }
    }

    private void pushConfig() {
        if (syncing) {
            return;
        }
        LfoShape shape = (LfoShape) shapeCombo.getSelectedItem();
        double period = ((Number) periodSpinner.getValue()).doubleValue();
        double rate = ((Number) rateSpinner.getValue()).doubleValue();
        double minP = ((Number) minPctSpinner.getValue()).doubleValue() / 100.0;
        double maxP = ((Number) maxPctSpinner.getValue()).doubleValue() / 100.0;
        if (maxP <= minP) {
            maxP = Math.min(1.0, minP + 0.1);
        }
        KnobGlideConfig next = engine.config()
                .withShape(shape)
                .withPeriodSec(period)
                .withMinUpdateSec(rate)
                .withBounds(minP, maxP)
                .withSwitchRoles(switchRolesCheck.isSelected())
                .withSmoothTransitions(smoothSwitchCheck.isSelected())
                .withTransitionSec(((Number) transitionSecSpinner.getValue()).doubleValue());
        engine.setConfig(next);
    }

    boolean isExpanded() {
        return expanded;
    }

    void setExpanded(boolean open) {
        this.expanded = open;
        syncing = true;
        try {
            collapseToggle.setSelected(open);
            collapseToggle.setText(open ? "▾ CREATIVITY / KNOB GLIDE" : "▸ CREATIVITY / KNOB GLIDE");
            bodyPanel.setVisible(open);
            revalidate();
        } finally {
            syncing = false;
        }
    }

    void syncFromEngine() {
        syncControlsFromEngine();
    }

    private void syncControlsFromEngine() {
        syncing = true;
        try {
            KnobGlideConfig cfg = engine.config();
            fromCombo.setSelectedItem(engine.fromProfile());
            toCombo.setSelectedItem(engine.toProfile());
            shapeCombo.setSelectedItem(cfg.shape());
            periodSpinner.setValue((int) Math.round(cfg.periodSec()));
            rateSpinner.setValue(cfg.minUpdateSec());
            minPctSpinner.setValue((int) Math.round(cfg.minPos() * 100.0));
            maxPctSpinner.setValue((int) Math.round(cfg.maxPos() * 100.0));
            switchRolesCheck.setSelected(cfg.switchRoles());
            smoothSwitchCheck.setSelected(cfg.smoothTransitions());
            transitionSecSpinner.setValue(cfg.transitionSec());
            transitionSecSpinner.setEnabled(cfg.smoothTransitions());
        } finally {
            syncing = false;
        }
    }

    private void syncEndpointsFromEngine() {
        syncing = true;
        try {
            fromCombo.setSelectedItem(engine.fromProfile());
            toCombo.setSelectedItem(engine.toProfile());
        } finally {
            syncing = false;
        }
    }

    void update(KnobGlideSnapshot snap, boolean connected) {
        canvas.update(snap);
        startStopBtn.setEnabled(connected);
        prevBtn.setEnabled(connected);
        nextBtn.setEnabled(connected);
        homeBtn.setEnabled(connected);
        fromCombo.setEnabled(connected);
        toCombo.setEnabled(connected);
        swapBtn.setEnabled(connected);

        boolean running = snap != null && snap.running();
        boolean holding = snap != null && snap.holding();
        startStopBtn.setText(running ? "■ Stop Glide" : "▶ Start Glide");
        startStopBtn.setForeground(running ? ThemeSupport.ACCENT_CORAL : ThemeSupport.TEXT_PRIMARY);
        holdBtn.setEnabled(running);
        holdBtn.setText(holding ? "▶ Resume" : "⏸ Hold");
        holdBtn.setForeground(holding ? ThemeSupport.ACCENT_AMBER : ThemeSupport.TEXT_PRIMARY);

        if (snap == null) {
            detailLabel.setText("Ready");
        } else if (running && snap.transitioning()) {
            detailLabel.setText(String.format(Locale.ROOT, "t=%.0fs • morphing", snap.elapsedSec()));
        } else if (snap.transitioning()) {
            detailLabel.setText("Morphing...");
        } else if (running) {
            detailLabel.setText(String.format(Locale.ROOT, "t=%.0fs • %.0f%%",
                    snap.elapsedSec(), snap.normalizedPos() * 100.0));
        } else {
            detailLabel.setText(String.format(Locale.ROOT, "%.0f%% ready", snap.normalizedPos() * 100.0));
        }
    }

    private static JLabel mutedLabel(String text) {
        JLabel lbl = new JLabel(text);
        lbl.setForeground(ThemeSupport.TEXT_MUTED);
        return lbl;
    }

    // ---- Test accessors ----
    JButton startStopButton() { return startStopBtn; }
    JButton holdButton() { return holdBtn; }
    JComboBox<MrtProfile> fromCombo() { return fromCombo; }
    JComboBox<MrtProfile> toCombo() { return toCombo; }
    JCheckBox smoothSwitchCheck() { return smoothSwitchCheck; }
    JSpinner transitionSecSpinner() { return transitionSecSpinner; }
    JButton swapButton() { return swapBtn; }
    JToggleButton collapseToggleButton() { return collapseToggle; }
}
