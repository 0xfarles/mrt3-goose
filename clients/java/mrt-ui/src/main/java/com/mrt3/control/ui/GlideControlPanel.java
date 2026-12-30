package com.mrt3.control.ui;

import java.awt.BorderLayout;
import java.awt.FlowLayout;
import java.awt.GridBagConstraints;
import java.awt.GridBagLayout;
import java.awt.Insets;
import java.util.Locale;

import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JComboBox;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JSpinner;
import javax.swing.SpinnerNumberModel;

import com.mrt3.control.glide.GlideConfig;
import com.mrt3.control.glide.GlideEngine;
import com.mrt3.control.glide.GlideSnapshot;
import com.mrt3.control.glide.LfoShape;
import com.mrt3.control.preset.PresetLadder;

/**
 * LFO &amp; Type-II Glide Scheduler panel combining {@link GlideArcCanvas} with
 * live shape, period, minimum dwell, range bounds, and Play/Hold/Nudge controls.
 */
final class GlideControlPanel extends JPanel {

    private static final long serialVersionUID = 1L;

    private final GlideEngine engine;
    private final GlideArcCanvas canvas = new GlideArcCanvas();
    private final JCheckBox useStonesCheck = new JCheckBox("Smooth stones", true);
    private final JComboBox<LfoShape> shapeCombo = new JComboBox<>(LfoShape.values());
    private final JSpinner periodSpinner = new JSpinner(new SpinnerNumberModel(120, 5, 600, 5));
    private final JSpinner dwellSpinner = new JSpinner(new SpinnerNumberModel(5.0, 0.5, 60.0, 0.5));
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

    private boolean syncing;

    GlideControlPanel(GlideEngine engine) {
        super(new BorderLayout(0, 8));
        this.engine = engine;

        setBackground(ThemeSupport.BG_CARD);
        setBorder(ThemeSupport.cardBorder());
        build();
        syncControlsFromConfig(engine.config());
    }

    private void build() {
        JLabel title = new JLabel("LFO / TYPE-II GLIDE");
        title.setFont(ThemeSupport.sectionTitleFont(this));
        title.setForeground(ThemeSupport.TEXT_MUTED);

        useStonesCheck.setFocusable(false);
        useStonesCheck.setOpaque(false);
        useStonesCheck.setForeground(ThemeSupport.TEXT_MUTED);
        useStonesCheck.setToolTipText("Traverse 12–15 interpolated MusicCoCa stepping stones when available instead of discrete rungs");
        useStonesCheck.addActionListener(e -> pushConfig());
        shapeCombo.setFocusable(false);

        JPanel header = new JPanel(new BorderLayout());
        header.setOpaque(false);
        header.add(title, BorderLayout.WEST);
        header.add(useStonesCheck, BorderLayout.EAST);

        shapeCombo.addActionListener(e -> pushConfig());
        periodSpinner.addChangeListener(e -> pushConfig());
        dwellSpinner.addChangeListener(e -> pushConfig());
        minPctSpinner.addChangeListener(e -> pushConfig());
        maxPctSpinner.addChangeListener(e -> pushConfig());
        smoothSwitchCheck.setFocusable(false);
        smoothSwitchCheck.setOpaque(false);
        smoothSwitchCheck.setForeground(ThemeSupport.TEXT_MUTED);
        smoothSwitchCheck.setToolTipText(
                "Glide smoothly across intermediate stepping stones on a timer when switching LFO shapes or bounds instead of jumping");
        smoothSwitchCheck.addActionListener(e -> {
            transitionSecSpinner.setEnabled(smoothSwitchCheck.isSelected());
            pushConfig();
        });
        transitionSecSpinner.setToolTipText("Seconds to glide smoothly to the new LFO target");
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
        params.add(mutedLabel("Dwell (s)"), c);
        c.gridx = 1; c.fill = GridBagConstraints.HORIZONTAL;
        JPanel dwellBounds = new JPanel(new FlowLayout(FlowLayout.LEFT, 4, 0));
        dwellBounds.setOpaque(false);
        dwellBounds.add(dwellSpinner);
        dwellBounds.add(mutedLabel("Min%"));
        dwellBounds.add(minPctSpinner);
        dwellBounds.add(mutedLabel("Max%"));
        dwellBounds.add(maxPctSpinner);
        c.gridwidth = 3;
        params.add(dwellBounds, c);

        c.gridx = 0; c.gridy = 2; c.gridwidth = 4; c.fill = GridBagConstraints.HORIZONTAL;
        JPanel transitionRow = new JPanel(new FlowLayout(FlowLayout.LEFT, 4, 0));
        transitionRow.setOpaque(false);
        transitionRow.add(smoothSwitchCheck);
        transitionRow.add(mutedLabel("Glide (s)"));
        transitionRow.add(transitionSecSpinner);
        params.add(transitionRow, c);

        for (JButton b : java.util.List.of(startStopBtn, holdBtn, prevBtn, nextBtn, homeBtn)) {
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
        prevBtn.setToolTipText("Step down one rung / glide stone ([)");
        prevBtn.addActionListener(e -> engine.nudge(-1));
        nextBtn.setToolTipText("Step up one rung / glide stone (])");
        nextBtn.addActionListener(e -> engine.nudge(1));
        homeBtn.setToolTipText("Reset glide arc back to t = 0");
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

        add(header, BorderLayout.NORTH);
        add(canvas, BorderLayout.CENTER);
        add(controls, BorderLayout.SOUTH);
    }

    private void pushConfig() {
        if (syncing) {
            return;
        }
        LfoShape shape = (LfoShape) shapeCombo.getSelectedItem();
        double period = ((Number) periodSpinner.getValue()).doubleValue();
        double dwell = ((Number) dwellSpinner.getValue()).doubleValue();
        double minP = ((Number) minPctSpinner.getValue()).doubleValue() / 100.0;
        double maxP = ((Number) maxPctSpinner.getValue()).doubleValue() / 100.0;
        if (maxP <= minP) {
            maxP = Math.min(1.0, minP + 0.1);
        }
        GlideConfig next = engine.config()
                .withShape(shape)
                .withPeriodSec(period)
                .withMinDwellSec(dwell)
                .withBounds(minP, maxP)
                .withUseGlideStones(useStonesCheck.isSelected())
                .withSmoothTransitions(smoothSwitchCheck.isSelected())
                .withTransitionSec(((Number) transitionSecSpinner.getValue()).doubleValue());
        engine.setConfig(next);
    }

    void syncFromEngine() {
        syncControlsFromConfig(engine.config());
    }

    private void syncControlsFromConfig(GlideConfig cfg) {
        syncing = true;
        try {
            shapeCombo.setSelectedItem(cfg.shape());
            periodSpinner.setValue((int) Math.round(cfg.periodSec()));
            dwellSpinner.setValue(cfg.minDwellSec());
            minPctSpinner.setValue((int) Math.round(cfg.minPos() * 100.0));
            maxPctSpinner.setValue((int) Math.round(cfg.maxPos() * 100.0));
            useStonesCheck.setSelected(cfg.useGlideStones());
            smoothSwitchCheck.setSelected(cfg.smoothTransitions());
            transitionSecSpinner.setValue(cfg.transitionSec());
            transitionSecSpinner.setEnabled(cfg.smoothTransitions());
        } finally {
            syncing = false;
        }
    }

    void update(GlideSnapshot snap, PresetLadder ladder, boolean connected) {
        canvas.update(snap, ladder);
        boolean hasSteps = snap != null && snap.totalSteps() > 0;
        startStopBtn.setEnabled(connected && hasSteps);
        prevBtn.setEnabled(connected && hasSteps);
        nextBtn.setEnabled(connected && hasSteps);
        homeBtn.setEnabled(connected && hasSteps);

        boolean running = snap != null && snap.running();
        boolean holding = snap != null && snap.holding();
        startStopBtn.setText(running ? "■ Stop Glide" : "▶ Start Glide");
        startStopBtn.setForeground(running ? ThemeSupport.ACCENT_CORAL : ThemeSupport.TEXT_PRIMARY);
        holdBtn.setEnabled(running);
        holdBtn.setText(holding ? "▶ Resume" : "⏸ Hold");
        holdBtn.setForeground(holding ? ThemeSupport.ACCENT_AMBER : ThemeSupport.TEXT_PRIMARY);

        if (snap == null || !hasSteps) {
            detailLabel.setText("No steps");
        } else if (holding && !snap.supersededByOwner().isBlank()) {
            detailLabel.setText("Paused — taken over by " + snap.supersededByOwner());
        } else if (running && snap.transitioning()) {
            detailLabel.setText(String.format(Locale.ROOT, "t=%.0fs • morphing", snap.elapsedSec()));
        } else if (running) {
            detailLabel.setText(String.format(Locale.ROOT, "t=%.0fs • dwell %.1fs",
                    snap.elapsedSec(), snap.secondsSinceLastSwitch()));
        } else {
            detailLabel.setText(String.format(Locale.ROOT, "%d steps ready", snap.totalSteps()));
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
    JComboBox<LfoShape> shapeCombo() { return shapeCombo; }
    JCheckBox smoothSwitchCheck() { return smoothSwitchCheck; }
    JSpinner transitionSecSpinner() { return transitionSecSpinner; }
}
