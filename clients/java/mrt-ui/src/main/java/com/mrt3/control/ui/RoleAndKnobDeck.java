package com.mrt3.control.ui;

import java.awt.BorderLayout;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.GridBagConstraints;
import java.awt.GridBagLayout;
import java.awt.GridLayout;
import java.awt.Insets;
import java.util.Collections;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.BiConsumer;
import java.util.function.Consumer;

import javax.swing.BorderFactory;
import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JSlider;
import javax.swing.JToggleButton;
import javax.swing.SwingConstants;

import com.mrt3.control.api.LatestOnly;
import com.mrt3.control.api.MrtDriver;
import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtProfile;
import com.mrt3.control.model.MrtProfiles;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.model.MrtState;

/**
 * Role toggle pills (Bass / Drums / Keys / Auto), primary live-jam sliders
 * with {@link LatestOnly} coalescing, and a collapsible Advanced &amp;
 * Calibration drawer showing all secondary Hello A2A parameters + live
 * 12-token MusicCoCa readout.
 */
final class RoleAndKnobDeck extends JPanel {

    private static final long serialVersionUID = 1L;
    private static final String UNKNOWN = "--";

    private final MrtDriver driver;
    private final Consumer<String> onActionMessage;
    private final Consumer<MrtProfile> onProfileSelected;
    private final Consumer<Boolean> onGrooveLockToggled;
    private final BiConsumer<MrtKnob, Double> onManualKnobEdit;
    private final Consumer<Set<MrtRole>> onManualRoleEdit;

    private final Map<MrtProfile, JButton> profileButtons = new LinkedHashMap<>();
    private final JToggleButton grooveLockBtn = new JToggleButton("Groove Lock");
    private final EnumMap<MrtRole, JToggleButton> roleButtons = new EnumMap<>(MrtRole.class);
    private final JToggleButton autoRoleBtn = new JToggleButton("Auto");

    private final EnumMap<MrtKnob, JSlider> sliders = new EnumMap<>(MrtKnob.class);
    private final EnumMap<MrtKnob, JCheckBox> toggles = new EnumMap<>(MrtKnob.class);
    private final EnumMap<MrtKnob, JLabel> readouts = new EnumMap<>(MrtKnob.class);

    private final JToggleButton advancedToggle = new JToggleButton("▸ Advanced & Calibration");
    private final JPanel advancedPanel = new JPanel(new BorderLayout(0, 6));
    private final JLabel tokensLabel = new JLabel("MusicCoCa tokens: --");

    private final LatestOnly<Map<MrtKnob, Double>> knobSends;
    private final LatestOnly<Set<MrtRole>> roleSends;

    private final EnumMap<MrtKnob, Double> shownKnobs = new EnumMap<>(MrtKnob.class);
    private Set<MrtRole> shownRoles = Set.of();
    private boolean rolesReported;
    private MrtState lastState;
    private volatile boolean advancedExpanded;
    private boolean syncing;

    RoleAndKnobDeck(
            MrtDriver driver,
            Consumer<String> onActionMessage,
            Consumer<MrtProfile> onProfileSelected,
            Consumer<Boolean> onGrooveLockToggled,
            BiConsumer<MrtKnob, Double> onManualKnobEdit,
            Consumer<Set<MrtRole>> onManualRoleEdit,
            boolean compact) {
        super(new BorderLayout(0, 8));
        this.driver = driver;
        this.onActionMessage = onActionMessage;
        this.onProfileSelected = onProfileSelected;
        this.onGrooveLockToggled = onGrooveLockToggled;
        this.onManualKnobEdit = onManualKnobEdit;
        this.onManualRoleEdit = onManualRoleEdit;
        this.knobSends = new LatestOnly<>(this::sendKnobs, RoleAndKnobDeck::mergeKnobMaps);
        this.roleSends = new LatestOnly<>(this::sendRoles);

        setBackground(ThemeSupport.BG_CARD);
        setBorder(ThemeSupport.cardBorder());
        build(compact);
    }

    private void build(boolean compact) {
        // ---- Realtime Creativity Profiles row ----
        JPanel profilesSection = new JPanel(new BorderLayout(0, 5));
        profilesSection.setOpaque(false);
        JLabel profLbl = new JLabel("REALTIME KNOB PROFILES");
        profLbl.setFont(ThemeSupport.sectionTitleFont(this));
        profLbl.setForeground(ThemeSupport.TEXT_MUTED);

        grooveLockBtn.setFocusable(false);
        grooveLockBtn.setMargin(new Insets(2, 8, 2, 8));
        grooveLockBtn.setToolTipText(
                "Stick tightly to the current groove (Temp 0.68, Top-K 10, Coh 1.0, k=6, Role 3.6 + Hold LFOs) "
                        + "— press L; toggle off to restore");
        grooveLockBtn.addActionListener(e -> {
            if (!syncing && onGrooveLockToggled != null) {
                onGrooveLockToggled.accept(grooveLockBtn.isSelected());
            }
        });
        styleGrooveLock(false);

        JPanel profHeader = new JPanel(new BorderLayout(6, 0));
        profHeader.setOpaque(false);
        profHeader.add(profLbl, BorderLayout.WEST);
        profHeader.add(grooveLockBtn, BorderLayout.EAST);
        profilesSection.add(profHeader, BorderLayout.NORTH);

        JPanel profileGrid = new JPanel(compact
                ? new GridLayout(2, 3, 5, 5)
                : new GridLayout(1, MrtProfiles.LIVE_PROFILES.size(), 6, 0));
        profileGrid.setOpaque(false);
        for (MrtProfile profile : MrtProfiles.LIVE_PROFILES) {
            JButton btn = new JButton(profile.label());
            btn.setFocusable(false);
            btn.setMargin(new Insets(4, 6, 4, 6));
            btn.setToolTipText(profile.summary());
            btn.addActionListener(e -> {
                if (onProfileSelected != null) {
                    onProfileSelected.accept(profile);
                }
            });
            profileButtons.put(profile, btn);
            profileGrid.add(btn);
        }
        profilesSection.add(profileGrid, BorderLayout.CENTER);

        // ---- Roles row ----
        JPanel rolesBar = new JPanel(new FlowLayout(FlowLayout.LEFT, 6, 0));
        rolesBar.setOpaque(false);
        JLabel roleLbl = new JLabel("ROLES");
        roleLbl.setFont(ThemeSupport.sectionTitleFont(this));
        roleLbl.setForeground(ThemeSupport.TEXT_MUTED);
        rolesBar.add(roleLbl);

        for (MrtRole role : MrtRole.values()) {
            JToggleButton btn = new JToggleButton(role.label());
            btn.setFocusable(false);
            btn.addActionListener(e -> {
                if (!syncing) {
                    onRoleButtonsChanged(false);
                }
            });
            roleButtons.put(role, btn);
            rolesBar.add(btn);
        }
        autoRoleBtn.setFocusable(false);
        autoRoleBtn.setToolTipText("Let the model choose roles automatically");
        autoRoleBtn.addActionListener(e -> {
            if (!syncing) {
                onRoleButtonsChanged(true);
            }
        });
        rolesBar.add(autoRoleBtn);

        JPanel topSection = new JPanel(new BorderLayout(0, 8));
        topSection.setOpaque(false);
        topSection.add(profilesSection, BorderLayout.NORTH);
        topSection.add(rolesBar, BorderLayout.SOUTH);

        // ---- Primary live knobs ----
        List<MrtKnob> primary = knobsInGroup(MrtKnob.Group.PRIMARY);
        JPanel primaryGrid = buildKnobGrid(primary, compact ? 1 : 2);

        // ---- Collapsible Advanced & Calibration drawer ----
        advancedToggle.setFocusable(false);
        advancedToggle.setHorizontalAlignment(SwingConstants.LEFT);
        advancedToggle.setBorderPainted(false);
        advancedToggle.setContentAreaFilled(false);
        advancedToggle.setForeground(ThemeSupport.TEXT_MUTED);
        advancedToggle.setFont(ThemeSupport.sectionTitleFont(this));
        advancedToggle.addActionListener(e -> setAdvancedExpanded(advancedToggle.isSelected()));

        List<MrtKnob> advanced = knobsInGroup(MrtKnob.Group.ADVANCED);
        JPanel advGrid = buildKnobGrid(advanced, compact ? 1 : 2);
        tokensLabel.setFont(new Font(Font.MONOSPACED, Font.PLAIN, 11));
        tokensLabel.setForeground(ThemeSupport.TEXT_MUTED);
        tokensLabel.setBorder(BorderFactory.createEmptyBorder(4, 4, 2, 4));

        advancedPanel.setOpaque(false);
        advancedPanel.setBorder(BorderFactory.createMatteBorder(1, 0, 0, 0, ThemeSupport.BORDER_SUBTLE));
        advancedPanel.add(advGrid, BorderLayout.CENTER);
        advancedPanel.add(tokensLabel, BorderLayout.SOUTH);
        advancedPanel.setVisible(false);

        JPanel advContainer = new JPanel(new BorderLayout(0, 4));
        advContainer.setOpaque(false);
        advContainer.add(advancedToggle, BorderLayout.NORTH);
        advContainer.add(advancedPanel, BorderLayout.CENTER);

        add(topSection, BorderLayout.NORTH);
        add(primaryGrid, BorderLayout.CENTER);
        add(advContainer, BorderLayout.SOUTH);
    }

    private JPanel buildKnobGrid(List<MrtKnob> knobs, int columns) {
        JPanel grid = new JPanel(new GridBagLayout());
        grid.setOpaque(false);
        int rows = (knobs.size() + columns - 1) / columns;

        for (int i = 0; i < knobs.size(); i++) {
            MrtKnob knob = knobs.get(i);
            int col = (i / rows) * 3;
            int row = i % rows;

            GridBagConstraints c = new GridBagConstraints();
            c.gridy = row;
            c.insets = new Insets(3, col == 0 ? 4 : 16, 3, 4);
            c.anchor = GridBagConstraints.LINE_START;

            JLabel name = new JLabel(knob.label());
            name.setForeground(ThemeSupport.TEXT_PRIMARY);
            c.gridx = col;
            c.weightx = 0.0;
            c.fill = GridBagConstraints.NONE;
            grid.add(name, c);

            if (knob.isToggle()) {
                JCheckBox box = new JCheckBox();
                box.setFocusable(false);
                box.setOpaque(false);
                box.addActionListener(e -> {
                    if (!syncing) {
                        onKnobChanged(knob, box.isSelected() ? 1.0 : 0.0);
                    }
                });
                toggles.put(knob, box);
                c.gridx = col + 1;
                c.weightx = 1.0;
                c.fill = GridBagConstraints.HORIZONTAL;
                grid.add(box, c);

                JLabel ro = new JLabel(UNKNOWN, SwingConstants.RIGHT);
                ro.setForeground(ThemeSupport.TEXT_MUTED);
                ro.setPreferredSize(new Dimension(56, 20));
                readouts.put(knob, ro);
                c.gridx = col + 2;
                c.weightx = 0.0;
                c.fill = GridBagConstraints.NONE;
                grid.add(ro, c);
            } else {
                JSlider slider = new JSlider(SwingConstants.HORIZONTAL, 0, knob.steps(), 0);
                slider.setOpaque(false);
                slider.setPreferredSize(new Dimension(130, 22));
                slider.setMinimumSize(new Dimension(70, 22));
                slider.addChangeListener(e -> {
                    if (!syncing) {
                        onKnobChanged(knob, knob.atStep(slider.getValue()));
                    }
                });
                sliders.put(knob, slider);

                JLabel ro = new JLabel(UNKNOWN, SwingConstants.RIGHT);
                ro.setForeground(ThemeSupport.ACCENT_BLUE);
                ro.setFont(ro.getFont().deriveFont(Font.BOLD, 11.5f));
                ro.setPreferredSize(new Dimension(62, 20));
                readouts.put(knob, ro);

                c.gridx = col + 1;
                c.weightx = 1.0;
                c.fill = GridBagConstraints.HORIZONTAL;
                c.insets = new Insets(3, 0, 3, 4);
                grid.add(slider, c);

                c.gridx = col + 2;
                c.weightx = 0.0;
                c.fill = GridBagConstraints.NONE;
                c.anchor = GridBagConstraints.LINE_END;
                grid.add(ro, c);
            }
        }
        return grid;
    }

    private static List<MrtKnob> knobsInGroup(MrtKnob.Group group) {
        return java.util.Arrays.stream(MrtKnob.values())
                .filter(k -> k.group() == group)
                .toList();
    }

    // --------------------------------------------------- operator -> bridge

    private void onRoleButtonsChanged(boolean autoClicked) {
        EnumSet<MrtRole> chosen = EnumSet.noneOf(MrtRole.class);
        if (autoClicked && autoRoleBtn.isSelected()) {
            // Auto = empty role set
        } else {
            for (Map.Entry<MrtRole, JToggleButton> e : roleButtons.entrySet()) {
                if (e.getValue().isSelected()) {
                    chosen.add(e.getKey());
                }
            }
        }
        shownRoles = Collections.unmodifiableSet(chosen);
        rolesReported = true;
        syncRoleUi();
        if (onManualRoleEdit != null) {
            onManualRoleEdit.accept(shownRoles);
        }
        roleSends.offer(shownRoles);
    }

    private boolean sendRoles(Set<MrtRole> chosen, Runnable answered) {
        return driver.submit(api -> api.roles(chosen), reply -> {
            answered.run();
            if (!roleSends.busy()) {
                shownRoles = reply.ok() ? chosen : (lastState == null ? Set.of() : lastState.roles());
                syncRoleUi();
            }
            if (!reply.ok()) {
                onActionMessage.accept("Roles error: " + reply.describe());
            }
        });
    }

    private void onKnobChanged(MrtKnob knob, double value) {
        shownKnobs.put(knob, value);
        updateSingleKnobReadout(knob, value);
        if (onManualKnobEdit != null) {
            onManualKnobEdit.accept(knob, value);
        }
        knobSends.offer(Map.of(knob, value));
    }

    private static Map<MrtKnob, Double> mergeKnobMaps(Map<MrtKnob, Double> older, Map<MrtKnob, Double> newer) {
        EnumMap<MrtKnob, Double> merged = new EnumMap<>(older);
        merged.putAll(newer);
        return Collections.unmodifiableMap(merged);
    }

    private boolean sendKnobs(Map<MrtKnob, Double> values, Runnable answered) {
        return driver.submit(api -> api.knobs(values), reply -> {
            answered.run();
            if (!knobSends.busy()) {
                adoptReportedKnobs();
                if (reply.ok()) {
                    shownKnobs.putAll(values);
                }
                syncKnobUi();
            }
            if (!reply.ok()) {
                onActionMessage.accept("Knob error: " + reply.describe());
            }
        });
    }

    // --------------------------------------------------- bridge -> UI

    void updateState(boolean connected, MrtState state) {
        this.lastState = state;
        grooveLockBtn.setEnabled(connected);
        for (JButton btn : profileButtons.values()) {
            btn.setEnabled(connected);
        }
        for (JToggleButton btn : roleButtons.values()) {
            btn.setEnabled(connected);
        }
        autoRoleBtn.setEnabled(connected);
        for (JSlider s : sliders.values()) {
            s.setEnabled(connected);
        }
        for (JCheckBox cb : toggles.values()) {
            cb.setEnabled(connected);
        }

        if (!connected || state == null) {
            rolesReported = false;
            tokensLabel.setText("MusicCoCa tokens: --");
            for (JButton btn : profileButtons.values()) {
                btn.setForeground(ThemeSupport.TEXT_MUTED);
            }
            return;
        }
        for (Map.Entry<MrtProfile, JButton> e : profileButtons.entrySet()) {
            boolean matched = MrtProfiles.matches(state, e.getKey());
            e.getValue().setForeground(matched ? ThemeSupport.ACCENT_TEAL : ThemeSupport.TEXT_PRIMARY);
        }
        if (!roleSends.busy()) {
            shownRoles = state.roles();
            rolesReported = true;
            syncRoleUi();
        }
        if (!knobSends.busy()) {
            adoptReportedKnobs();
            syncKnobUi();
        }
        if (state.mulanTokens().isEmpty()) {
            tokensLabel.setText("MusicCoCa tokens: --");
        } else {
            int k = (int) Math.round(shownKnobs.getOrDefault(MrtKnob.STYLE_RESOLUTION, 4.0));
            StringBuilder sb = new StringBuilder("MusicCoCa (k=").append(k).append("): [");
            for (int i = 0; i < state.mulanTokens().size(); i++) {
                if (i > 0) {
                    sb.append(i == k ? " | " : ", ");
                }
                sb.append(state.mulanTokens().get(i));
            }
            tokensLabel.setText(sb.append(']').toString());
        }
    }

    /**
     * Returns the reported/selected role set, or {@code null} before Hello A2A
     * has reported its initial roles (so preset switches do not pin stale defaults).
     */
    Set<MrtRole> activeRoles() {
        return rolesReported ? shownRoles : null;
    }

    private void adoptReportedKnobs() {
        if (lastState == null) {
            return;
        }
        for (MrtKnob knob : MrtKnob.values()) {
            if (!knob.reported()) {
                continue;
            }
            JSlider slider = sliders.get(knob);
            if (slider != null && slider.getValueIsAdjusting()) {
                continue;
            }
            Double reported = lastState.knobs().get(knob);
            if (reported != null) {
                shownKnobs.put(knob, reported);
            }
        }
    }

    private void syncRoleUi() {
        syncing = true;
        try {
            boolean isAuto = shownRoles.isEmpty();
            autoRoleBtn.setSelected(isAuto);
            autoRoleBtn.setForeground(isAuto ? ThemeSupport.ACCENT_AMBER : ThemeSupport.TEXT_MUTED);
            for (Map.Entry<MrtRole, JToggleButton> e : roleButtons.entrySet()) {
                boolean on = shownRoles.contains(e.getKey());
                e.getValue().setSelected(on);
                e.getValue().setForeground(on ? ThemeSupport.ACCENT_TEAL : ThemeSupport.TEXT_MUTED);
            }
        } finally {
            syncing = false;
        }
    }

    private void syncKnobUi() {
        syncing = true;
        try {
            for (MrtKnob knob : MrtKnob.values()) {
                Double val = shownKnobs.get(knob);
                if (knob.isToggle()) {
                    JCheckBox box = toggles.get(knob);
                    if (box != null && val != null) {
                        box.setSelected(val >= 0.5);
                    }
                    updateSingleKnobReadout(knob, val);
                } else {
                    JSlider slider = sliders.get(knob);
                    if (slider != null && slider.getValueIsAdjusting()) {
                        continue;
                    }
                    if (slider != null && val != null) {
                        slider.setValue(knob.toStep(val));
                    }
                    updateSingleKnobReadout(knob, val);
                }
            }
        } finally {
            syncing = false;
        }
    }

    private void updateSingleKnobReadout(MrtKnob knob, Double val) {
        JLabel ro = readouts.get(knob);
        if (ro == null) {
            return;
        }
        if (val == null) {
            ro.setText(UNKNOWN);
        } else if (knob.isToggle()) {
            ro.setText(val >= 0.5 ? "ON" : "OFF");
        } else {
            ro.setText(knob.format(val));
        }
    }

    boolean isAdvancedExpanded() {
        return advancedExpanded;
    }

    void setAdvancedExpanded(boolean open) {
        this.advancedExpanded = open;
        syncing = true;
        try {
            advancedToggle.setSelected(open);
            advancedToggle.setText(open ? "▾ Advanced & Calibration" : "▸ Advanced & Calibration");
            advancedPanel.setVisible(open);
            revalidate();
        } finally {
            syncing = false;
        }
    }

    void setGrooveLockSelected(boolean locked) {
        syncing = true;
        try {
            grooveLockBtn.setSelected(locked);
            styleGrooveLock(locked);
        } finally {
            syncing = false;
        }
    }

    private void styleGrooveLock(boolean locked) {
        grooveLockBtn.setText(locked ? "● Groove Lock: ON" : "Groove Lock");
        grooveLockBtn.setForeground(locked ? ThemeSupport.ACCENT_AMBER : ThemeSupport.TEXT_PRIMARY);
    }

    // ---- Test accessors ----
    JSlider sliderFor(MrtKnob knob) { return sliders.get(knob); }
    JToggleButton roleButton(MrtRole role) { return roleButtons.get(role); }
    JButton profileButton(MrtProfile profile) { return profileButtons.get(profile); }
    JToggleButton grooveLockButton() { return grooveLockBtn; }
    JToggleButton advancedToggleButton() { return advancedToggle; }
}
