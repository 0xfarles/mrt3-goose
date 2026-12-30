package com.mrt3.control.ui;

import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Cursor;
import java.awt.Dimension;
import java.awt.FlowLayout;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.GridLayout;
import java.awt.Insets;
import java.awt.RenderingHints;
import java.util.ArrayList;
import java.util.List;
import java.util.Random;
import java.util.function.Consumer;
import java.util.function.IntConsumer;

import javax.swing.BorderFactory;
import javax.swing.DefaultComboBoxModel;
import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JComboBox;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JTextField;

import com.mrt3.control.model.MrtPreset;
import com.mrt3.control.model.MrtPresetGroup;
import com.mrt3.control.model.MrtState;
import com.mrt3.control.preset.LadderRung;
import com.mrt3.control.preset.PresetLadder;
import com.mrt3.control.preset.PresetStore;

/**
 * Dynamic Prompt Ladder panel: selectable dynamic ladders, large color-coded
 * clickable rung pads (Quiet / Groove / Build / Peak), role-pinning toggle,
 * user/factory preset browser (hiding {@code glide_*} stepping stones), and
 * freeform text prompt bar.
 */
final class LadderPanel extends JPanel {

    private static final long serialVersionUID = 1L;

    private final JComboBox<LadderItem> ladderCombo = new JComboBox<>();
    private final JButton reloadBtn = new JButton("↻");
    private final JPanel rungGrid = new JPanel(new GridLayout(1, 3, 8, 8));
    private final JCheckBox pinRolesCheck = new JCheckBox("Pin active roles on switch", true);
    private final JLabel activePromptLabel = new JLabel("Active: --");
    private final JComboBox<PresetItem> presetCombo = new JComboBox<>();
    private final JButton randomPresetBtn = new JButton("✦ Random");
    private final JTextField textPromptField = new JTextField();
    private final JButton sendPromptBtn = new JButton("Set");
    private final JButton clearPromptBtn = new JButton("Clear");

    private final List<RungPad> rungPads = new ArrayList<>();
    private final List<MrtPreset> randomPool = new ArrayList<>();
    private final Random rng = new Random();
    private Runnable customRandomAction;
    private String customRandomTooltip;
    private final Consumer<PresetLadder> onLadderChanged;
    private final IntConsumer onRungClicked;
    private final Consumer<Boolean> onPinRolesChanged;
    private final Consumer<String> onSelectPreset;
    private final Consumer<String> onSendTextPrompt;
    private final Runnable onReloadLadders;

    private boolean syncing;
    private boolean connected;
    private PresetLadder activeLadder;
    private String activePresetId = "";
    private String activeGlideRungLabel = "";
    private String activeGlideStepBadge = "";

    LadderPanel(
            Consumer<PresetLadder> onLadderChanged,
            IntConsumer onRungClicked,
            Consumer<Boolean> onPinRolesChanged,
            Consumer<String> onSelectPreset,
            Consumer<String> onSendTextPrompt,
            Runnable onReloadLadders) {
        super(new BorderLayout(0, 8));
        this.onLadderChanged = onLadderChanged;
        this.onRungClicked = onRungClicked;
        this.onPinRolesChanged = onPinRolesChanged;
        this.onSelectPreset = onSelectPreset;
        this.onSendTextPrompt = onSendTextPrompt;
        this.onReloadLadders = onReloadLadders;

        setBackground(ThemeSupport.BG_CARD);
        setBorder(ThemeSupport.cardBorder());
        build();
    }

    private void build() {
        JLabel title = new JLabel("DYNAMIC PROMPT LADDER");
        title.setFont(ThemeSupport.sectionTitleFont(this));
        title.setForeground(ThemeSupport.TEXT_MUTED);

        ladderCombo.setFocusable(false);
        reloadBtn.setFocusable(false);
        pinRolesCheck.setFocusable(false);
        presetCombo.setFocusable(false);
        randomPresetBtn.setFocusable(false);
        randomPresetBtn.setMargin(new Insets(3, 8, 3, 8));
        randomPresetBtn.setToolTipText("Pick a random saved preset and send straight to Hello A2A (press R)");
        randomPresetBtn.addActionListener(e -> triggerRandomPrompt());
        sendPromptBtn.setFocusable(false);
        clearPromptBtn.setFocusable(false);

        ladderCombo.addActionListener(e -> {
            if (!syncing) {
                LadderItem item = (LadderItem) ladderCombo.getSelectedItem();
                if (item != null) {
                    setActiveLadder(item.ladder());
                    onLadderChanged.accept(item.ladder());
                }
            }
        });
        reloadBtn.setToolTipText("Reload ladders from ~/Documents/Magenta/magenta-rt-v3/a2a_presets/");
        reloadBtn.addActionListener(e -> onReloadLadders.run());

        JPanel topControls = new JPanel(new BorderLayout(6, 0));
        topControls.setOpaque(false);
        topControls.add(ladderCombo, BorderLayout.CENTER);
        topControls.add(reloadBtn, BorderLayout.EAST);

        JPanel header = new JPanel(new BorderLayout(0, 4));
        header.setOpaque(false);
        header.add(title, BorderLayout.NORTH);
        header.add(topControls, BorderLayout.SOUTH);

        rungGrid.setOpaque(false);
        rungGrid.setPreferredSize(new Dimension(340, 86));

        pinRolesCheck.setOpaque(false);
        pinRolesCheck.setForeground(ThemeSupport.TEXT_PRIMARY);
        pinRolesCheck.setToolTipText("Keep your active Bass/Drums/Keys toggles untouched when jumping rungs or gliding");
        pinRolesCheck.addActionListener(e -> onPinRolesChanged.accept(pinRolesCheck.isSelected()));

        activePromptLabel.setForeground(ThemeSupport.ACCENT_TEAL);
        activePromptLabel.setFont(activePromptLabel.getFont().deriveFont(Font.BOLD, 11.5f));

        JPanel statusRow = new JPanel(new BorderLayout(8, 0));
        statusRow.setOpaque(false);
        statusRow.add(pinRolesCheck, BorderLayout.WEST);
        statusRow.add(activePromptLabel, BorderLayout.EAST);

        presetCombo.setToolTipText("Jump to any factory or user preset (glide stepping stones hidden)");
        presetCombo.addActionListener(e -> {
            if (!syncing) {
                PresetItem item = (PresetItem) presetCombo.getSelectedItem();
                if (item != null && !item.id().isBlank() && !item.id().equals(activePresetId)) {
                    onSelectPreset.accept(item.id());
                }
            }
        });

        textPromptField.putClientProperty("JTextField.placeholderText", "Freeform text prompt (optional)...");
        textPromptField.addActionListener(e -> {
            if (sendPromptBtn.isEnabled()) {
                onSendTextPrompt.accept(textPromptField.getText());
            }
        });
        sendPromptBtn.addActionListener(e -> onSendTextPrompt.accept(textPromptField.getText()));
        clearPromptBtn.addActionListener(e -> onSendTextPrompt.accept(""));

        JPanel textBtns = new JPanel(new FlowLayout(FlowLayout.RIGHT, 4, 0));
        textBtns.setOpaque(false);
        textBtns.add(sendPromptBtn);
        textBtns.add(clearPromptBtn);

        JPanel textRow = new JPanel(new BorderLayout(6, 0));
        textRow.setOpaque(false);
        textRow.add(textPromptField, BorderLayout.CENTER);
        textRow.add(textBtns, BorderLayout.EAST);

        JPanel presetRow = new JPanel(new BorderLayout(6, 0));
        presetRow.setOpaque(false);
        presetRow.add(presetCombo, BorderLayout.CENTER);
        presetRow.add(randomPresetBtn, BorderLayout.EAST);

        JPanel footer = new JPanel(new GridLayout(3, 1, 0, 5));
        footer.setOpaque(false);
        footer.add(statusRow);
        footer.add(presetRow);
        footer.add(textRow);

        add(header, BorderLayout.NORTH);
        add(rungGrid, BorderLayout.CENTER);
        add(footer, BorderLayout.SOUTH);
    }

    void setLadders(List<PresetLadder> ladders) {
        syncing = true;
        try {
            DefaultComboBoxModel<LadderItem> model = new DefaultComboBoxModel<>();
            for (PresetLadder l : ladders) {
                model.addElement(new LadderItem(l));
            }
            ladderCombo.setModel(model);
            if (!ladders.isEmpty()) {
                PresetLadder sel = activeLadder != null
                        ? ladders.stream().filter(l -> l.id().equals(activeLadder.id())).findFirst().orElse(ladders.get(0))
                        : ladders.get(0);
                setActiveLadder(sel);
                for (int i = 0; i < model.getSize(); i++) {
                    if (model.getElementAt(i).ladder().id().equals(sel.id())) {
                        ladderCombo.setSelectedIndex(i);
                        break;
                    }
                }
            } else {
                setActiveLadder(null);
            }
        } finally {
            syncing = false;
        }
    }

    void setActiveLadder(PresetLadder ladder) {
        this.activeLadder = ladder;
        rungGrid.removeAll();
        rungPads.clear();
        if (ladder == null || ladder.rungs().isEmpty()) {
            rungGrid.setLayout(new BorderLayout());
            JLabel empty = new JLabel("No ladders found — run scripts/export_a2a_presets.py");
            empty.setForeground(ThemeSupport.TEXT_MUTED);
            rungGrid.add(empty, BorderLayout.CENTER);
        } else {
            List<LadderRung> rungs = ladder.rungs();
            rungGrid.setLayout(new GridLayout(1, rungs.size(), 8, 8));
            for (int i = 0; i < rungs.size(); i++) {
                int idx = i;
                RungPad pad = new RungPad(i + 1, rungs.get(i), () -> onRungClicked.accept(idx));
                pad.setEnabled(connected);
                rungPads.add(pad);
                rungGrid.add(pad);
            }
        }
        highlightActiveRung();
        rungGrid.revalidate();
        rungGrid.repaint();
    }

    void updateState(boolean isConnected, MrtState state, String glidePresetId,
            String glideRungLabel, int glideStepIdx, int glideTotalSteps) {
        syncing = true;
        try {
            this.connected = isConnected;
            sendPromptBtn.setEnabled(isConnected);
            clearPromptBtn.setEnabled(isConnected);
            presetCombo.setEnabled(isConnected);
            for (RungPad pad : rungPads) {
                pad.setEnabled(isConnected);
            }

            this.activeGlideRungLabel = glideRungLabel == null ? "" : glideRungLabel;
            this.activeGlideStepBadge = (glideTotalSteps > 0)
                    ? ("Glide " + (glideStepIdx + 1) + "/" + glideTotalSteps)
                    : "";

            if (state != null) {
                this.activePresetId = !state.promptId().isBlank() ? state.promptId() : glidePresetId;
                String shownName;
                if (PresetStore.isLadderGlideStone(this.activePresetId) && !this.activeGlideRungLabel.isBlank()) {
                    shownName = this.activeGlideRungLabel + " (" + this.activeGlideStepBadge + ")";
                } else if (!state.prompt().isBlank()) {
                    String kind = state.promptKind().isBlank() ? "" : " (" + state.promptKind() + ")";
                    shownName = trim(state.prompt(), 28) + kind;
                } else {
                    shownName = "None";
                }
                activePromptLabel.setText("Active: " + shownName);
                rebuildPresetBrowserIfNeeded(state.presetGroups());
            } else {
                activePromptLabel.setText("Active: --");
            }
            randomPresetBtn.setEnabled(isConnected && (customRandomAction != null || !randomPool.isEmpty()));
            highlightActiveRung();
        } finally {
            syncing = false;
        }
    }

    private void rebuildPresetBrowserIfNeeded(List<MrtPresetGroup> groups) {
        List<PresetItem> items = new ArrayList<>();
        items.add(new PresetItem("", "Browse Hello A2A presets…"));
        List<MrtPreset> userPresets = new ArrayList<>();
        List<MrtPreset> allPresets = new ArrayList<>();
        for (MrtPresetGroup group : groups) {
            for (MrtPreset p : group.presets()) {
                if (PresetStore.isGlideStone(p.id())) {
                    continue;
                }
                String prefix = group.user() ? "★ " : "";
                items.add(new PresetItem(p.id(), prefix + p.title()));
                if (!"roulette_live".equals(p.id())) {
                    allPresets.add(p);
                    if (group.user()) {
                        userPresets.add(p);
                    }
                }
            }
        }
        randomPool.clear();
        randomPool.addAll(userPresets.size() >= 2 ? userPresets : allPresets);
        refreshRandomButtonTooltip(userPresets.size() >= 2);
        if (presetCombo.getItemCount() != items.size()) {
            presetCombo.setModel(new DefaultComboBoxModel<>(items.toArray(PresetItem[]::new)));
        }
    }

    private void refreshRandomButtonTooltip(boolean usingSavedOnly) {
        if (customRandomAction != null) {
            randomPresetBtn.setToolTipText(customRandomTooltip != null && !customRandomTooltip.isBlank()
                    ? customRandomTooltip
                    : "Send a random prompt to Hello A2A (press R)");
        } else if (randomPool.isEmpty()) {
            randomPresetBtn.setToolTipText("No saved presets available yet");
        } else {
            String scope = usingSavedOnly ? "saved" : "available";
            randomPresetBtn.setToolTipText(
                    "Send a random " + scope + " preset to Hello A2A ("
                            + randomPool.size() + " presets • respects Pin Roles • press R)");
        }
    }

    /**
     * Allows a host cockpit (e.g. {@code practice-studio}) to override the
     * {@code ✦ Random} button with a filtered-table Prompt Roulette action.
     * Pass {@code null} to restore the built-in saved-preset randomizer.
     */
    void setCustomRandomAction(Runnable action, String tooltip) {
        this.customRandomAction = action;
        this.customRandomTooltip = tooltip;
        refreshRandomButtonTooltip(true);
        randomPresetBtn.setEnabled(connected && (customRandomAction != null || !randomPool.isEmpty()));
    }

    /** Invokes the host-installed random prompt action if present, else selects a random saved preset. */
    String triggerRandomPrompt() {
        if (customRandomAction != null) {
            if (connected) {
                customRandomAction.run();
            }
            return null;
        }
        return selectRandomPreset();
    }

    /**
     * Picks a random non-glide preset distinct from the currently active preset
     * (when possible) and dispatches it immediately to Hello A2A.
     */
    String selectRandomPreset() {
        if (!connected || randomPool.isEmpty()) {
            return null;
        }
        List<MrtPreset> candidates = randomPool.size() > 1
                ? randomPool.stream().filter(p -> !p.id().equals(activePresetId)).toList()
                : randomPool;
        if (candidates.isEmpty()) {
            candidates = randomPool;
        }
        MrtPreset chosen = candidates.get(rng.nextInt(candidates.size()));
        syncing = true;
        try {
            for (int i = 0; i < presetCombo.getItemCount(); i++) {
                PresetItem item = presetCombo.getItemAt(i);
                if (item != null && chosen.id().equals(item.id())) {
                    presetCombo.setSelectedIndex(i);
                    break;
                }
            }
        } finally {
            syncing = false;
        }
        onSelectPreset.accept(chosen.id());
        return chosen.id();
    }

    private void highlightActiveRung() {
        boolean isLadderStone = PresetStore.isLadderGlideStone(activePresetId);
        for (RungPad pad : rungPads) {
            boolean exact = !activePresetId.isBlank() && activePresetId.equals(pad.rung.presetId());
            boolean viaGlide = isLadderStone && !activeGlideRungLabel.isBlank()
                    && activeGlideRungLabel.equalsIgnoreCase(pad.rung.label());
            pad.setActive(exact || viaGlide);
        }
    }

    boolean isPinRolesSelected() {
        return pinRolesCheck.isSelected();
    }

    void setPinRolesSelected(boolean selected) {
        syncing = true;
        try {
            pinRolesCheck.setSelected(selected);
        } finally {
            syncing = false;
        }
    }

    PresetLadder selectLadderById(String ladderId) {
        if (ladderId == null || ladderId.isBlank()) {
            return null;
        }
        syncing = true;
        try {
            for (int i = 0; i < ladderCombo.getItemCount(); i++) {
                LadderItem item = ladderCombo.getItemAt(i);
                if (item != null && ladderId.equals(item.ladder().id())) {
                    ladderCombo.setSelectedIndex(i);
                    setActiveLadder(item.ladder());
                    return item.ladder();
                }
            }
            return null;
        } finally {
            syncing = false;
        }
    }

    List<RungPad> rungPads() {
        return List.copyOf(rungPads);
    }

    JButton randomPresetButton() {
        return randomPresetBtn;
    }

    String activePromptLabelText() {
        return activePromptLabel.getText();
    }

    JTextField textPromptField() {
        return textPromptField;
    }

    JButton sendPromptButton() {
        return sendPromptBtn;
    }

    private static String trim(String s, int max) {
        return s.length() <= max ? s : s.substring(0, max - 1) + "…";
    }

    private record LadderItem(PresetLadder ladder) {
        @Override
        public String toString() {
            int stones = ladder.glideSteps().size();
            return stones >= 2
                    ? ladder.title() + "  [" + ladder.rungs().size() + " rungs / " + stones + " glide]"
                    : ladder.title() + "  [" + ladder.rungs().size() + " rungs]";
        }
    }

    private record PresetItem(String id, String label) {
        @Override
        public String toString() {
            return label;
        }
    }

    /** Large custom-painted clickable energy rung button. */
    static final class RungPad extends JButton {

        private static final long serialVersionUID = 1L;
        final LadderRung rung;
        private final int hotkey;
        private boolean active;

        RungPad(int hotkey, LadderRung rung, Runnable onClick) {
            this.hotkey = hotkey;
            this.rung = rung;
            setFocusable(false);
            setFocusPainted(false);
            setBorderPainted(false);
            setContentAreaFilled(false);
            setOpaque(false);
            setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
            setToolTipText(rung.label() + " (" + rung.presetId() + ") — press [" + hotkey + "]");
            addActionListener(e -> onClick.run());
        }

        void setActive(boolean active) {
            if (this.active != active) {
                this.active = active;
                repaint();
            }
        }

        boolean isActive() {
            return active;
        }

        @Override
        protected void paintComponent(Graphics g) {
            Graphics2D g2 = (Graphics2D) g.create();
            try {
                g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
                int w = getWidth();
                int h = getHeight();
                Color accent = ThemeSupport.energyColor(rung.energy());
                Color bg = active
                        ? ThemeSupport.lerp(ThemeSupport.BG_ELEVATED, accent, 0.24)
                        : (getModel().isRollover() ? ThemeSupport.BG_ELEVATED : ThemeSupport.BG_APP);

                g2.setColor(bg);
                g2.fillRoundRect(1, 1, w - 3, h - 3, 10, 10);

                // Top color accent bar
                g2.setColor(isEnabled() ? accent : ThemeSupport.BORDER_SUBTLE);
                g2.fillRoundRect(8, 6, Math.max(12, w - 16), 4, 4, 4);

                // Outer border (bright glow when active)
                g2.setColor(active ? accent : ThemeSupport.BORDER_SUBTLE);
                g2.drawRoundRect(1, 1, w - 3, h - 3, 10, 10);
                if (active) {
                    g2.setColor(ThemeSupport.withAlpha(accent, 110));
                    g2.drawRoundRect(2, 2, w - 5, h - 5, 9, 9);
                }

                // Hotkey badge
                g2.setFont(getFont().deriveFont(Font.BOLD, 10f));
                g2.setColor(ThemeSupport.TEXT_MUTED);
                g2.drawString(String.valueOf(hotkey), 10, 24);

                // Rung label
                g2.setFont(getFont().deriveFont(Font.BOLD, 13.5f));
                g2.setColor(isEnabled() ? ThemeSupport.TEXT_PRIMARY : ThemeSupport.TEXT_MUTED);
                int lw = g2.getFontMetrics().stringWidth(rung.label());
                g2.drawString(rung.label(), Math.max(8, (w - lw) / 2), h / 2 + 5);

                // Subtitle
                if (!rung.subtitle().isBlank()) {
                    g2.setFont(getFont().deriveFont(Font.PLAIN, 11f));
                    g2.setColor(active ? accent : ThemeSupport.TEXT_MUTED);
                    int sw = g2.getFontMetrics().stringWidth(rung.subtitle());
                    g2.drawString(rung.subtitle(), Math.max(8, (w - sw) / 2), h - 12);
                }
            } finally {
                g2.dispose();
            }
        }
    }
}
