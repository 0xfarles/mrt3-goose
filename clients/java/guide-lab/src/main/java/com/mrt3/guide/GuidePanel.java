package com.mrt3.guide;

import javax.swing.*;
import java.awt.*;
import java.util.function.Consumer;

/** Embeddable control view. Only the standalone launcher owns an output device. */
public final class GuidePanel extends JPanel {
    private final JComboBox<GuideMixer.Mode> mode = new JComboBox<>(GuideMixer.Mode.values());
    private final JSlider pad = new JSlider(0, 100, 100);
    private final JSlider rhythm = new JSlider(0, 100, 100);
    private final JSlider keysTrim = new JSlider(0, 200, 100);
    private final JSlider handoff = new JSlider(0, 100, 0);
    private final JLabel phase = new JLabel("Ready", SwingConstants.RIGHT);
    private final JLabel hint = new JLabel();
    private final RhythmView pattern;

    public GuidePanel(AccentScore score, Consumer<GuideMixer.Controls> sink) {
        setLayout(new BoxLayout(this, BoxLayout.PAGE_AXIS));
        setBorder(BorderFactory.createEmptyBorder(20, 24, 18, 24));
        var title = new JLabel("Pass the accent");
        title.setFont(title.getFont().deriveFont(Font.BOLD, 23f));
        row(title, phase);
        row(new JLabel("Am7   →   D9      ·      8 bars      ·      4/4"),
                new JLabel(score.bpm() + " BPM     " + Math.round(score.swing() * 100) + "% swing"));
        pattern = new RhythmView(score);
        pattern.setAlignmentX(Component.LEFT_ALIGNMENT);
        add(Box.createVerticalStrut(12));
        add(pattern);
        add(Box.createVerticalStrut(10));
        mode.setSelectedItem(GuideMixer.Mode.PASS);
        row(new JLabel("Gesture"), mode);
        row(hint, null);
        Runnable update = () -> {
            var m = (GuideMixer.Mode) mode.getSelectedItem();
            hint.setText(switch (m) {
                case PAD -> "Sustain the chords alone.";
                case HATS -> "Fade the hats in and out. Leave the last two bars clear.";
                case PASS -> "Move the same accents from hats to piano over bars 3 and 4.";
                case REPLY -> "Let the piano answer one eighth later, then fade it out.";
                case MANUAL -> "Move between hats and piano freely. The automatic fade is off.";
            });
            handoff.setEnabled(m == GuideMixer.Mode.MANUAL);
            rhythm.setEnabled(m != GuideMixer.Mode.PAD);
            keysTrim.setEnabled(m != GuideMixer.Mode.PAD && m != GuideMixer.Mode.HATS);
            var c = new GuideMixer.Controls(m, pad.getValue() / 100., rhythm.getValue() / 100.,
                    handoff.getValue() / 100., keysTrim.getValue() / 100.);
            pattern.controls = c;
            pattern.repaint();
            sink.accept(c);
        };
        slider("Harmonic anchor", pad, update);
        slider("Rhythmic guide", rhythm, update);
        slider("Piano trim", keysTrim, update);
        slider("Manual   ·   hats → piano", handoff, update);
        mode.addActionListener(e -> update.run());
        update.run();
    }

    private void row(JComponent left, JComponent right) {
        var row = new JPanel(new BorderLayout(12, 0));
        row.setAlignmentX(Component.LEFT_ALIGNMENT);
        row.add(left, BorderLayout.CENTER);
        if (right != null) row.add(right, BorderLayout.EAST);
        row.setMaximumSize(new Dimension(Integer.MAX_VALUE, row.getPreferredSize().height + 4));
        add(row);
        add(Box.createVerticalStrut(5));
    }

    private void slider(String name, JSlider slider, Runnable update) {
        var value = new JLabel(slider.getValue() + "%");
        slider.getAccessibleContext().setAccessibleName(name);
        row(new JLabel(name), value);
        slider.setAlignmentX(Component.LEFT_ALIGNMENT);
        add(slider);
        add(Box.createVerticalStrut(8));
        slider.addChangeListener(e -> {
            value.setText(slider.getValue() + "%");
            update.run();
        });
    }

    /** For a host gesture or footswitch. Call on the Swing event thread. */
    public void setMode(GuideMixer.Mode gesture) {
        mode.setSelectedItem(gesture);
    }

    /** The playhead follows samples consumed by the device, excluding queued buffers. */
    public void setPosition(double bars) {
        int bar = (int) bars;
        phase.setText("Bar " + (bar + 1) + " / 8     •     " + (bar % 4 < 2 ? "Am7" : "D9"));
        pattern.bars = bars;
        pattern.repaint();
    }

    /** Preview both parts on the warped MIDI grid, including the shifted reply. */
    private static final class RhythmView extends JComponent {
        final AccentScore score;
        final double[] levels = new double[4];
        GuideMixer.Controls controls;
        double bars = Double.NaN;

        RhythmView(AccentScore score) {
            this.score = score;
            setPreferredSize(new Dimension(475, 92));
            setMaximumSize(new Dimension(Integer.MAX_VALUE, 92));
        }

        @Override protected void paintComponent(Graphics g) {
            Graphics2D p = (Graphics2D) g.create();
            p.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            p.setColor(new Color(0x1b2025));
            p.fillRoundRect(0, 0, getWidth(), getHeight(), 14, 14);
            boolean active = Double.isFinite(bars);
            GuideMixer.targets(controls, active ? bars : 3, levels);
            double width = getWidth() - 86;
            for (int lane = 0; lane < 2; lane++) {
                int y = 34 + 25 * lane;
                var ink = new Color(lane == 0 ? 0x71dcca : 0xf9b779);
                double level = lane == 0 ? levels[1] : levels[2] + levels[3];
                p.setColor(ink);
                p.drawString(lane == 0 ? "Hats" : "Piano", 12, y + 11);
                for (int i = 0; i < 16; i++) {
                    int left = x(i, width);
                    int right = x(i + 1, width);
                    if (i % 4 == 0 && lane == 0) {
                        p.setColor(new Color(0xb7bec8));
                        p.drawString(String.valueOf(i / 4 + 1), left, 21);
                    }
                    int shift = lane == 1 && controls.mode() == GuideMixer.Mode.REPLY ? 2 : 0;
                    char hit = score.motif().charAt((i + 16 - shift) % 16);
                    p.setColor(new Color(0x343d45));
                    p.fillRoundRect(left, y, right - left - 3, 14, 6, 6);
                    if (hit != '.') {
                        int alpha = (int) (35 + Math.min(1, level) * (hit == 'X' ? 220 : 105));
                        p.setColor(new Color(ink.getRed(), ink.getGreen(), ink.getBlue(), alpha));
                        p.fillRoundRect(left, y, right - left - 3, 14, 6, 6);
                    }
                }
            }
            if (active) {
                p.setColor(Color.WHITE);
                p.fillRect(70 + (int) (width * (bars % 1)), 27, 2, 52);
            }
            p.dispose();
        }

        private int x(int i, double width) {
            return 70 + (int) Math.round(width * score.warp(i * AccentScore.PPQ / 4) / AccentScore.BAR);
        }
    }

    public static void showWindow(GuideMixer mixer, AccentScore score) throws Exception {
        GuideOutput.show(() -> new GuideOutput.Source() {
            private volatile GuideMixer.Controls controls;
            private final GuidePanel panel = new GuidePanel(score, c -> controls = c);
            private final GuideMixer.Controls silent = new GuideMixer.Controls(GuideMixer.Mode.PAD, 0, 0, 0, 1);
            private int start;

            public JPanel view() { return panel; }
            public void starting() { start = mixer.cursor(); }
            public int fill(byte[] buffer, int count, boolean stopping) {
                return mixer.fill(buffer, count, stopping ? silent : controls);
            }
            public void refresh(long frames) {
                long pos = (start + frames) % mixer.frames();
                panel.setPosition((double) pos * AccentScore.BARS / mixer.frames());
            }
            public void stopped() {
                panel.phase.setText("Stopped");
                panel.pattern.bars = Double.NaN;
                panel.pattern.repaint();
            }
        });
    }
}
