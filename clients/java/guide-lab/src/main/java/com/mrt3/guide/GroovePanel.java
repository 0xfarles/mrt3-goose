package com.mrt3.guide;

import com.fasterxml.jackson.databind.ObjectMapper;
import javax.swing.*;
import java.awt.*;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.Locale;

/** Two editable 4/4 grooves, an independent tempo walk, and separate pad and rhythm sends. */
public final class GroovePanel extends JPanel implements GuideOutput.Source {
    private static final Color TEAL = new Color(0x71dcca), GOLD = new Color(0xf5b673);
    private static final Color INK = new Color(0x141c22), DIM = new Color(0xabb6c4);
    private static final GroovePreset[] PRESETS = GroovePreset.values();
    private static final String[] DRUMS = {"Hats", "Snare", "Kick"};
    private final GrooveEngine engine;
    private final Editor a, b;
    private final JLabel pulse = meter("", 225), tempo = meter("", 146), route = meter("At A", 170);
    private final JLabel walkStatus = meter("Steady", 88), sendStatus = meter("Kit open", 165);
    private final JSlider morph = slider("Groove position", 0);
    private final JSlider pad = slider("Pad", 100), drums = slider("Kit", 68), density = slider("Density", 100);
    private final JComboBox<Integer> bars = new JComboBox<>(new Integer[]{1, 2, 4, 8, 16, 32, 64});
    private final JComboBox<GroovePath.Mode> mode = new JComboBox<>(GroovePath.Mode.values());
    private final JComboBox<Integer> pace = new JComboBox<>(new Integer[]{1, 2, 4, 8, 16, 32, 64});
    private final JSpinner target;
    private boolean reflecting;
    private double destination = Double.NaN;

    /** Supplied by a host with a managed Roulette sidecar. Null hides the control in simulators. */
    @FunctionalInterface
    public interface PromptGlide {
        boolean apply(int seconds) throws Exception;
    }

    public GroovePanel(GrooveEngine engine) {
        this(engine, GroovePanel::applyLocalGlide);
    }

    public GroovePanel(GrooveEngine engine, PromptGlide glide) {
        this.engine = engine;
        target = new JSpinner(new SpinnerNumberModel(engine.bpm(), 60.0, 180.0, 0.5));
        setLayout(new BoxLayout(this, BoxLayout.Y_AXIS));
        setBorder(BorderFactory.createEmptyBorder(16, 22, 8, 22));
        var title = new JLabel("Groove walk");
        title.setFont(title.getFont().deriveFont(Font.BOLD, 22f));
        tempo.setFont(tempo.getFont().deriveFont(Font.BOLD, 20f));
        tempo.setForeground(TEAL);
        row(title, Box.createHorizontalGlue(), pulse, tempo);
        pace.setSelectedItem(16);
        pace.getAccessibleContext().setAccessibleName("Bars per BPM");
        target.getAccessibleContext().setAccessibleName("Target BPM");
        row(new JLabel("Target"), target, new JLabel("BPM"), Box.createHorizontalStrut(6),
                new JLabel("1 BPM every"), pace, new JLabel("bars"),
                button("Walk", this::walk), button("Hold BPM", () -> {
                    engine.holdTempo();
                    destination = Double.NaN;
                    walkStatus.setText("Steady");
                }), Box.createHorizontalGlue(), walkStatus);
        a = new Editor(0, TEAL);
        b = new Editor(1, GOLD);
        add(a);
        add(Box.createVerticalStrut(7));
        add(b);
        add(Box.createVerticalStrut(8));
        var help = new JLabel("Click a step to cycle through rest, light and accent. Right-click clears it.");
        help.setForeground(DIM);
        row(help);
        bars.setSelectedItem(4);
        bars.getAccessibleContext().setAccessibleName("Travel time in bars");
        mode.getAccessibleContext().setAccessibleName("Interpolation mode");
        var hint = new JLabel(GroovePath.Mode.STAGGERED.hint);
        hint.setForeground(DIM);
        mode.addActionListener(e -> {
            hint.setText(selectedMode().hint);
            compile();
        });
        row(new JLabel("Path"), mode, hint);
        row(button("To A", () -> go(0)), button("Hold", () -> {
            engine.hold();
            route.setText("Holding");
        }), button("To B", () -> go(1)), new JLabel("over"), bars, new JLabel("bars"),
                Box.createHorizontalGlue(), route);
        row(new JLabel("A"), morph, new JLabel("B"));
        morph.addChangeListener(e -> {
            if (reflecting) return;
            engine.setPosition(morph.getValue() / 100.);
            route.setText("Held     " + morph.getValue() + "% B");
        });
        row(new JLabel("Pad"), pad, new JLabel("Kit"), drums, new JLabel("Density"), density);
        for (var fader : new JSlider[]{pad, drums, density}) {
            fader.addChangeListener(e -> engine.setLevels(new GrooveEngine.Levels(
                    pad.getValue() / 100., drums.getValue() / 100., density.getValue() / 100.)));
        }
        row(button("Fade out", () -> fade(false)), button("Bring back", () -> fade(true)),
                new JLabel("Kit only   ·   2 bars"), Box.createHorizontalGlue(), sendStatus);
        if (glide != null) addPromptGlide(glide);
        updateClock();
        compile();
    }

    /** Explicit session change only. Opening this panel never contacts or changes Studio. */
    private void addPromptGlide(PromptGlide glide) {
        var span = new JComboBox<>(new String[]{"Original timing", "6 s", "8 s", "12 s", "16 s", "24 s"});
        span.setSelectedIndex(2);
        span.getAccessibleContext().setAccessibleName("Prompt Roulette glide duration");
        var apply = new JButton("Apply to Roulette");
        var status = meter("Next sends this session", 235);
        apply.setToolTipText("Changes future prompt switches on the local sidecar. No prompt is sent.");
        apply.addActionListener(event -> {
            int seconds = new int[]{0, 6, 8, 12, 16, 24}[span.getSelectedIndex()];
            status.setText("Applying…");
            apply.setEnabled(false);
            span.setEnabled(false);
            Thread.ofVirtual().start(() -> {
                String result;
                try {
                    if (glide.apply(seconds)) {
                        result = seconds == 0 ? "Original timing restored" : "Next sends   ·   " + seconds + " s";
                    } else result = "Check Roulette version";
                } catch (Exception ex) {
                    result = "Check Studio Roulette";
                }
                String message = result;
                SwingUtilities.invokeLater(() -> {
                    status.setText(message);
                    span.setEnabled(true);
                    apply.setEnabled(true);
                });
            });
        });
        row(new JLabel("Audio prompt"), span, apply, Box.createHorizontalGlue(), status);
    }

    private static boolean applyLocalGlide(int seconds) throws Exception {
        String value = seconds == 0 ? "null" : Integer.toString(seconds);
        var request = HttpRequest.newBuilder(URI.create("http://127.0.0.1:8766/api/prompt_glide"))
                .timeout(Duration.ofSeconds(3))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString("{\"span_sec\":" + value + "}"))
                .build();
        try (var client = HttpClient.newHttpClient()) {
            var response = client.send(request, HttpResponse.BodyHandlers.ofString());
            var reply = new ObjectMapper().readTree(response.body());
            var returned = reply.path("span_sec");
            return response.statusCode() == 200 && reply.path("ok").asBoolean()
                    && (seconds == 0 ? returned.isNull() : returned.asDouble() == seconds);
        }
    }

    private void walk() {
        try {
            target.commitEdit();
        } catch (java.text.ParseException ex) {
            Toolkit.getDefaultToolkit().beep();
            target.setValue(engine.bpm());
            return;
        }
        destination = ((Number) target.getValue()).doubleValue();
        engine.walk(destination, (int) pace.getSelectedItem());
        walkStatus.setText("To " + destination);
    }

    private void go(double to) {
        engine.travel(to, (int) bars.getSelectedItem());
        route.setText("Next bar  →  " + (to == 0 ? "A" : "B"));
    }

    private void fade(boolean audible) {
        engine.fade(audible, 2);
        sendStatus.setText(audible ? "Bring back queued" : "Fade queued");
    }

    private GroovePath.Mode selectedMode() {
        return (GroovePath.Mode) mode.getSelectedItem();
    }

    private void compile() {
        engine.setPath(new GroovePath(a.get(), b.get(), selectedMode()));
    }

    private static JLabel meter(String text, int width) {
        JLabel field = new JLabel(text, SwingConstants.RIGHT);
        Dimension size = new Dimension(width, 25);
        field.setMinimumSize(size);
        field.setPreferredSize(size);
        field.setMaximumSize(size);
        return field;
    }

    private static JSlider slider(String name, int value) {
        var slider = new JSlider(0, 100, value);
        slider.getAccessibleContext().setAccessibleName(name);
        slider.setPreferredSize(new Dimension(128, 24));
        slider.addChangeListener(e -> slider.setToolTipText(name + "   " + slider.getValue() + "%"));
        return slider;
    }

    private static JButton button(String title, Runnable action) {
        var b = new JButton(title);
        b.addActionListener(e -> action.run());
        return b;
    }

    private static JPanel line(Component... items) {
        var p = new JPanel();
        p.setLayout(new BoxLayout(p, BoxLayout.X_AXIS));
        p.setAlignmentX(LEFT_ALIGNMENT);
        p.setOpaque(false);
        for (var item : items) {
            if (p.getComponentCount() != 0) p.add(Box.createHorizontalStrut(8));
            if (item instanceof JComboBox || item instanceof JSpinner) {
                item.setMaximumSize(item.getPreferredSize());
            }
            p.add(item);
        }
        p.setMaximumSize(new Dimension(Integer.MAX_VALUE, p.getPreferredSize().height));
        return p;
    }

    private void row(Component... items) {
        add(line(items));
        add(Box.createVerticalStrut(8));
    }

    private final class Editor extends JPanel {
        private final char[][] cells = new char[3][16];
        private final JButton[][] buttons = new JButton[3][16];
        private final JLabel[] beats = new JLabel[16];
        private final JComboBox<String> preset = new JComboBox<>();
        private final JSlider swing = new JSlider(50, 66);
        private final JLabel swingText = meter("", 42);
        private final Color color;
        private final String name;
        private boolean loading;
        private int previous = -1;

        Editor(int side, Color color) {
            super(new BorderLayout(0, 6));
            name = side == 0 ? "A" : "B";
            this.color = color;
            setAlignmentX(LEFT_ALIGNMENT);
            setBorder(BorderFactory.createEmptyBorder(9, 12, 10, 12));
            setBackground(new Color(0x222b32));
            var letter = new JLabel(name);
            letter.setForeground(color);
            letter.setFont(letter.getFont().deriveFont(Font.BOLD, 17f));
            for (var item : PRESETS) preset.addItem(item.toString());
            preset.addItem("Custom");
            preset.setMaximumRowCount(PRESETS.length + 1);
            preset.setSelectedIndex(side);
            preset.setToolTipText("For a smooth move, change the opposite end, then travel to it.");
            preset.getAccessibleContext().setAccessibleName(name + " preset");
            swing.getAccessibleContext().setAccessibleName(name + " swing");
            swing.setPreferredSize(new Dimension(140, 22));
            add(line(letter, preset, Box.createHorizontalGlue(), new JLabel("Swing"), swing, swingText),
                    BorderLayout.NORTH);
            var grid = new JPanel(new GridLayout(4, 17, 4, 3));
            grid.setOpaque(false);
            grid.add(new JLabel());
            for (int i = 0; i < 16; i++) {
                beats[i] = new JLabel(i % 4 == 0 ? String.valueOf(i / 4 + 1) : "·", SwingConstants.CENTER);
                beats[i].setForeground(DIM);
                grid.add(beats[i]);
            }
            for (int lane = 0; lane < 3; lane++) {
                var label = new JLabel(DRUMS[lane]);
                label.setFont(label.getFont().deriveFont(11f));
                grid.add(label);
                for (int i = 0; i < 16; i++) {
                    int v = lane, s = i;
                    var cell = button("", () -> edit(v, s, false));
                    cell.setMargin(new Insets(0, 0, 0, 0));
                    cell.setPreferredSize(new Dimension(36, 20));
                    cell.putClientProperty("JButton.minimumWidth", 0);
                    cell.addMouseListener(new java.awt.event.MouseAdapter() {
                        @Override public void mousePressed(java.awt.event.MouseEvent e) {
                            if (SwingUtilities.isRightMouseButton(e)) edit(v, s, true);
                        }
                    });
                    buttons[lane][i] = cell;
                    grid.add(cell);
                }
            }
            add(grid);
            load(side);
            preset.addActionListener(e -> {
                if (preset.getSelectedIndex() < PRESETS.length) {
                    load(preset.getSelectedIndex());
                    compile();
                }
            });
            swing.addChangeListener(e -> {
                if (loading) return;
                swingText.setText(swing.getValue() + "%");
                preset.setSelectedIndex(PRESETS.length);
                if (!swing.getValueIsAdjusting()) compile();
            });
            setMaximumSize(new Dimension(Integer.MAX_VALUE, getPreferredSize().height));
        }

        void load(int index) {
            loading = true;
            var source = PRESETS[index].pattern();
            for (int v = 0; v < 3; v++) {
                cells[v] = source.row(v).toCharArray();
                for (int i = 0; i < 16; i++) paintStep(v, i);
            }
            swing.setValue((int) Math.round(source.swing() * 100));
            swingText.setText(swing.getValue() + "%");
            loading = false;
        }

        void edit(int v, int i, boolean clear) {
            cells[v][i] = clear ? '.' : switch (cells[v][i]) {
                case '.' -> 'x';
                case 'x' -> 'X';
                default -> '.';
            };
            paintStep(v, i);
            preset.setSelectedIndex(PRESETS.length);
            compile();
        }

        void paintStep(int v, int i) {
            var cell = buttons[v][i];
            char hit = cells[v][i];
            cell.setBackground(switch (hit) {
                case 'X' -> color;
                case 'x' -> color.darker().darker();
                default -> new Color(i % 4 == 0 ? 0x46545f : 0x35414a);
            });
            cell.setForeground(hit == 'X' ? INK : Color.WHITE);
            cell.setText(hit == 'X' ? "●" : hit == 'x' ? "•" : "");
            String level = hit == 'X' ? "accent" : hit == 'x' ? "light" : "rest";
            String desc = name + " " + DRUMS[v] + " step " + (i + 1) + " · " + level;
            cell.setToolTipText(desc);
            cell.getAccessibleContext().setAccessibleName(desc);
        }

        GroovePath.Pattern get() {
            return new GroovePath.Pattern(new String(cells[0]), new String(cells[1]),
                    new String(cells[2]), swing.getValue() / 100.);
        }

        void mark(int index) {
            if (index == previous) return;
            if (previous >= 0) {
                beats[previous].setOpaque(false);
                beats[previous].setForeground(DIM);
                beats[previous].repaint();
            }
            if (index >= 0) {
                beats[index].setOpaque(true);
                beats[index].setBackground(color);
                beats[index].setForeground(INK);
            }
            previous = index;
        }
    }

    private void updateClock() {
        int n = (int) engine.beat();
        pulse.setText("Bar " + (n / 4 + 1) + "   ·   Beat " + (n % 4 + 1) + "   ·   " +
                (n % 16 < 8 ? "Am7" : "D9") + "     ");
        tempo.setText(String.format(Locale.ROOT, "%.3f BPM", engine.bpm()));
        if (engine.bpm() == destination) walkStatus.setText("Arrived");
    }

    @Override public JPanel view() { return this; }
    @Override public void starting() {}
    @Override public int fill(byte[] out, int count, boolean stopping) {
        return engine.fill(out, count, stopping);
    }
    @Override public void refresh(long playedFrames) {
        updateClock();
        a.mark(engine.step());
        b.mark(engine.step());
        if (!morph.getValueIsAdjusting()) {
            reflecting = true;
            morph.setValue((int) Math.round(engine.position() * 100));
            reflecting = false;
        }
        String state = engine.queued() ? "Queued" : engine.moving() ? "Moving" : "Held";
        route.setText(state + "     " + morph.getValue() + "% B");
        sendStatus.setText("Kit envelope     " + Math.round(100 * engine.intensity()) + "%");
    }
    @Override public void stopped() {
        a.mark(-1);
        b.mark(-1);
        updateClock();
    }
}
