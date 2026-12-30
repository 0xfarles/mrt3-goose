package com.mrt3.control.ui;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Dimension;
import java.awt.Font;
import java.awt.GradientPaint;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.geom.Path2D;
import java.util.Locale;
import java.util.Map;

import javax.swing.JComponent;

import com.mrt3.control.glide.KnobGlideConfig;
import com.mrt3.control.glide.KnobGlideSnapshot;
import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtProfile;

/**
 * Custom-painted dark oscilloscope card visualizing the continuous Creativity /
 * Knob Glide LFO trajectory between {@code fromProfile} (0%) and
 * {@code toProfile} (100%) with live interpolated parameter telemetry.
 */
public final class KnobGlideArcCanvas extends JComponent {

    private static final long serialVersionUID = 1L;

    private KnobGlideSnapshot snapshot;

    public KnobGlideArcCanvas() {
        setPreferredSize(new Dimension(360, 112));
        setMinimumSize(new Dimension(240, 96));
        setOpaque(false);
    }

    public void update(KnobGlideSnapshot snapshot) {
        this.snapshot = snapshot;
        repaint();
    }

    @Override
    protected void paintComponent(Graphics g) {
        Graphics2D g2 = (Graphics2D) g.create();
        try {
            g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            int w = getWidth();
            int h = getHeight();

            g2.setColor(ThemeSupport.BG_APP);
            g2.fillRoundRect(0, 0, w - 1, h - 1, 10, 10);
            g2.setColor(ThemeSupport.BORDER_SUBTLE);
            g2.drawRoundRect(0, 0, w - 1, h - 1, 10, 10);

            int padLeft = 56;
            int padRight = 14;
            int padTop = 24;
            int padBottom = 14;
            int pw = Math.max(40, w - padLeft - padRight);
            int ph = Math.max(36, h - padTop - padBottom);

            KnobGlideConfig cfg = snapshot == null ? KnobGlideConfig.DEFAULT : snapshot.config();

            // Shade inactive regions outside [minPos, maxPos]
            int yMaxBound = mapY(cfg.maxPos(), padTop, ph);
            int yMinBound = mapY(cfg.minPos(), padTop, ph);
            g2.setColor(new Color(0, 0, 0, 60));
            if (yMaxBound > padTop) {
                g2.fillRect(padLeft, padTop, pw, yMaxBound - padTop);
            }
            if (yMinBound < padTop + ph) {
                g2.fillRect(padLeft, yMinBound, pw, padTop + ph - yMinBound);
            }

            // Horizontal guides: To (100%), Mid (50%), From (0%)
            g2.setFont(getFont().deriveFont(Font.PLAIN, 10f));
            BasicStroke dashed = new BasicStroke(1f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_BEVEL,
                    0f, new float[] {3f, 4f}, 0f);
            String fromLbl = shortAxis(snapshot == null ? null : snapshot.fromProfile(), "From");
            String toLbl = shortAxis(snapshot == null ? null : snapshot.toProfile(), "To");
            drawGuide(g2, padLeft, pw, mapY(1.0, padTop, ph), toLbl, ThemeSupport.ACCENT_CORAL, dashed);
            drawGuide(g2, padLeft, pw, mapY(0.5, padTop, ph), "50%", ThemeSupport.ACCENT_VIOLET, dashed);
            drawGuide(g2, padLeft, pw, mapY(0.0, padTop, ph), fromLbl, ThemeSupport.ACCENT_BLUE, dashed);

            // Preview curve
            double[] curve = snapshot == null ? new double[0] : snapshot.previewCurve();
            if (curve.length >= 2) {
                Path2D.Double line = new Path2D.Double();
                Path2D.Double fill = new Path2D.Double();
                for (int i = 0; i < curve.length; i++) {
                    double px = padLeft + (pw * (double) i) / (curve.length - 1);
                    double py = mapY(curve[i], padTop, ph);
                    if (i == 0) {
                        line.moveTo(px, py);
                        fill.moveTo(px, padTop + ph);
                        fill.lineTo(px, py);
                    } else {
                        line.lineTo(px, py);
                        fill.lineTo(px, py);
                    }
                }
                fill.lineTo(padLeft + pw, padTop + ph);
                fill.closePath();

                g2.setPaint(new GradientPaint(0, padTop, ThemeSupport.withAlpha(ThemeSupport.ACCENT_VIOLET, 60),
                        0, padTop + ph, ThemeSupport.withAlpha(ThemeSupport.ACCENT_BLUE, 5)));
                g2.fill(fill);

                g2.setStroke(new BasicStroke(2.2f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                g2.setColor(snapshot != null && snapshot.running()
                        ? ThemeSupport.ACCENT_VIOLET
                        : ThemeSupport.withAlpha(ThemeSupport.ACCENT_VIOLET, 170));
                g2.draw(line);
            }

            // Live playhead dot
            if (snapshot != null) {
                double phase = cfg.shape().isOneShotRamp()
                        ? Math.min(1.0, Math.max(0.0, snapshot.phase()))
                        : (snapshot.phase() - Math.floor(snapshot.phase()));
                int dotX = padLeft + (int) Math.round(phase * pw);
                int dotY = mapY(snapshot.normalizedPos(), padTop, ph);
                Color dotColor = snapshot.holding()
                        ? ThemeSupport.ACCENT_AMBER
                        : ThemeSupport.creativityColor(snapshot.normalizedPos());

                g2.setStroke(new BasicStroke(1f));
                g2.setColor(ThemeSupport.withAlpha(dotColor, 70));
                g2.drawLine(dotX, padTop, dotX, padTop + ph);

                g2.setColor(ThemeSupport.withAlpha(dotColor, 85));
                g2.fillOval(dotX - 8, dotY - 8, 16, 16);
                g2.setColor(dotColor);
                g2.fillOval(dotX - 4, dotY - 4, 8, 8);
                g2.setColor(Color.WHITE);
                g2.fillOval(dotX - 1, dotY - 1, 3, 3);
            }

            // Top status badge + live knob readout
            String modeBadge = snapshot != null && snapshot.transitioning()
                    ? "MORPHING"
                    : (snapshot == null || !snapshot.running()
                            ? "IDLE"
                            : (snapshot.holding() ? "HOLDING" : "GLIDING"));
            Color badgeColor = snapshot != null && snapshot.transitioning()
                    ? ThemeSupport.ACCENT_TEAL
                    : (snapshot == null || !snapshot.running()
                            ? ThemeSupport.TEXT_MUTED
                            : (snapshot.holding() ? ThemeSupport.ACCENT_AMBER : ThemeSupport.ACCENT_VIOLET));

            g2.setFont(getFont().deriveFont(Font.BOLD, 10.5f));
            g2.setColor(badgeColor);
            g2.drawString("● " + modeBadge, 10, 15);

            String readout = formatReadout(snapshot);
            g2.setColor(ThemeSupport.TEXT_PRIMARY);
            int infoW = g2.getFontMetrics().stringWidth(readout);
            g2.drawString(readout, Math.max(88, w - infoW - 12), 15);
        } finally {
            g2.dispose();
        }
    }

    private static void drawGuide(
            Graphics2D g2, int padLeft, int pw, int y, String label, Color color, BasicStroke dashed) {
        g2.setStroke(dashed);
        g2.setColor(ThemeSupport.withAlpha(color, 75));
        g2.drawLine(padLeft, y, padLeft + pw, y);
        g2.setColor(ThemeSupport.TEXT_MUTED);
        g2.drawString(label, 8, y + 4);
    }

    private static String shortAxis(MrtProfile profile, String fallback) {
        String s = profile == null ? fallback : profile.shortLabel();
        return s.length() > 7 ? s.substring(0, 7) : s;
    }

    private static String formatReadout(KnobGlideSnapshot snap) {
        if (snap == null || snap.currentKnobs().isEmpty()) {
            return "--";
        }
        Map<MrtKnob, Double> k = snap.currentKnobs();
        double temp = k.getOrDefault(MrtKnob.TEMPERATURE, 1.0);
        int topK = (int) Math.round(k.getOrDefault(MrtKnob.TOP_K, 30.0));
        double coh = k.getOrDefault(MrtKnob.COHERENCE, 1.0);
        double gain = k.getOrDefault(MrtKnob.INPUT_GAIN_DB, 0.0);
        String gainStr = (gain > 0.05 ? "+" : "") + String.format(Locale.ROOT, "%.1fdB", gain);
        return String.format(Locale.ROOT, "T %.2f • K %d • Coh %.2f • %s", temp, topK, coh, gainStr);
    }

    private static int mapY(double normalized, int padTop, int plotHeight) {
        double clamped = Math.max(0.0, Math.min(1.0, normalized));
        return padTop + (int) Math.round((1.0 - clamped) * plotHeight);
    }
}
