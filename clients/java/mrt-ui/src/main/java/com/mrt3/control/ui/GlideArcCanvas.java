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
import java.util.List;

import javax.swing.JComponent;

import com.mrt3.control.glide.GlideConfig;
import com.mrt3.control.glide.GlideSnapshot;
import com.mrt3.control.glide.LfoShape;
import com.mrt3.control.preset.LadderRung;
import com.mrt3.control.preset.PresetLadder;

/**
 * Custom-painted dark oscilloscope card visualizing the active LFO / Type-II
 * Glide trajectory, dynamic rung thresholds, bounds, and glowing playhead.
 */
public final class GlideArcCanvas extends JComponent {

    private static final long serialVersionUID = 1L;

    private GlideSnapshot snapshot;
    private PresetLadder ladder;

    public GlideArcCanvas() {
        setPreferredSize(new Dimension(360, 128));
        setMinimumSize(new Dimension(240, 108));
        setOpaque(false);
    }

    public void update(GlideSnapshot snapshot, PresetLadder ladder) {
        this.snapshot = snapshot;
        this.ladder = ladder;
        repaint();
    }

    @Override
    protected void paintComponent(Graphics g) {
        Graphics2D g2 = (Graphics2D) g.create();
        try {
            g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            int w = getWidth();
            int h = getHeight();

            // Dark inset oscilloscope background
            g2.setColor(ThemeSupport.BG_APP);
            g2.fillRoundRect(0, 0, w - 1, h - 1, 10, 10);
            g2.setColor(ThemeSupport.BORDER_SUBTLE);
            g2.drawRoundRect(0, 0, w - 1, h - 1, 10, 10);

            int padLeft = 52;
            int padRight = 14;
            int padTop = 24;
            int padBottom = 14;
            int pw = Math.max(40, w - padLeft - padRight);
            int ph = Math.max(40, h - padTop - padBottom);

            GlideConfig cfg = snapshot == null ? GlideConfig.DEFAULT : snapshot.config();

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

            // Horizontal rung guides
            g2.setFont(getFont().deriveFont(Font.PLAIN, 10f));
            BasicStroke dashed = new BasicStroke(1f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_BEVEL,
                    0f, new float[] {3f, 4f}, 0f);
            List<LadderRung> rungs = ladder == null ? List.of() : ladder.rungs();
            for (LadderRung rung : rungs) {
                int ry = mapY(rung.energy(), padTop, ph);
                g2.setStroke(dashed);
                g2.setColor(ThemeSupport.withAlpha(ThemeSupport.energyColor(rung.energy()), 75));
                g2.drawLine(padLeft, ry, padLeft + pw, ry);
                g2.setColor(ThemeSupport.TEXT_MUTED);
                String lbl = rung.label().length() > 7 ? rung.label().substring(0, 7) : rung.label();
                g2.drawString(lbl, 8, ry + 4);
            }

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

                g2.setPaint(new GradientPaint(0, padTop, ThemeSupport.withAlpha(ThemeSupport.ACCENT_TEAL, 55),
                        0, padTop + ph, ThemeSupport.withAlpha(ThemeSupport.ACCENT_BLUE, 5)));
                g2.fill(fill);

                g2.setStroke(new BasicStroke(2.2f, BasicStroke.CAP_ROUND, BasicStroke.JOIN_ROUND));
                g2.setColor(snapshot != null && snapshot.running()
                        ? ThemeSupport.ACCENT_TEAL
                        : ThemeSupport.withAlpha(ThemeSupport.ACCENT_BLUE, 180));
                g2.draw(line);
            }

            // Live playhead dot (uses accumulated phase matching per-cycle previewCurve)
            if (snapshot != null) {
                double phase = cfg.shape().isOneShotRamp()
                        ? Math.min(1.0, Math.max(0.0, snapshot.phase()))
                        : (snapshot.phase() - Math.floor(snapshot.phase()));
                int dotX = padLeft + (int) Math.round(phase * pw);
                int dotY = mapY(snapshot.normalizedPos(), padTop, ph);
                Color dotColor = snapshot.holding()
                        ? ThemeSupport.ACCENT_AMBER
                        : ThemeSupport.energyColor(snapshot.normalizedPos());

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

            // Top status badge
            String modeBadge = snapshot != null && snapshot.transitioning()
                    ? "MORPHING"
                    : (snapshot == null || !snapshot.running()
                            ? "IDLE"
                            : (snapshot.holding() ? "HOLDING" : "GLIDING"));
            Color badgeColor = snapshot != null && snapshot.transitioning()
                    ? ThemeSupport.ACCENT_TEAL
                    : (snapshot == null || !snapshot.running()
                            ? ThemeSupport.TEXT_MUTED
                            : (snapshot.holding() ? ThemeSupport.ACCENT_AMBER : ThemeSupport.STATUS_GREEN));
            String stepInfo = snapshot == null || snapshot.totalSteps() == 0
                    ? "No steps loaded"
                    : String.format("Step %d/%d • %s",
                            snapshot.activeStepIndex() + 1, snapshot.totalSteps(), snapshot.activeRungLabel());

            g2.setFont(getFont().deriveFont(Font.BOLD, 10.5f));
            g2.setColor(badgeColor);
            g2.drawString("● " + modeBadge, 10, 15);
            g2.setColor(ThemeSupport.TEXT_PRIMARY);
            int infoW = g2.getFontMetrics().stringWidth(stepInfo);
            g2.drawString(stepInfo, Math.max(90, w - infoW - 12), 15);
        } finally {
            g2.dispose();
        }
    }

    private static int mapY(double normalized, int padTop, int plotHeight) {
        double clamped = Math.max(0.0, Math.min(1.0, normalized));
        return padTop + (int) Math.round((1.0 - clamped) * plotHeight);
    }
}
