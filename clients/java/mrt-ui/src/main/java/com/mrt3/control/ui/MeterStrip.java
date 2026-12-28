package com.mrt3.control.ui;

import java.awt.Color;
import java.awt.Dimension;
import java.awt.Font;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;

import javax.swing.JComponent;

import com.mrt3.control.model.MrtTelemetry;

/**
 * Dual stereo horizontal peak meter (Guitar IN and Band OUT) with ballistic
 * peak-hold ticks and green/amber/red clip zones.
 */
public final class MeterStrip extends JComponent {

    private static final long serialVersionUID = 1L;

    private double inL;
    private double inR;
    private double outL;
    private double outR;
    private double holdIn;
    private double holdOut;

    public MeterStrip() {
        setPreferredSize(new Dimension(260, 26));
        setMinimumSize(new Dimension(180, 24));
        setOpaque(false);
    }

    public void setTelemetry(MrtTelemetry tel) {
        if (tel == null) {
            inL = inR = outL = outR = 0.0;
            holdIn *= 0.85;
            holdOut *= 0.85;
        } else {
            inL = clamp01(tel.modelInPeakL());
            inR = clamp01(tel.modelInPeakR());
            outL = clamp01(tel.outPeakL());
            outR = clamp01(tel.outPeakR());
            holdIn = Math.max(Math.max(inL, inR), holdIn * 0.90);
            holdOut = Math.max(Math.max(outL, outR), holdOut * 0.90);
        }
        repaint();
    }

    @Override
    protected void paintComponent(Graphics g) {
        Graphics2D g2 = (Graphics2D) g.create();
        try {
            g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            int w = getWidth();
            int h = getHeight();
            int half = Math.max(80, (w - 14) / 2);

            g2.setFont(getFont().deriveFont(Font.BOLD, 10f));
            drawChannelPair(g2, 0, 0, half, h, "IN", inL, inR, holdIn);
            drawChannelPair(g2, half + 14, 0, w - (half + 14), h, "OUT", outL, outR, holdOut);
        } finally {
            g2.dispose();
        }
    }

    private void drawChannelPair(Graphics2D g2, int x, int y, int w, int h,
            String label, double l, double r, double hold) {
        int labelW = 28;
        g2.setColor(ThemeSupport.TEXT_MUTED);
        g2.drawString(label, x, y + h / 2 + 4);

        int bx = x + labelW;
        int bw = Math.max(20, w - labelW);
        int barH = Math.max(4, (h - 9) / 2);
        int y1 = y + 3;
        int y2 = y1 + barH + 3;

        drawBar(g2, bx, y1, bw, barH, l, hold);
        drawBar(g2, bx, y2, bw, barH, r, hold);
    }

    private void drawBar(Graphics2D g2, int x, int y, int w, int h, double val, double hold) {
        g2.setColor(ThemeSupport.BG_APP);
        g2.fillRoundRect(x, y, w, h, 3, 3);

        int filled = (int) Math.round(w * val);
        if (filled > 0) {
            int gEnd = Math.min(filled, (int) (w * 0.72));
            if (gEnd > 0) {
                g2.setColor(ThemeSupport.STATUS_GREEN);
                g2.fillRoundRect(x, y, gEnd, h, 3, 3);
            }
            if (filled > (int) (w * 0.72)) {
                int aStart = (int) (w * 0.72);
                int aEnd = Math.min(filled, (int) (w * 0.92));
                g2.setColor(ThemeSupport.ACCENT_AMBER);
                g2.fillRect(x + aStart, y, Math.max(1, aEnd - aStart), h);
            }
            if (filled > (int) (w * 0.92)) {
                int rStart = (int) (w * 0.92);
                g2.setColor(ThemeSupport.STATUS_RED);
                g2.fillRect(x + rStart, y, Math.max(1, filled - rStart), h);
            }
        }

        if (hold > 0.04) {
            int hx = x + Math.min(w - 2, (int) Math.round(w * hold));
            g2.setColor(hold > 0.92 ? ThemeSupport.STATUS_RED : Color.WHITE);
            g2.fillRect(hx, y, 2, h);
        }
    }

    private static double clamp01(double v) {
        return Double.isFinite(v) ? Math.max(0.0, Math.min(1.0, v)) : 0.0;
    }
}
