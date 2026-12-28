package com.mrt3.control.ui;

import java.awt.Color;
import java.awt.Dimension;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;

import javax.swing.JComponent;

/**
 * High-contrast status LED with subtle outer halo for bridge / Hello A2A state.
 */
public final class StatusLight extends JComponent {

    private static final long serialVersionUID = 1L;

    public enum State {
        DOWN(ThemeSupport.STATUS_RED),
        WAITING(ThemeSupport.ACCENT_AMBER),
        LOADING(ThemeSupport.ACCENT_BLUE),
        READY(ThemeSupport.STATUS_GREEN);

        final Color color;

        State(Color color) {
            this.color = color;
        }
    }

    private static final int DIAMETER = 12;
    private State state = State.DOWN;

    public StatusLight() {
        Dimension d = new Dimension(DIAMETER + 8, DIAMETER + 8);
        setPreferredSize(d);
        setMinimumSize(d);
        setMaximumSize(d);
        setOpaque(false);
    }

    public State state() {
        return state;
    }

    public void setState(State next) {
        if (next != null && this.state != next) {
            this.state = next;
            repaint();
        }
    }

    @Override
    protected void paintComponent(Graphics g) {
        Graphics2D g2 = (Graphics2D) g.create();
        try {
            g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
            int cx = (getWidth() - DIAMETER) / 2;
            int cy = (getHeight() - DIAMETER) / 2;
            g2.setColor(ThemeSupport.withAlpha(state.color, 65));
            g2.fillOval(cx - 3, cy - 3, DIAMETER + 6, DIAMETER + 6);
            g2.setColor(state.color);
            g2.fillOval(cx, cy, DIAMETER, DIAMETER);
            g2.setColor(state.color.brighter());
            g2.fillOval(cx + 3, cy + 2, 3, 3);
        } finally {
            g2.dispose();
        }
    }
}
