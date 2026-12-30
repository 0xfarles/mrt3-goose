package com.mrt3.control.ui;

import java.awt.Color;
import java.awt.Font;

import javax.swing.BorderFactory;
import javax.swing.JPanel;
import javax.swing.UIManager;
import javax.swing.border.Border;

import com.formdev.flatlaf.FlatDarkLaf;

/**
 * Cohesive studio-dark palette &amp; typography helpers for {@code mrt-ui}.
 *
 * <p>When embedded inside a host Swing application (e.g. JamHunter or
 * {@code javabot-cp}), {@link #installStandaloneTheme()} is NOT called so the
 * host retains full control of its Look and Feel.
 */
public final class ThemeSupport {

    public static final Color BG_APP = new Color(0x18, 0x1B, 0x22);
    public static final Color BG_CARD = new Color(0x21, 0x25, 0x30);
    public static final Color BG_ELEVATED = new Color(0x2A, 0x30, 0x3E);
    public static final Color BORDER_SUBTLE = new Color(0x36, 0x3E, 0x50);
    public static final Color TEXT_PRIMARY = new Color(0xEB, 0xEF, 0xF7);
    public static final Color TEXT_MUTED = new Color(0x97, 0xA3, 0xBA);

    public static final Color ACCENT_BLUE = new Color(0x4E, 0xA1, 0xF3);
    public static final Color ACCENT_TEAL = new Color(0x2D, 0xD4, 0xBF);
    public static final Color ACCENT_VIOLET = new Color(0xA7, 0x8B, 0xFA);
    public static final Color ACCENT_AMBER = new Color(0xF5, 0x9E, 0x0B);
    public static final Color ACCENT_CORAL = new Color(0xF4, 0x3F, 0x5E);
    public static final Color STATUS_GREEN = new Color(0x22, 0xC5, 0x5E);
    public static final Color STATUS_RED = new Color(0xEF, 0x44, 0x44);

    private ThemeSupport() {
    }

    /** Installs FlatDarkLaf for the standalone desktop launcher. */
    public static void installStandaloneTheme() {
        System.setProperty("apple.laf.useScreenMenuBar", "true");
        System.setProperty("apple.awt.application.appearance", "NSAppearanceNameDarkAqua");
        FlatDarkLaf.setup();
        UIManager.put("Component.arc", 8);
        UIManager.put("Button.arc", 8);
        UIManager.put("TextComponent.arc", 8);
        UIManager.put("Panel.background", BG_APP);
        UIManager.put("ScrollPane.background", BG_APP);
    }

    /** Maps normalized energy {@code [0, 1]} to a glanceable studio color gradient. */
    public static Color energyColor(double energy) {
        double e = Math.max(0.0, Math.min(1.0, energy));
        if (e < 0.35) {
            return lerp(ACCENT_BLUE, ACCENT_TEAL, e / 0.35);
        }
        if (e < 0.72) {
            return lerp(ACCENT_TEAL, ACCENT_AMBER, (e - 0.35) / 0.37);
        }
        return lerp(ACCENT_AMBER, ACCENT_CORAL, (e - 0.72) / 0.28);
    }

    /** Maps normalized creativity-morph position {@code [0, 1]} to a cool-to-cosmic palette. */
    public static Color creativityColor(double pos) {
        double p = Math.max(0.0, Math.min(1.0, pos));
        if (p < 0.45) {
            return lerp(ACCENT_BLUE, ACCENT_VIOLET, p / 0.45);
        }
        if (p < 0.80) {
            return lerp(ACCENT_VIOLET, ACCENT_AMBER, (p - 0.45) / 0.35);
        }
        return lerp(ACCENT_AMBER, ACCENT_CORAL, (p - 0.80) / 0.20);
    }

    public static Color lerp(Color a, Color b, double t) {
        double k = Math.max(0.0, Math.min(1.0, t));
        int r = (int) Math.round(a.getRed() + (b.getRed() - a.getRed()) * k);
        int g = (int) Math.round(a.getGreen() + (b.getGreen() - a.getGreen()) * k);
        int bl = (int) Math.round(a.getBlue() + (b.getBlue() - a.getBlue()) * k);
        return new Color(r, g, bl);
    }

    public static Color withAlpha(Color c, int alpha) {
        return new Color(c.getRed(), c.getGreen(), c.getBlue(), Math.max(0, Math.min(255, alpha)));
    }

    public static Font sectionTitleFont(JPanel host) {
        Font base = host.getFont();
        return base.deriveFont(Font.BOLD, Math.max(11f, base.getSize2D() - 0.5f));
    }

    public static Border cardBorder() {
        return BorderFactory.createCompoundBorder(
                BorderFactory.createLineBorder(BORDER_SUBTLE, 1, true),
                BorderFactory.createEmptyBorder(10, 12, 10, 12));
    }
}
