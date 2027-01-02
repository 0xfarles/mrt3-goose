package com.mrt3.guide;

import java.util.Arrays;
import java.util.Objects;

/** Compile the two endpoints off the audio thread. The resulting path has no RNG. */
public final class GroovePath {
    /** A fixed route in A→B order. Reversing traces exactly the same intermediate grooves. */
    public enum Mode {
        STAGGERED("Staggered", "Move individual hits in stages. Offbeats tend to change early."),
        CROSSFADE("Crossfade", "Fade all changing hits together across the whole move."),
        HATS_FIRST("Hats first", "A → B changes hats, then snare, then kick. To A reverses the order."),
        SNARE_FIRST("Snare first", "A → B changes snare, then hats, then kick. To A reverses the order."),
        KICK_FIRST("Kick first", "A → B changes kick, then snare, then hats. To A reverses the order."),
        STRIP_BACK("Strip back", "Keep the shared hits in the middle, then introduce the new ones.");

        private final String label;
        public final String hint;
        Mode(String label, String hint) { this.label = label; this.hint = hint; }
        @Override public String toString() { return label; }

        // Overlap three half-length moves by a quarter of the path each. The whole kit
        // keeps a single swung clock so coincident attacks stay together.
        private double progress(int lane, double t) {
            int order = switch (this) {
                case HATS_FIRST -> lane;
                case SNARE_FIRST -> lane == 2 ? 2 : 1 - lane;
                case KICK_FIRST -> 2 - lane;
                default -> -1;
            };
            return order < 0 ? t : GuideMixer.ease(2 * t - .5 * order);
        }
    }

    public record Pattern(String hats, String snare, String kick, double swing) {
        public Pattern {
            for (var row : new String[]{hats, snare, kick}) {
                if (row == null || !row.matches("[Xx.]{16}")) {
                    throw new IllegalArgumentException("Expected 16 sixteenths per voice");
                }
            }
            if (!(swing >= .5 && swing <= 2.0 / 3)) throw new IllegalArgumentException("Invalid swing");
        }

        public String row(int voice) {
            return switch (voice) {
                case 0 -> hats;
                case 1 -> snare;
                case 2 -> kick;
                default -> throw new IllegalArgumentException("Unknown voice");
            };
        }
    }

    public static final Pattern TIGHT = new Pattern("X.x.X.x.X.x.X.x.", "....X.......X...", "X.....x.X.....x.", .50);
    public static final Pattern HALF = new Pattern("X.x...x.X.x...x.", "........X......x", "X....x.....X....", .63);
    public static final Pattern BROKEN = new Pattern("X..x..X...x..x..", "....X..x....X...", "X..x......X..x..", .56);
    public static final Pattern PULSE = new Pattern("X...x...X...x...", "................", "................", .5);
    private final double[][] start = new double[3][16];
    private final double[][] end = new double[3][16];
    private final double[][] center = new double[3][16];
    private final double swingA;
    private final double swingB;
    private final Mode mode;

    public GroovePath(Pattern a, Pattern b) {
        this(a, b, Mode.STAGGERED);
    }

    public GroovePath(Pattern a, Pattern b, Mode mode) {
        this.mode = Objects.requireNonNull(mode);
        swingA = a.swing;
        swingB = b.swing;
        for (int lane = 0; lane < 3; lane++) {
            compile(a.row(lane), start[lane]);
            compile(b.row(lane), end[lane]);
            if (mode != Mode.STAGGERED) continue;
            Arrays.fill(center[lane], 0.5);
            // Spread substitutions across the journey. Swap offbeats first, kick anchors last.
            // The two lists use the same ranks so a replacement comes up as its partner leaves.
            stagger(lane, start[lane], end[lane]);
            stagger(lane, end[lane], start[lane]);
        }
    }

    private static void compile(String row, double[] out) {
        if (row.equals("................")) return;
        for (var hit : new AccentScore(120, .5, row).hits()) {
            out[hit.tick() / (AccentScore.PPQ / 4)] = Math.pow(hit.velocity() / 104.0, 2);
        }
    }

    private void stagger(int lane, double[] from, double[] to) {
        int n = 0;
        for (int i = 0; i < 16; i++) if (from[i] > 0 && to[i] == 0) n++;
        int rank = 0;
        for (int i : new int[]{15, 7, 3, 11, 5, 13, 1, 9, 14, 6, 10, 2, 12, 4, 8, 0}) {
            if (from[i] > 0 && to[i] == 0) {
                double progress = (++rank) / (n + 1.0);
                center[lane][i] = .16 + .52 * progress + .08 * lane;
            }
        }
    }

    public double swing(double position) {
        return swingA + (swingB - swingA) * position;
    }

    private static double thin(double gain, double density, int step) {
        // Thin light attacks before accents. Each endpoint is independent of its partner.
        double threshold = (gain == 1 ? 0.0 : .5) + (Integer.reverse(step) >>> 28) * .02;
        return gain * GuideMixer.ease((density - threshold) / .2);
    }

    /** Shared steps produce a single attack. Common accents stay put even when stripping back. */
    public double gain(int lane, int step, double position, double density) {
        double a = start[lane][step], b = end[lane][step];
        if (a == 0 && b == 0) return 0;
        double t = mode.progress(lane, position);
        if (t <= 0) return thin(a, density, step);
        if (t >= 1) return thin(b, density, step);
        if (a > 0 && b > 0) {
            double from = thin(a, density, step);
            return from + (thin(b, density, step) - from) * t;
        }
        if (mode == Mode.STAGGERED) {
            t = GuideMixer.ease((t - center[lane][step] + .15) / .30);
        } else if (mode == Mode.STRIP_BACK) {
            t = GuideMixer.ease(2 * t - (a > 0 ? 0 : 1));
        }
        if (a > 0) return t >= 1 ? 0 : thin(a, density, step) * Math.cos(t * Math.PI / 2);
        return thin(b, density, step) * Math.sin(t * Math.PI / 2);
    }
}
