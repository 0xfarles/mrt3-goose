package com.mrt3.guide;

/** One editable bar per preset. Columns within each beat are sixteenths. */
public enum GroovePreset {
    TIGHT("Tight", GroovePath.TIGHT),
    HALF("Half-time", GroovePath.HALF),
    BROKEN("Broken", GroovePath.BROKEN),
    PULSE("Pulse", GroovePath.PULSE),
    PAD("Pad only", .50,
            ".... .... .... ....",
            ".... .... .... ....",
            ".... .... .... ...."),
    STRAIGHT_HATS("Straight hats", .50,
            "X.x. X.x. X.x. X.x.",
            ".... .... .... ....",
            ".... .... .... ...."),
    SWUNG_HATS("Swung hats", .63,
            "X.x. X.x. X.x. X.x.",
            ".... .... .... ....",
            ".... .... .... ...."),
    OFFBEATS("Offbeat hats", .50,
            "..X. ..x. ..X. ..x.",
            ".... .... .... ....",
            ".... .... .... ...."),
    FOUR("Four on the floor", .50,
            "..X. ..X. ..X. ..X.",
            ".... X... .... X...",
            "X... X... X... X..."),
    SPARSE_HALF("Sparse half-time", .50,
            "X... x... X... x...",
            ".... .... X... ....",
            "X... .... .... ..x."),
    SHUFFLE("Backbeat shuffle", .66,
            "X.x. X.x. X.x. X.x.",
            ".... X... .... X...",
            "X... ..x. X... ..x."),
    GHOST("Ghost notes", .54,
            "X.x. X.x. X.x. X.x.",
            "...x X..x ..x. X..x",
            "X... ..x. X... ..x."),
    SIXTEENTHS("Sixteenths", .50,
            "Xxxx Xxxx Xxxx Xxxx",
            ".... X... .... X...",
            "X... ...x X.x. ...."),
    THREE_THREE_TWO("3 + 3 + 2", .50,
            "X.x. x.X. x.x. X.x.",
            ".... x... ..x. X...",
            "X... ..X. .... X..."),
    PICKUPS("Kick pickups", .56,
            "X... x.x. X... x.x.",
            ".... X... .... X...",
            "X..x .... ..X. ...x"),
    STOP_TIME("Stop-time", .50,
            "X... .... .... ...x",
            "X... .... .... ....",
            "X... .... .... ....");

    private final String label;
    private final GroovePath.Pattern pattern;

    GroovePreset(String label, GroovePath.Pattern pattern) {
        this.label = label;
        this.pattern = pattern;
    }

    GroovePreset(String label, double swing, String hats, String snare, String kick) {
        this(label, new GroovePath.Pattern(hats.replace(" ", ""), snare.replace(" ", ""),
                kick.replace(" ", ""), swing));
    }

    public GroovePath.Pattern pattern() { return pattern; }
    @Override public String toString() { return label; }
}
