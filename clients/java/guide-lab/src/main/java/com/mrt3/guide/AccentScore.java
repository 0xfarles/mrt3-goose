package com.mrt3.guide;

import org.jfugue.midi.MidiParserListener;
import org.jfugue.pattern.Pattern;
import org.jfugue.rhythm.Rhythm;
import org.staccato.StaccatoParser;

import javax.sound.midi.*;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** One bar of sixteenth-note cells. X = accent, x = light, . = rest.
 * The lick is shared by two independent voices. One quarter = 960 ticks.
 */
public record AccentScore(int bpm, double swing, String motif) {
    public static final int PPQ = 960;
    public static final int BAR = 4 * PPQ;
    public static final int BARS = 8;
    public static final String DEFAULT = "X..x..X...x..x..";
    public enum Lane { PAD, HATS, KEYS, REPLY }

    public AccentScore {
        if (bpm < 60 || bpm > 180) throw new IllegalArgumentException("BPM must be 60–180");
        if (!(swing >= 0.5 && swing <= 2.0 / 3)) throw new IllegalArgumentException("Invalid swing");
        if (!motif.matches("[xX.]{16}") || motif.equals("................")) {
            throw new IllegalArgumentException("Expected 16 cells with at least one x or X");
        }
    }

    /** JFugue's Staccato parser works headlessly. No Player, sequencer or MIDI device. */
    private static Sequence parse(Pattern pattern) {
        var parser = new StaccatoParser();
        var listener = new MidiParserListener();
        parser.addParserListener(listener);
        parser.parse(pattern);
        return listener.getSequence();
    }

    public record Hit(int tick, int velocity) {}

    public List<Hit> hits() {
        var kit = Map.of('X', "[Closed_Hi_Hat]sa104", 'x', "[Closed_Hi_Hat]sa68", '.', "Rs");
        var seq = parse(new Rhythm(kit).addLayer(motif).getPattern());
        List<Hit> result = new ArrayList<>();
        for (Track track : seq.getTracks()) {
            for (int i = 0; i < track.size(); i++) {
                MidiEvent e = track.get(i);
                if (e.getMessage() instanceof ShortMessage s && s.getCommand() == ShortMessage.NOTE_ON
                        && s.getData2() > 0 && s.getChannel() == 9 && s.getData1() == 42) {
                    result.add(new Hit(Math.toIntExact(e.getTick() * PPQ / seq.getResolution()), s.getData2()));
                }
            }
        }
        if (result.size() != motif.chars().filter(c -> c != '.').count()) {
            throw new IllegalStateException("JFugue returned an unexpected number of hits");
        }
        return List.copyOf(result);
    }

    /** Move the eighth-note offbeat and stretch the two halves proportionally.
     * Every quarter still begins at its original tick. */
    public int warp(int tick) {
        int beat = tick / PPQ;
        double u = (tick % PPQ) / (double) PPQ;
        double offset = u < .5 ? 2 * u * swing : swing + (2 * u - 1) * (1 - swing);
        return beat * PPQ + (int) Math.round(offset * PPQ);
    }

    static void note(Track t, int channel, int pitch, int velocity, long tick, int length)
            throws InvalidMidiDataException {
        t.add(new MidiEvent(new ShortMessage(ShortMessage.NOTE_ON, channel, pitch, velocity), tick));
        t.add(new MidiEvent(new ShortMessage(ShortMessage.NOTE_OFF, channel, pitch, 0), tick + length));
    }

    /** At 120 BPM each voice gets ten seconds, including two seconds of release. */
    static Sequence kit() throws InvalidMidiDataException {
        Sequence seq = new Sequence(Sequence.PPQ, PPQ);
        Track track = seq.createTrack();
        track.add(new MidiEvent(new MetaMessage(0x51, new byte[]{7, (byte) 161, 32}, 3), 0));
        track.add(new MidiEvent(new ShortMessage(ShortMessage.PROGRAM_CHANGE, 0, 89, 0), 0));
        int[][] notes = {{57, 60, 64}, {45, 55}, {50, 54}, {42}, {38}, {36}};
        for (int i = 0; i < notes.length; i++) {
            for (int pitch : notes[i]) {
                note(track, i < 3 ? 0 : 9, pitch, i < 3 ? 72 : 104,
                        (long) i * 20 * PPQ, i < 3 ? 16 * PPQ : PPQ / 2);
            }
        }
        track.add(new MidiEvent(new MetaMessage(0x2f, new byte[0], 0), 120L * PPQ));
        return seq;
    }

    /** Render two passes so even the first exported bar has settled instruments and tails.
     * Only the second pass is used for playback. All lanes share the same end marker. */
    public Sequence sequence(Lane lane) throws InvalidMidiDataException {
        Sequence seq = new Sequence(Sequence.PPQ, PPQ);
        Track t = seq.createTrack();
        int tempo = (int) Math.round(60_000_000.0 / bpm);
        byte[] mpq = {(byte)(tempo >>> 16), (byte)(tempo >>> 8), (byte)tempo};
        t.add(new MidiEvent(new MetaMessage(0x51, mpq, 3), 0));
        int channel = lane == Lane.HATS ? 9 : lane == Lane.PAD ? 0 : 1;
        int program = lane == Lane.HATS ? 0 : lane == Lane.PAD ? 89 : 4;
        t.add(new MidiEvent(new ShortMessage(ShortMessage.PROGRAM_CHANGE, channel, program, 0), 0));
        int bars = 2 * BARS;
        if (lane == Lane.PAD) {
            // A3, C4 and E4 ring through both chords. A2/G3 and D3/F#3 alternate.
            for (int n : new int[]{57, 60, 64}) note(t, channel, n, 65, 0, bars * BAR);
            for (int b = 0; b < bars; b += 2) {
                for (int n : b % 4 == 0 ? new int[]{45, 55} : new int[]{50, 54}) {
                    note(t, channel, n, 78, b * BAR, 2 * BAR);
                }
            }
        } else {
            List<Hit> pattern = hits();
            for (int b = 0; b < bars; b++) {
                for (Hit hit : pattern) {
                    // The control rotates the exact same accents one eighth later.
                    int tick = (hit.tick() + (lane == Lane.REPLY ? PPQ / 2 : 0)) % BAR;
                    int start = warp(tick);
                    int length = Math.min(150, warp(tick + PPQ / 4) - start - 1);
                    if (lane == Lane.HATS) {
                        note(t, 9, 42, hit.velocity(), b * BAR + start, length);
                    } else {
                        for (int n : b % 4 < 2 ? new int[]{60, 67} : new int[]{60, 66}) {
                            note(t, 1, n, hit.velocity(), b * BAR + start, length);
                        }
                    }
                }
            }
        }
        t.add(new MidiEvent(new MetaMessage(0x2f, new byte[0], 0), bars * BAR));
        return seq;
    }
}
