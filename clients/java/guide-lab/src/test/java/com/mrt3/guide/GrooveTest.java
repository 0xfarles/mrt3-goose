package com.mrt3.guide;

import org.junit.jupiter.api.Test;

import javax.swing.*;
import java.awt.*;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.function.Predicate;

import static org.junit.jupiter.api.Assertions.*;

class GrooveTest {
    private static final int RATE = 48000;
    private static final int BAR = RATE * 2;
    private static final String EMPTY = "................";

    @Test void slowWalkMatchesTheAnalyticArrivalInBothDirections() {
        for (double sign : new double[]{-1, 1}) {
            var clock = new TempoClock(120);
            clock.walk(120 + sign, 64);
            double slope = sign / 256;
            double seconds = 60 * Math.log((120 + sign) / 120) / slope;
            int first = (int) Math.ceil(seconds * RATE);
            for (int i = 0; i < first - 1; i++) clock.tick();
            assertTrue(clock.beat() < 256);
            assertNotEquals(clock.target(), clock.bpm());
            clock.tick();
            assertEquals(clock.target(), clock.bpm());
            assertEquals(256, clock.beat(), 0.00005);
            for (int i = 0; i < RATE; i++) clock.tick();
            assertEquals(120 + sign, clock.bpm());
        }
    }

    @Test void retargetAndHoldPreserveFractionalBpmAndBeat() {
        var clock = new TempoClock(98.5);
        clock.walk(102, 16);
        for (int i = 0; i < RATE; i++) clock.tick();
        double before = clock.bpm(), phase = clock.beat();
        assertEquals(98.5 + phase / 64, before, 1e-10);
        clock.walk(94, 8);
        assertEquals(before, clock.bpm());
        assertEquals(phase, clock.beat());
        for (int i = 0; i < RATE; i++) clock.tick();
        assertTrue(clock.bpm() < before);
        clock.hold();
        double held = clock.bpm();
        for (int i = 0; i < RATE; i++) clock.tick();
        assertEquals(held, clock.bpm());
        assertThrows(IllegalArgumentException.class, () -> clock.walk(Double.NaN, 4));
        assertThrows(IllegalArgumentException.class, () -> clock.walk(80, 0));
    }

    @Test void pathHasExactEndpointsAndKeepsTheSharedKick() {
        var a = GroovePath.TIGHT;
        var b = GroovePath.HALF;
        var route = new GroovePath(a, b);
        for (int lane = 0; lane < 3; lane++) {
            for (int i = 0; i < 16; i++) {
                assertEquals(a.row(lane).charAt(i) != '.', route.gain(lane, i, 0, 1) > 0);
                assertEquals(b.row(lane).charAt(i) != '.', route.gain(lane, i, 1, 1) > 0);
                assertEquals(0, route.gain(lane, i, .5, 0));
            }
        }
        for (int i = 0; i <= 100; i++) {
            assertEquals(1, route.gain(2, 0, i / 100.0, 1));
        }
        assertEquals(.565, route.swing(.5), 1e-10);
        var silent = new GroovePath.Pattern(EMPTY, EMPTY, EMPTY, .5);
        assertEquals(0, new GroovePath(silent, silent).gain(1, 4, .25, 1));
    }

    private static GrooveEngine engine() {
        short[][] kit = new short[6][RATE * 8];
        for (int i = 0; i < kit[0].length; i++) kit[0][i] = (short) (i % 200);
        for (int v = 3; v < 6; v++) kit[v][0] = kit[v][1] = (short) (v * 1000);
        return new GrooveEngine(kit, 120);
    }

    @Test void everyPresetPairHasTheSameEndpointsAcrossPathsAndDensities() {
        var presets = GroovePreset.values();
        assertEquals(presets.length, java.util.Arrays.stream(presets).map(GroovePreset::pattern).distinct().count());
        for (var from : presets) {
            var a = new GroovePath(from.pattern(), from.pattern());
            for (var to : presets) {
                var b = new GroovePath(to.pattern(), to.pattern());
                for (var mode : GroovePath.Mode.values()) {
                    var path = new GroovePath(from.pattern(), to.pattern(), mode);
                    for (int lane = 0; lane < 3; lane++) {
                        for (int i = 0; i < 16; i++) {
                            for (double density : new double[]{0, .4, .7, 1}) {
                                assertEquals(a.gain(lane, i, 0, density), path.gain(lane, i, 0, density));
                                assertEquals(b.gain(lane, i, 1, density), path.gain(lane, i, 1, density));
                                double mid = path.gain(lane, i, .5, density);
                                assertTrue(mid >= 0 && mid <= 1);
                            }
                        }
                    }
                }
            }
        }
    }

    @Test void pathsChangeTheOrderAndAmountOfOverlap() {
        var from = new GroovePath.Pattern("XX..............", "XX..............", "XX..............", .5);
        var to = new GroovePath.Pattern("X.X.............", "X.X.............", "X.X.............", .63);
        var blend = new GroovePath(from, to, GroovePath.Mode.CROSSFADE);
        var sparse = new GroovePath(from, to, GroovePath.Mode.STRIP_BACK);
        var leaders = List.of(GroovePath.Mode.HATS_FIRST, GroovePath.Mode.SNARE_FIRST, GroovePath.Mode.KICK_FIRST);
        for (int lane = 0; lane < 3; lane++) {
            var path = new GroovePath(from, to, leaders.get(lane));
            assertEquals(1, path.gain(lane, 2, .5, 1));
            assertEquals(0, path.gain(lane, 1, .5, 1));
            assertEquals(0, path.gain((lane + 1) % 3, 2, .25, 1));
            assertEquals(.565, path.swing(.5), 1e-10);
            assertEquals(1, sparse.gain(lane, 0, .5, 1));
            for (int step : new int[]{1, 2}) {
                assertEquals(0, sparse.gain(lane, step, .5, 1));
                assertEquals(Math.sqrt(.5), blend.gain(lane, step, .5, 1), 1e-10);
            }
        }
    }

    private static byte[] render(GrooveEngine e, int frames, int block) {
        byte[] out = new byte[4 * frames];
        byte[] buf = new byte[4 * block];
        for (int i = 0; i < frames; i += block) {
            int count = Math.min(block, frames - i);
            assertEquals(0, e.fill(buf, count, false));
            System.arraycopy(buf, 0, out, 4 * i, 4 * count);
        }
        return out;
    }

    @Test void travelQueuesOnTheDownbeatThenCanHoldAndReverse() {
        var e = engine();
        render(e, BAR / 2, 256);
        e.travel(1, 4);
        render(e, 1, 1);
        assertTrue(e.queued());
        render(e, BAR / 2 - 1, 256);
        assertEquals(0, e.position());
        assertFalse(e.queued());
        render(e, 2 * BAR, 256);
        assertEquals(.5, e.position(), 1e-10);
        e.hold();
        e.fade(false, 2);
        render(e, 2 * BAR, 256);
        assertEquals(.5, e.position(), 1e-10);
        assertEquals(0, e.intensity());
        e.travel(0, 2);
        render(e, 2 * BAR, 256);
        assertEquals(0, e.position());
        assertEquals(28, e.beat(), 1e-10);
    }

    @Test void audioAndAttacksAreIndependentOfDeviceBlockSize() {
        var a = engine();
        var b = engine();
        for (var e : List.of(a, b)) {
            e.travel(1, 2);
            e.walk(122, 1);
        }
        assertArrayEquals(render(a, BAR * 3, 129), render(b, BAR * 3, 4096));
        assertEquals(122, b.bpm());
        assertEquals(1, b.position());
        var fixed = engine();
        var hats = new GroovePath.Pattern("X.X.X.X.X.X.X.X.", EMPTY, EMPTY, .625);
        fixed.setPath(new GroovePath(hats, hats));
        fixed.setLevels(new GrooveEngine.Levels(0, 1, 1));
        render(fixed, BAR, 256);
        var pcm = ByteBuffer.wrap(render(fixed, BAR, 251)).order(ByteOrder.LITTLE_ENDIAN);
        var hits = new ArrayList<Integer>();
        for (int i = 0; i < BAR; i++) if (pcm.getShort(4 * i) != 0) hits.add(i);
        assertEquals(List.of(0, 15000, 24000, 39000, 48000, 63000, 72000, 87000), hits);
    }

    @Test void hostRenderMatchesStandaloneAndRestartsOnTheDownbeat() {
        var e = engine();
        int frames = BAR * 3;
        var expected = ByteBuffer.wrap(render(e, frames, 512)).order(ByteOrder.LITTLE_ENDIAN);
        e.rewind();
        assertEquals(0, e.beat());
        float[] dry = new float[frames * 2];
        e.renderStereo(dry, frames);
        for (float value : dry) assertEquals(expected.getShort() / 32768f, value);
        assertThrows(IllegalArgumentException.class, () -> e.renderStereo(dry, frames + 1));
        e.walk(127, 4);
        e.travel(1, 4);
        e.renderStereo(dry, BAR);
        double tempo = e.bpm(), amount = e.position();
        e.rewind();
        assertEquals(tempo, e.bpm());
        assertEquals(127, e.targetBpm());
        assertEquals(amount, e.position());
        e.renderStereo(dry, BAR);
        assertTrue(e.bpm() > tempo && e.position() > amount);
    }

    @Test void walkingDoesNotRepitchThePad() {
        var fixed = engine();
        var moving = engine();
        moving.walk(90, 1);
        for (var e : List.of(fixed, moving)) e.setLevels(new GrooveEngine.Levels(1, 0, 1));
        assertArrayEquals(render(fixed, BAR * 4, 256), render(moving, BAR * 4, 256));
        assertTrue(moving.beat() < fixed.beat());
    }

    private static Component find(Container root, Predicate<Component> test) {
        for (Component c : root.getComponents()) {
            if (test.test(c)) return c;
            if (c instanceof Container group) {
                Component result = find(group, test);
                if (result != null) return result;
            }
        }
        return null;
    }

    @Test void editorCanChangeStepsAndDriveTheTransportHeadlessly() throws Exception {
        var e = engine();
        SwingUtilities.invokeAndWait(() -> {
            var panel = new GroovePanel(e);
            var cell = (JButton) find(panel, c -> c instanceof JButton b
                    && "A Hats step 1 · accent".equals(b.getToolTipText()));
            cell.doClick(0);
            assertEquals("A Hats step 1 · rest", cell.getToolTipText());
            ((JSpinner) find(panel, c -> c instanceof JSpinner)).setValue(121.0);
            for (String s : List.of("To B", "Walk")) {
                ((JButton) find(panel, c -> c instanceof JButton b && b.getText().equals(s))).doClick(0);
            }
            render(e, BAR, 256);
            panel.refresh(BAR);
            assertTrue(e.bpm() > 120);
            assertTrue(e.position() > 0);
        });
    }

    @Test void editorCanStripBackToOnlySharedHits() throws Exception {
        var e = engine();
        SwingUtilities.invokeAndWait(() -> {
            var panel = new GroovePanel(e, null);
            for (var choice : java.util.Map.of("A preset", "Straight hats", "B preset", "Offbeat hats",
                    "Interpolation mode", GroovePath.Mode.STRIP_BACK).entrySet()) {
                var combo = (JComboBox<?>) find(panel, c -> c instanceof JComboBox<?>
                        && choice.getKey().equals(c.getAccessibleContext().getAccessibleName()));
                combo.setSelectedItem(choice.getValue());
            }
            e.setPosition(.5);
            e.setLevels(new GrooveEngine.Levels(0, 1, 1));
            render(e, BAR, 512);
            var pcm = ByteBuffer.wrap(render(e, BAR, 512)).order(ByteOrder.LITTLE_ENDIAN);
            for (int beat = 0; beat < 4; beat++) {
                assertEquals(0, pcm.getShort(4 * beat * 24000));
                assertTrue(pcm.getShort(4 * (beat * 24000 + 12000)) > 0);
            }
        });
    }

    @Test void renderStemsAndLanesAlignInSinglePassAndPreserveFloatHeadroom() {
        int frames = BAR;
        var ref = engine();
        var split = engine();
        var lanes = engine();

        float[] refStereo = new float[frames * 2];
        float[] pad = new float[frames * 2];
        float[] drums = new float[frames * 2];
        float[] lPad = new float[frames * 2];
        float[] lHat = new float[frames * 2];
        float[] lSnare = new float[frames * 2];
        float[] lKick = new float[frames * 2];

        ref.renderStereo(refStereo, frames);
        split.renderStems(pad, drums, frames);
        lanes.renderLanes(lPad, lHat, lSnare, lKick, frames);

        // Identical shared clock progression across all three single-pass modes
        assertEquals(ref.beat(), split.beat(), 1e-12);
        assertEquals(ref.beat(), lanes.beat(), 1e-12);

        float maxPad = 0f, maxDrums = 0f;
        for (int i = 0; i < frames * 2; i++) {
            maxPad = Math.max(maxPad, Math.abs(pad[i]));
            maxDrums = Math.max(maxDrums, Math.abs(drums[i]));
            assertEquals(pad[i], lPad[i], 1e-7f);
            assertEquals(drums[i], lHat[i] + lSnare[i] + lKick[i], 1e-6f);
            // Unclipped float sum matches PCM16-rounded renderStereo within 0.5 LSB (1 / 32768)
            assertEquals(refStereo[i], pad[i] + drums[i], 1.0f / 32768.0f + 1e-6f);
        }
        assertTrue(maxPad > 0f && maxDrums > 0f);

        // Verify unclipped float headroom (> 1.0f survives without internal PCM16 clipping!)
        short[][] hotKit = new short[6][RATE * 8];
        for (int i = 0; i < hotKit[0].length; i++) hotKit[0][i] = 28000;
        for (int i = 0; i < hotKit[1].length; i++) hotKit[1][i] = 24000;
        var hotEngine = new GrooveEngine(hotKit, 120);
        hotEngine.setLevels(new GrooveEngine.Levels(1, 0, 1));
        float[] hotPad = new float[4096 * 2];
        float[] hotDrums = new float[4096 * 2];
        hotEngine.renderStems(hotPad, hotDrums, 4096);
        assertTrue(hotPad[hotPad.length - 2] > 1.5f, "Expected unclipped float headroom > 1.5f on Pad stem");
        assertEquals(0.0f, hotDrums[hotDrums.length - 2], 0.0f);
    }
}
