package com.mrt3.guide;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import javax.sound.midi.*;
import javax.swing.*;
import java.io.ByteArrayOutputStream;
import java.nio.file.Path;
import java.util.*;
import java.util.concurrent.atomic.AtomicReference;

import static com.mrt3.guide.AccentScore.*;
import static org.junit.jupiter.api.Assertions.*;

class GuideLabTest {
    private final AccentScore score = new AccentScore(120, 0.58, DEFAULT);

    @Test void actualJfugueParserProducesAnAccentedBar() {
        assertEquals(List.of(new Hit(0,104), new Hit(720,68), new Hit(1440,104),
                new Hit(2400,68), new Hit(3120,68)),score.hits());
        assertEquals(List.of(new Hit(3600,68)),new AccentScore(95,.5,"...............x").hits());
        assertThrows(IllegalArgumentException.class,()->new AccentScore(120,.5,"................"));
        assertThrows(IllegalArgumentException.class,()->new AccentScore(120,Double.NaN,DEFAULT));
    }

    @Test void swingPreservesQuartersAndOrder() {
        for (int i=0;i<=BAR;i+=PPQ) assertEquals(i,score.warp(i));
        assertEquals(557,score.warp(480));
        for(int i=0;i<BAR;i+=240) assertTrue(score.warp(i)<score.warp(i+240));
    }

    @Test void midiRoundTripAlignsEveryVoiceAndReleasesEveryNote(@TempDir Path dir) throws Exception {
        GuideLab.score(dir,score);
        Map<Lane, Set<Long>> onsets = new EnumMap<>(Lane.class);
        for (Lane lane : Lane.values()) {
            var seq=MidiSystem.getSequence(dir.resolve(lane.name().toLowerCase(Locale.ROOT)+".mid").toFile());
            assertEquals(2L*BARS*BAR,seq.getTickLength());
            assertEquals(32_000_000,seq.getMicrosecondLength());
            Set<Integer> held=new HashSet<>();
            Set<Long> events=new TreeSet<>();
            for (Track t : seq.getTracks()) {
                for(int i=0;i<t.size();i++) {
                    var event=t.get(i);
                    if (!(event.getMessage() instanceof ShortMessage m)) continue;
                    if (m.getCommand()==ShortMessage.NOTE_ON && m.getData2()>0) {
                        events.add(event.getTick());
                        assertTrue(held.add(m.getData1()));
                    } else if(m.getCommand()==ShortMessage.NOTE_OFF || m.getCommand()==ShortMessage.NOTE_ON) {
                        assertTrue(held.remove(m.getData1()));
                    }
                }
            }
            assertTrue(held.isEmpty());
            onsets.put(lane,events);
        }
        assertEquals(8,onsets.get(Lane.PAD).size());
        assertEquals(80,onsets.get(Lane.HATS).size());
        assertEquals(onsets.get(Lane.HATS),onsets.get(Lane.KEYS));
        assertEquals(80,onsets.get(Lane.REPLY).size());
        assertNotEquals(onsets.get(Lane.HATS),onsets.get(Lane.REPLY));
    }

    @Test void passPreservesAnchorAndFinishesWithTwoBarsOfPad() {
        double[] out=new double[4];
        for(int i=0;i<800;i++) {
            var c=GuideMixer.Controls.full(GuideMixer.Mode.PASS);
            GuideMixer.targets(c,i/100.,out);
            assertEquals(1,out[0]);
            assertEquals(0,out[3]);
            if(i>=100 && i<=400) assertEquals(1,Math.hypot(out[1],out[2]),1e-8);
            if(i>=600) assertArrayEquals(new double[]{1,0,0,0},out,1e-8);
        }
        GuideMixer.targets(new GuideMixer.Controls(GuideMixer.Mode.MANUAL,1,1,1,2),7,out);
        assertArrayEquals(new double[]{1,0,2,0},out,1e-8);
    }

    private static byte[] render(short[][] lanes, int block) {
        GuideMixer mixer=new GuideMixer(lanes);
        var stream=new ByteArrayOutputStream();
        byte[] buf=new byte[block*4];
        for (int left=2*mixer.frames();left>0;) {
            int n=Math.min(left,block);
            assertEquals(0,mixer.fill(buf,n,GuideMixer.Controls.full(GuideMixer.Mode.PASS)));
            stream.write(buf,0,4*n);
            left-=n;
        }
        assertEquals(0,mixer.cursor());
        return stream.toByteArray();
    }

    @Test void outputIsIndependentOfBlockSize() {
        short[][] lanes=new short[4][48000];
        for(int i=0;i<4;i++) Arrays.fill(lanes[i],(short)(1000+i*500));
        assertArrayEquals(render(lanes,256),render(lanes,1031));
        lanes[1]=new short[10];
        assertThrows(IllegalArgumentException.class,()-> new GuideMixer(lanes));
    }

    @Test void stemsExportsPreRolledUnclippedFloat32PadAndDrums(@TempDir Path dir) throws Exception {
        Path kitDir = dir.resolve("kit");
        java.nio.file.Files.createDirectories(kitDir);
        int kitFrames = 4 * GuideMixer.RATE;
        byte[] wav = new byte[44 + kitFrames * 4];
        var header = java.nio.ByteBuffer.wrap(wav).order(java.nio.ByteOrder.LITTLE_ENDIAN);
        header.put("RIFF".getBytes(java.nio.charset.StandardCharsets.US_ASCII));
        header.putInt(36 + kitFrames * 4);
        header.put("WAVE".getBytes(java.nio.charset.StandardCharsets.US_ASCII));
        header.put("fmt ".getBytes(java.nio.charset.StandardCharsets.US_ASCII));
        header.putInt(16).putShort((short) 1).putShort((short) 2).putInt(GuideMixer.RATE)
                .putInt(GuideMixer.RATE * 4).putShort((short) 4).putShort((short) 16);
        header.put("data".getBytes(java.nio.charset.StandardCharsets.US_ASCII));
        header.putInt(kitFrames * 4);
        for (int i = 0; i < kitFrames; i++) {
            short v = (short) Math.round(4000.0 * Math.sin(2.0 * Math.PI * 220.0 * i / GuideMixer.RATE));
            header.putShort(v).putShort(v);
        }
        for (String name : List.of("common", "am7", "d9", "hat", "snare", "kick")) {
            java.nio.file.Files.write(kitDir.resolve(name + ".wav"), wav);
        }
        Path outDir = dir.resolve("out");
        GuideLab.stems(kitDir, outDir, 120.0, 4);
        long expectedBytes = 4L * 2 * GuideMixer.RATE * 2 * 4;
        assertEquals(expectedBytes, java.nio.file.Files.size(outDir.resolve("pad.f32")));
        assertEquals(expectedBytes, java.nio.file.Files.size(outDir.resolve("drums.f32")));
        assertTrue(java.nio.file.Files.isRegularFile(outDir.resolve("stems.json")));
    }

    @Test void panelPublishesControlsWithoutOpeningAudio() throws Exception {
        var state=new AtomicReference<GuideMixer.Controls>();
        SwingUtilities.invokeAndWait(()->{
            var panel=new GuidePanel(score, state::set);
            assertEquals(GuideMixer.Mode.PASS,state.get().mode());
            panel.setMode(GuideMixer.Mode.MANUAL);
            for(var child: panel.getComponents()) {
                if(child instanceof JSlider slider) slider.setValue(50);
            }
            assertEquals(new GuideMixer.Controls(GuideMixer.Mode.MANUAL,.5,.5,.5,.5),state.get());
        });
    }
}
