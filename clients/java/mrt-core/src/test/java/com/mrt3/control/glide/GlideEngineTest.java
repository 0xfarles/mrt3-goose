package com.mrt3.control.glide;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.EnumSet;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

import org.junit.jupiter.api.Test;

import com.mrt3.control.api.FakeMrtApi;
import com.mrt3.control.api.MrtDriver;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.preset.LadderRung;
import com.mrt3.control.preset.PresetLadder;
import com.mrt3.control.spi.TriggerEvent;

class GlideEngineTest {

    private static PresetLadder threeRungLadder() {
        return new PresetLadder(
                1,
                "test",
                "Test Ladder",
                "",
                List.of(
                        new LadderRung("q", "Quiet", "", "p_quiet", 0.1),
                        new LadderRung("g", "Groove", "", "p_groove", 0.5),
                        new LadderRung("p", "Peak", "", "p_peak", 0.9)),
                List.of("s0", "s1", "s2", "s3", "s4"));
    }

    @Test
    void rampUpRespectsMinDwellAndPinsRoles() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(100.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine engine = new GlideEngine(
                        driver,
                        () -> EnumSet.of(MrtRole.BASS, MrtRole.DRUMS),
                        clock::get,
                        Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(new GlideConfig(LfoShape.RAMP_UP, 20.0, 4.0, 0.0, 1.0, true, true, 1L));
            engine.start();
            driver.awaitIdle();
            assertEquals("s0", engine.snapshot().activePresetId());
            int callsAfterStart = api.recordedCalls().size();

            // Advance 2s (< minDwellSec=4s): should NOT switch even if curve moved
            clock.set(102.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals(callsAfterStart, api.recordedCalls().size());

            // Advance to 10s (midpoint): should switch and preserve pinned roles [BASS, DRUMS]
            clock.set(110.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals("s2", engine.snapshot().activePresetId());
            String lastCall = api.recordedCalls().get(api.recordedCalls().size() - 1);
            assertTrue(lastCall.contains("preset:s2"));
            assertTrue(lastCall.contains("BASS"));
            assertTrue(lastCall.contains("DRUMS"));
            assertFalse(lastCall.contains("OTHER"));

            // Advance to 20s (top of ramp): reaches final stone s4
            clock.set(120.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals("s4", engine.snapshot().activePresetId());
        }
    }

    @Test
    void holdFreezesTrajectoryAndTriggersWork() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(0.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine engine = new GlideEngine(driver, () -> null, clock::get, Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(GlideConfig.DEFAULT.withShape(LfoShape.TYPE2_WANDER).withMinDwellSec(1.0));
            engine.start();
            engine.toggleHold();
            assertTrue(engine.snapshot().holding());
            double frozenElapsed = engine.snapshot().elapsedSec();

            clock.set(15.0);
            engine.tick();
            assertEquals(frozenElapsed, engine.snapshot().elapsedSec(), 1e-9);

            // External trigger jumpRung(2) jumps straight to Peak rung
            engine.onTrigger(TriggerEvent.jumpRung(2));
            driver.awaitIdle();
            assertEquals("p_peak", engine.snapshot().activePresetId());
        }
    }

    @Test
    void allLfoShapesStayWithinUnitBounds() {
        for (LfoShape shape : LfoShape.values()) {
            for (int t = 0; t <= 120; t += 3) {
                double v = shape.evaluate(t, 45.0);
                assertTrue(v >= 0.0 && v <= 1.0, shape + " out of [0,1]: " + v);
            }
        }
    }
}
