package com.mrt3.control.glide;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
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
                        new LadderRung("q", "Quiet", "", "p_quiet", 0.1, 0),
                        new LadderRung("g", "Groove", "", "p_groove", 0.5, 2),
                        new LadderRung("p", "Peak", "", "p_peak", 0.9, 4)),
                List.of("s0", "s1", "s2", "s3", "s4"));
    }

    @Test
    void rampUpRespectsMinDwellPinsRolesAndResetsOnSecondStart() {
        FakeMrtApi api = new FakeMrtApi();
        api.roles(EnumSet.of(MrtRole.BASS, MrtRole.DRUMS));
        AtomicReference<Double> clock = new AtomicReference<>(100.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine engine = new GlideEngine(
                        driver,
                        () -> EnumSet.of(MrtRole.BASS, MrtRole.DRUMS),
                        clock::get,
                        Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(new GlideConfig(LfoShape.RAMP_UP, 20.0, 4.0, 0.0, 1.0, true, true, 1L)
                    .withSmoothTransitions(false));
            engine.start();
            driver.awaitIdle();
            assertEquals("s0", engine.snapshot().activePresetId());
            int callsAfterStart = api.recordedCalls().size();

            // Advance 2s (< minDwellSec=4s): should NOT switch
            clock.set(102.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals(callsAfterStart, api.recordedCalls().size());

            // Advance to 10s (midpoint): switches to s2 with roles=keep preserving [BASS, DRUMS]
            clock.set(110.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals("s2", engine.snapshot().activePresetId());
            String lastCall = api.recordedCalls().get(api.recordedCalls().size() - 1);
            assertTrue(lastCall.contains("preset:s2"));
            assertTrue(lastCall.contains("roles=keep"), "Expected bridge-resolved roles=keep: " + lastCall);
            assertEquals(EnumSet.of(MrtRole.BASS, MrtRole.DRUMS), api.status().state().roles());

            // Advance to 20s: reaches s4
            clock.set(120.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals("s4", engine.snapshot().activePresetId());

            // Stop and start a SECOND ramp -> MUST reset cleanly back to s0 (phase=0)
            engine.stop();
            clock.set(125.0);
            engine.start();
            driver.awaitIdle();
            assertEquals(0.0, engine.snapshot().phase(), 1e-9);
            assertEquals("s0", engine.snapshot().activePresetId());
        }
    }

    @Test
    void periodChangePreservesContinuousPhaseWithZeroJump() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(0.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine engine = new GlideEngine(driver, () -> null, clock::get, Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(new GlideConfig(LfoShape.SINE, 100.0, 1.0, 0.0, 1.0, true, false, 1L));
            engine.start();

            clock.set(25.0);
            engine.tick();
            double phaseBefore = engine.snapshot().phase();
            double posBefore = engine.snapshot().normalizedPos();
            assertEquals(0.25, phaseBefore, 1e-6);

            // Halve period from 100s -> 50s mid-glide: phase & position must NOT jump
            engine.setConfig(engine.config().withPeriodSec(50.0));
            engine.tick();
            assertEquals(phaseBefore, engine.snapshot().phase(), 1e-6);
            assertEquals(posBefore, engine.snapshot().normalizedPos(), 1e-6);

            // Next 12.5s at period=50s advances phase by +0.25 (total 0.50 -> peak of SINE = 1.0)
            clock.set(37.5);
            engine.tick();
            assertEquals(0.50, engine.snapshot().phase(), 1e-6);
            assertEquals(1.0, engine.snapshot().normalizedPos(), 1e-4);
        }
    }

    @Test
    void manualJumpDuringGlideHolds20sThenEasesBackAndLadderChangeClearsActivePreset() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(0.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine engine = new GlideEngine(driver, () -> null, clock::get, Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(new GlideConfig(LfoShape.SINE, 60.0, 2.0, 0.0, 1.0, true, false, 1L)
                    .withSmoothTransitions(false));
            engine.start();
            driver.awaitIdle();

            // At t=0 (SINE=0.0), manually jump to Peak rung (index 2 -> stone 4, pos=1.0)
            engine.jumpToRung(2);
            driver.awaitIdle();
            assertEquals("p_peak", engine.snapshot().activePresetId());
            assertEquals(1.0, engine.snapshot().normalizedPos(), 1e-6);

            // At t=10s (within 20s manual hold), LFO must NOT pull us back
            clock.set(10.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals(1.0, engine.snapshot().normalizedPos(), 1e-6);
            assertEquals("p_peak", engine.snapshot().activePresetId());

            // At t=29s (past 20s hold + 8s ease), LFO regains control cleanly
            clock.set(29.0);
            engine.tick();
            driver.awaitIdle();
            assertTrue(engine.snapshot().normalizedPos() >= 0.0);

            // Switching ladder clears activePresetId
            PresetLadder second = new PresetLadder(
                    1, "second", "Second", "",
                    List.of(new LadderRung("a", "A", "", "p_a", 0.2), new LadderRung("b", "B", "", "p_b", 0.8)),
                    List.of("b0", "b1"));
            engine.setLadder(second);
            assertEquals("", engine.snapshot().activePresetId());
        }
    }

    @Test
    void type2WanderRedrawsPreviewCurveEachCycleAndMissingPresetKeepsActiveIdWithBoundedRetry() {
        FakeMrtApi api = new FakeMrtApi();
        api.setRejectUnknownPresets(true);
        AtomicReference<Double> clock = new AtomicReference<>(0.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine engine = new GlideEngine(driver, () -> null, clock::get, Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(new GlideConfig(LfoShape.TYPE2_WANDER, 20.0, 5.0, 0.0, 1.0, true, false, 42L));
            engine.start();
            driver.awaitIdle();
            // Silent failure 1 / T10: keep activePresetId on applied=false so next tick does NOT hammer bridge
            assertEquals("s2", engine.snapshot().activePresetId().isEmpty() ? "" : engine.snapshot().activePresetId());
            assertFalse(engine.snapshot().activePresetId().isBlank());
            int callsAfterStart = api.recordedCalls().size();

            // Next tick at t=0.2s (< minDwellSec=5.0s) must NOT re-send
            clock.set(0.2);
            engine.tick();
            driver.awaitIdle();
            assertEquals(callsAfterStart, api.recordedCalls().size(),
                    "applied=false must not re-send on the next tick within minDwellSec (T10)");

            double[] cycle0 = engine.snapshot().previewCurve();
            clock.set(21.0);
            engine.tick();
            double[] cycle1 = engine.snapshot().previewCurve();
            assertFalse(Arrays.equals(cycle0, cycle1), "TYPE2_WANDER preview must update on cycle 2");
        }
    }

    @Test
    void triggersDistinguishRungVsStepSupportHoldOnOffTrailingEnergyAndIgnoreInvalidIndices() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(10.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine engine = new GlideEngine(driver, () -> null, clock::get, Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(new GlideConfig(LfoShape.TYPE2_WANDER, 120.0, 5.0, 0.0, 1.0, true, false, 42L)
                    .withSmoothTransitions(false));
            engine.start();
            driver.awaitIdle();

            // Explicit HOLD_ON / HOLD_OFF
            engine.onTrigger(TriggerEvent.holdOn());
            assertTrue(engine.snapshot().holding());
            engine.onTrigger(TriggerEvent.holdOff());
            assertFalse(engine.snapshot().holding());

            // Invalid indices ignored cleanly
            String beforeInvalid = engine.snapshot().activePresetId();
            engine.onTrigger(TriggerEvent.jumpRung(-1));
            engine.onTrigger(TriggerEvent.jumpRung(99));
            driver.awaitIdle();
            assertEquals(beforeInvalid, engine.snapshot().activePresetId());

            // NEXT_RUNG jumps discrete rungs; NEXT_STEP nudges fine glide stones
            engine.onTrigger(TriggerEvent.jumpRung(0));
            driver.awaitIdle();
            assertEquals("p_quiet", engine.snapshot().activePresetId());
            engine.onTrigger(TriggerEvent.nextStep());
            driver.awaitIdle();
            assertEquals("s1", engine.snapshot().activePresetId());
            engine.onTrigger(TriggerEvent.nextRung());
            driver.awaitIdle();
            assertEquals("p_groove", engine.snapshot().activePresetId());

            // Trailing SET_ENERGY throttled within minDwellSec flushes once dwell elapses
            engine.stop();
            clock.set(11.0); // only 1s since last switch (< 5s dwell)
            engine.onTrigger(TriggerEvent.energy(1.0));
            driver.awaitIdle();
            assertNotEquals("s4", engine.snapshot().activePresetId());

            clock.set(16.0); // past 5s dwell -> tick flushes trailing energy target s4
            engine.tick();
            driver.awaitIdle();
            assertEquals("s4", engine.snapshot().activePresetId());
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

    @Test
    void smoothTransitionsDefaultOnAndGlideAcrossIntermediateStonesOnShapeChange() {
        assertTrue(GlideConfig.DEFAULT.smoothTransitions());
        assertEquals(6.0, GlideConfig.DEFAULT.transitionSec(), 1e-9);

        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(0.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine engine = new GlideEngine(driver, () -> null, clock::get, Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(GlideConfig.DEFAULT
                    .withShape(LfoShape.RAMP_UP)
                    .withPeriodSec(20.0)
                    .withMinDwellSec(0.5)
                    .withPinRoles(false)
                    .withTransitionSec(8.0));
            engine.start();
            driver.awaitIdle();

            // Climb to peak s4 (pos=1.0, phase=1.0)
            clock.set(20.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals("s4", engine.snapshot().activePresetId());
            assertEquals(1.0, engine.snapshot().normalizedPos(), 1e-6);

            // Switch to SINE (at phase=1.0 SINE is 0.0 -> s0): smooth transition walks through middle instead of jumping!
            engine.setConfig(engine.config().withShape(LfoShape.SINE));
            assertTrue(engine.snapshot().transitioning());

            clock.set(22.0); // 25% of 8s glide
            engine.tick();
            driver.awaitIdle();
            assertTrue(engine.snapshot().normalizedPos() > 0.65,
                    "Expected smooth gentle start, got pos=" + engine.snapshot().normalizedPos());

            clock.set(24.0); // 50% of 8s glide -> passes through midpoint (~0.5, s2)
            engine.tick();
            driver.awaitIdle();
            assertTrue(engine.snapshot().normalizedPos() > 0.30 && engine.snapshot().normalizedPos() < 0.75,
                    "Expected midpoint stone during transition, got pos=" + engine.snapshot().normalizedPos());
            assertNotEquals("s0", engine.snapshot().activePresetId());

            clock.set(28.5); // past 8s -> lands on curve cleanly
            engine.tick();
            driver.awaitIdle();
            assertFalse(engine.snapshot().transitioning());

            // Disabling smoothTransitions turns off transitioning immediately on shape changes
            engine.setConfig(engine.config().withSmoothTransitions(false).withShape(LfoShape.RAMP_UP));
            assertFalse(engine.snapshot().transitioning());
        }
    }

    @Test
    void jumpToRungWalksSlerpSteppingStonesSmoothlyWhenEnabled() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(50.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine engine = new GlideEngine(driver, () -> null, clock::get, Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(GlideConfig.DEFAULT.withPinRoles(false).withTransitionSec(6.0));

            // First jump (from blank activePresetId) lands on Quiet immediately
            engine.jumpToRung(0);
            driver.awaitIdle();
            assertEquals("p_quiet", engine.snapshot().activePresetId());
            assertFalse(engine.snapshot().transitioning());

            // Clicking Peak (index 2 -> step 4) from Quiet (step 0) walks intermediate SLERP stones s1 -> s2 -> s3 -> p_peak
            engine.jumpToRung(2);
            driver.awaitIdle();
            assertTrue(engine.snapshot().transitioning());
            assertEquals("s1", engine.snapshot().activePresetId());

            clock.set(53.0); // midpoint -> s2
            engine.tick();
            driver.awaitIdle();
            assertEquals("s2", engine.snapshot().activePresetId());
            assertTrue(engine.snapshot().transitioning());

            clock.set(54.5); // 75% -> s3
            engine.tick();
            driver.awaitIdle();
            assertEquals("s3", engine.snapshot().activePresetId());

            clock.set(56.0); // complete -> lands cleanly on p_peak
            engine.tick();
            driver.awaitIdle();
            assertFalse(engine.snapshot().transitioning());
            assertEquals("p_peak", engine.snapshot().activePresetId());
            assertEquals(4, engine.snapshot().activeStepIndex());
        }
    }

    @Test
    void stopDropsWaitingCoalescedDispatch() throws Exception {
        FakeMrtApi delegate = new FakeMrtApi();
        var firstEntered = new java.util.concurrent.CountDownLatch(1);
        var releaseFirst = new java.util.concurrent.CountDownLatch(1);
        var selectCalls = new java.util.concurrent.CopyOnWriteArrayList<String>();
        com.mrt3.control.api.MrtApi blockingApi = new com.mrt3.control.api.MrtApi() {
            @Override
            public com.mrt3.control.model.MrtReply status() {
                return delegate.status();
            }

            @Override
            public com.mrt3.control.model.MrtReply play() {
                return delegate.play();
            }

            @Override
            public com.mrt3.control.model.MrtReply stop() {
                return delegate.stop();
            }

            @Override
            public com.mrt3.control.model.MrtReply resetModel() {
                return delegate.resetModel();
            }

            @Override
            public com.mrt3.control.model.MrtReply selectModel(String name) {
                return delegate.selectModel(name);
            }

            @Override
            public com.mrt3.control.model.MrtReply prompt(String text) {
                return delegate.prompt(text);
            }

            @Override
            public com.mrt3.control.model.MrtReply selectPreset(
                    String presetId, java.util.Set<MrtRole> pinnedRoles) {
                selectCalls.add(presetId);
                if (selectCalls.size() == 1) {
                    firstEntered.countDown();
                    try {
                        releaseFirst.await(5, java.util.concurrent.TimeUnit.SECONDS);
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                    }
                }
                return delegate.selectPreset(presetId, pinnedRoles);
            }

            @Override
            public com.mrt3.control.model.MrtReply roles(java.util.Set<MrtRole> roles) {
                return delegate.roles(roles);
            }

            @Override
            public com.mrt3.control.model.MrtReply knobs(java.util.Map<com.mrt3.control.model.MrtKnob, Double> values) {
                return delegate.knobs(values);
            }

            @Override
            public com.mrt3.control.model.MrtReply rawMessage(String jsonObject) {
                return delegate.rawMessage(jsonObject);
            }
        };

        AtomicReference<Double> clock = new AtomicReference<>(0.0);
        try (MrtDriver driver = new MrtDriver(blockingApi, Runnable::run);
                GlideEngine engine = new GlideEngine(driver, () -> null, clock::get, Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(new GlideConfig(LfoShape.RAMP_UP, 20.0, 0.5, 0.0, 1.0, true, false, 1L)
                    .withSmoothTransitions(false));

            // 1st dispatch ("s0") enters driver thread and blocks
            engine.start();
            assertTrue(firstEntered.await(5, java.util.concurrent.TimeUnit.SECONDS));

            // 2nd dispatch ("s2") is queued as coalescer's waiting item while s0 is in flight
            clock.set(10.0);
            engine.tick();

            // stop() must drop the waiting "s2" before "s0" finishes
            engine.stop();
            releaseFirst.countDown();
            driver.awaitIdle();
            driver.awaitIdle();

            assertEquals(List.of("s0"), selectCalls,
                    "stop() must drop the waiting coalesced preset dispatch (R4)");
        }
    }

    @Test
    void supersededReplySetsHoldingWithOwnerAndAppliedFalseRetriesAtMostOncePerMinDwell() {
        // Part A: Superseded reply (T10 / R3 / F4 item 4)
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(0.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine engine = new GlideEngine(driver, () -> null, clock::get, Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(new GlideConfig(LfoShape.RAMP_UP, 20.0, 2.0, 0.0, 1.0, true, false, 1L)
                    .withSmoothTransitions(false));

            // User start() is a takeover -> stores epoch from bridge
            engine.start();
            driver.awaitIdle();
            assertEquals("s0", engine.snapshot().activePresetId());
            assertFalse(engine.snapshot().holding());

            // External writer (e.g. Prompt Roulette) takes over the bridge epoch
            api.selectPreset("roulette_live", null, false, "roulette", null);

            // Tick-driven continuation carries stale if_epoch -> bridge returns 412 superseded
            clock.set(10.0);
            engine.tick();
            driver.awaitIdle();
            assertTrue(engine.snapshot().holding(), "Superseded reply must set holding=true (T10)");
            assertEquals("roulette", engine.snapshot().supersededByOwner(),
                    "Superseded snapshot must expose the new owner");
            assertFalse(engine.snapshot().activePresetId().isBlank(),
                    "Superseded reply must keep activePresetId");

            int callsAfterSupersede = api.recordedCalls().size();
            clock.set(15.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals(callsAfterSupersede, api.recordedCalls().size(),
                    "Held superseded engine must send nothing further");

            // Resuming clears supersededByOwner and retakes ownership cleanly (5s after hold -> pos 0.75 = s3)
            engine.setHolding(false);
            assertEquals("", engine.snapshot().supersededByOwner());
            clock.set(20.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals("s3", api.status().state().promptId());
            assertEquals("ladder", api.status().promptOwner());
        }

        // Part B: applied=false without supersession retries at most once per minDwellSec (T10 / silent failure 1)
        FakeMrtApi strictApi = new FakeMrtApi();
        strictApi.setRejectUnknownPresets(true);
        AtomicReference<Double> clock2 = new AtomicReference<>(0.0);
        try (MrtDriver driver = new MrtDriver(strictApi, Runnable::run);
                GlideEngine engine = new GlideEngine(driver, () -> null, clock2::get, Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(new GlideConfig(LfoShape.RAMP_UP, 100.0, 5.0, 0.0, 1.0, true, false, 1L)
                    .withSmoothTransitions(false));
            engine.start();
            driver.awaitIdle();
            assertEquals("s0", engine.snapshot().activePresetId());
            int callsAfterStart = strictApi.recordedCalls().size();

            // Within minDwellSec=5.0s -> ZERO retries across multiple 100ms ticks
            for (double t = 0.1; t <= 4.5; t += 0.5) {
                clock2.set(t);
                engine.tick();
                driver.awaitIdle();
            }
            assertEquals(callsAfterStart, strictApi.recordedCalls().size(),
                    "Must not retry failed missing stone before minDwellSec");

            // At t=5.5s (>= minDwellSec) -> retries AT MOST ONCE
            clock2.set(5.5);
            engine.tick();
            driver.awaitIdle();
            assertEquals(callsAfterStart + 1, strictApi.recordedCalls().size(),
                    "Should retry once after minDwellSec elapses");

            // Next tick at t=6.0s (< 5.5 + 5.0) -> must NOT retry again
            clock2.set(6.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals(callsAfterStart + 1, strictApi.recordedCalls().size());
        }
    }

    @Test
    void markActivePresetUpdatesStateWithoutDispatching() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(10.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine engine = new GlideEngine(driver, () -> null, clock::get, Runnable::run)) {
            engine.setLadder(threeRungLadder());
            engine.setConfig(GlideConfig.DEFAULT.withPinRoles(false).withTransitionSec(6.0));

            long seqBefore = engine.dispatchSeq();
            // 1. Mark rung preset ("p_peak" -> rung 2 -> stepIndex 4, pos 1.0) without dispatching
            engine.markActivePreset("p_peak");
            driver.awaitIdle();
            assertEquals("p_peak", engine.snapshot().activePresetId());
            assertEquals(4, engine.snapshot().activeStepIndex());
            assertEquals(1.0, engine.snapshot().normalizedPos(), 1e-6);
            assertEquals(0, api.recordedCalls().size(), "markActivePreset must not dispatch to bridge");
            assertEquals(seqBefore, engine.dispatchSeq(), "markActivePreset must not increment dispatchSeq");

            // 2. Mark intermediate stone ("s2" -> stepIndex 2, pos 0.5) without dispatching
            engine.markActivePreset("s2");
            assertEquals("s2", engine.snapshot().activePresetId());
            assertEquals(2, engine.snapshot().activeStepIndex());
            assertEquals(0.5, engine.snapshot().normalizedPos(), 1e-6);
            assertEquals(0, api.recordedCalls().size());

            // 3. Mark non-ladder preset ("roulette_live") without dispatching
            engine.markActivePreset("roulette_live");
            assertEquals("roulette_live", engine.snapshot().activePresetId());
            assertEquals(0, api.recordedCalls().size());

            // 4. Re-mark "p_peak" (step 4), then jumpToRung(0) walks smoothly downward from step 4 -> s3!
            engine.markActivePreset("p_peak");
            engine.jumpToRung(0);
            driver.awaitIdle();
            assertTrue(engine.snapshot().transitioning());
            assertEquals("s3", engine.snapshot().activePresetId());
            assertEquals(seqBefore + 1, engine.dispatchSeq());
        }
    }
}
