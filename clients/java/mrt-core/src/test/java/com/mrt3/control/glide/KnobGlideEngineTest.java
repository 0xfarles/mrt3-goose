package com.mrt3.control.glide;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.EnumSet;
import java.util.HashSet;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;

import org.junit.jupiter.api.Test;

import com.mrt3.control.api.FakeMrtApi;
import com.mrt3.control.api.MrtApi;
import com.mrt3.control.api.MrtDriver;
import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtProfile;
import com.mrt3.control.model.MrtProfiles;
import com.mrt3.control.model.MrtReply;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.spi.TriggerEvent;

class KnobGlideEngineTest {

    @Test
    void builtInLiveProfilesAreStrictlyBatch1SafeAndRoundTripThroughFakeApi() {
        Set<String> ids = new HashSet<>();
        FakeMrtApi api = new FakeMrtApi();
        assertEquals(6, MrtProfiles.LIVE_PROFILES.size());

        for (MrtProfile p : MrtProfiles.LIVE_PROFILES) {
            assertTrue(ids.add(p.id()), "Duplicate profile id: " + p.id());
            assertEquals(p, MrtProfiles.byId(p.id()));
            assertEquals(p, MrtProfiles.byId(p.label()));
            assertEquals(p, MrtProfiles.byId(p.shortLabel()));
            assertEquals(0.0, p.knobs().get(MrtKnob.MIRROR_MODE), 1e-9,
                    "Profile must keep Improved Mirror OFF (batch=1): " + p.id());
            assertEquals(0.0, p.knobs().get(MrtKnob.AUTO_INC_VARIANT), 1e-9);
            assertEquals(0.0, p.knobs().get(MrtKnob.AUTO_INC_SUB_VARIANT), 1e-9);
            assertEquals(0.0, p.knobs().get(MrtKnob.AUTO_INC_SUB_SUB_VARIANT), 1e-9);

            MrtReply r1 = api.knobs(p.knobs());
            assertTrue(r1.ok());
            MrtReply r2 = api.roles(p.roles());
            assertTrue(r2.ok());
            assertTrue(MrtProfiles.matches(r2.state(), p), "State should match profile " + p.id());
        }
        assertNull(MrtProfiles.byId("nonexistent"));
    }

    @Test
    void continuousRampInterpolatesQuantizesRespectsRateThrottleAndHysteresis() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(100.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                KnobGlideEngine engine = new KnobGlideEngine(driver, clock::get, Runnable::run)) {
            engine.setEndpoints(MrtProfiles.TIGHT_POCKET, MrtProfiles.TYPE2_SPACE);
            engine.setConfig(new KnobGlideConfig(LfoShape.RAMP_UP, 20.0, 0.50, 0.0, 1.0, true, 7L)
                    .withSmoothTransitions(false));

            engine.start();
            driver.awaitIdle();
            // t=0: Tight Pocket (Temp 0.92, Top-K 20, Coh 1.00, k=4, B+D+K)
            MrtReply st0 = api.status();
            assertEquals(0.92, st0.state().knobs().get(MrtKnob.TEMPERATURE), 1e-4);
            assertEquals(20.0, st0.state().knobs().get(MrtKnob.TOP_K), 1e-4);
            assertEquals(4.0, st0.state().knobs().get(MrtKnob.STYLE_RESOLUTION), 1e-4);
            assertEquals(EnumSet.allOf(MrtRole.class), st0.state().roles());
            int callsAfterStart = api.recordedCalls().size();

            // Advance 0.20s (< minUpdateSec=0.50s): MUST NOT dispatch to bridge
            clock.set(100.20);
            engine.tick();
            driver.awaitIdle();
            assertEquals(callsAfterStart, api.recordedCalls().size());

            // Advance to t=10s (pos=0.50, inside [0.35, 0.65] hysteresis band):
            // continuous knobs interpolate smoothly while k=4 and B+D+K hold steady!
            clock.set(110.0);
            engine.tick();
            driver.awaitIdle();
            MrtReply stMid = api.status();
            assertEquals(1.05, stMid.state().knobs().get(MrtKnob.TEMPERATURE), 1e-3);
            assertEquals(45.0, stMid.state().knobs().get(MrtKnob.TOP_K), 1e-3);
            assertEquals(0.96, stMid.state().knobs().get(MrtKnob.COHERENCE), 1e-3);
            assertEquals(-1.5, stMid.state().knobs().get(MrtKnob.INPUT_GAIN_DB), 1e-3);
            assertEquals(4.0, stMid.state().knobs().get(MrtKnob.STYLE_RESOLUTION), 1e-4);
            assertEquals(EnumSet.allOf(MrtRole.class), stMid.state().roles());

            // Advance to t=14s (pos=0.70 >= 0.65): discrete k flips 4 -> 2 and roles flip B+D+K -> Auto!
            clock.set(114.0);
            engine.tick();
            driver.awaitIdle();
            MrtReply stHi = api.status();
            assertEquals(2.0, stHi.state().knobs().get(MrtKnob.STYLE_RESOLUTION), 1e-4);
            assertTrue(stHi.state().roles().isEmpty(), "Expected Auto roles above 0.65 hysteresis threshold");

            // Advance to t=20s (pos=1.0): full Type-II Space
            clock.set(120.0);
            engine.tick();
            driver.awaitIdle();
            MrtReply stEnd = api.status();
            assertEquals(1.18, stEnd.state().knobs().get(MrtKnob.TEMPERATURE), 1e-4);
            assertEquals(70.0, stEnd.state().knobs().get(MrtKnob.TOP_K), 1e-4);
            assertEquals(0.92, stEnd.state().knobs().get(MrtKnob.COHERENCE), 1e-4);
            assertEquals(-3.0, stEnd.state().knobs().get(MrtKnob.INPUT_GAIN_DB), 1e-4);

            // Another tick at t=21s (clamped at 1.0, zero quantized change): ZERO new bridge calls!
            int callsAtEnd = api.recordedCalls().size();
            clock.set(121.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals(callsAtEnd, api.recordedCalls().size());

            // Restart one-shot RAMP_UP -> resets phase cleanly to 0.0
            engine.stop();
            clock.set(125.0);
            engine.start();
            driver.awaitIdle();
            assertEquals(0.0, engine.snapshot().phase(), 1e-9);
            assertEquals(0.92, api.status().state().knobs().get(MrtKnob.TEMPERATURE), 1e-4);
        }
    }

    @Test
    void switchRolesFalseNeverModifiesRolesAndPeriodChangePreservesPhase() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(0.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                KnobGlideEngine engine = new KnobGlideEngine(driver, clock::get, Runnable::run)) {
            engine.setEndpoints(MrtProfiles.TIGHT_POCKET, MrtProfiles.TYPE2_SPACE);
            engine.setConfig(new KnobGlideConfig(LfoShape.SINE, 100.0, 0.25, 0.0, 1.0, false, 1L));
            engine.start();
            driver.awaitIdle();

            clock.set(25.0);
            engine.tick();
            double phaseBefore = engine.snapshot().phase();
            double posBefore = engine.snapshot().normalizedPos();
            assertEquals(0.25, phaseBefore, 1e-6);

            engine.setConfig(engine.config().withPeriodSec(50.0));
            engine.tick();
            assertEquals(phaseBefore, engine.snapshot().phase(), 1e-6);
            assertEquals(posBefore, engine.snapshot().normalizedPos(), 1e-6);

            clock.set(37.5);
            engine.tick();
            driver.awaitIdle();
            assertEquals(1.0, engine.snapshot().normalizedPos(), 1e-4);
            // Roles must NEVER have been sent when switchRoles=false
            assertTrue(api.recordedCalls().stream().noneMatch(c -> c.startsWith("roles:")));
        }
    }

    @Test
    void manualSliderEditHoldsLfoOffAndApplyProfileStopsGlideCleanly() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(0.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                KnobGlideEngine engine = new KnobGlideEngine(driver, clock::get, Runnable::run)) {
            engine.setEndpoints(MrtProfiles.TIGHT_POCKET, MrtProfiles.PEAK_SHRED);
            engine.setConfig(new KnobGlideConfig(LfoShape.SINE, 40.0, 0.25, 0.0, 1.0, true, 1L)
                    .withSmoothTransitions(false));
            engine.start();
            driver.awaitIdle();

            // User drags Temperature slider manually at t=0 -> holds LFO off for MANUAL_HOLD_SEC (15s)
            engine.notifyManualKnobEdit(MrtKnob.TEMPERATURE, 1.25);
            int callsAfterStart = api.recordedCalls().size();
            clock.set(10.0);
            engine.tick();
            driver.awaitIdle();
            assertEquals(callsAfterStart, api.recordedCalls().size(),
                    "LFO must not overwrite manual slider edit during hold window");

            // After 15s hold + 6s ease, LFO resumes smoothly
            clock.set(22.0);
            engine.tick();
            driver.awaitIdle();
            assertTrue(api.recordedCalls().size() > callsAfterStart);

            // applyProfile stops glide and snaps to Band Leads (Auto roles, Gain -4 dB)
            engine.applyProfile(MrtProfiles.BAND_LEADS);
            driver.awaitIdle();
            assertFalse(engine.snapshot().running());
            MrtReply st = api.status();
            assertTrue(MrtProfiles.matches(st.state(), MrtProfiles.BAND_LEADS));
            assertTrue(st.state().roles().isEmpty());
        }
    }

    @Test
    void expressionPedalSetEnergyFlushesTrailingPositionAndTriggerTargetWorks() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(50.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                KnobGlideEngine engine = new KnobGlideEngine(driver, clock::get, Runnable::run)) {
            engine.setEndpoints(MrtProfiles.TIGHT_POCKET, MrtProfiles.PEAK_SHRED);
            engine.setConfig(new KnobGlideConfig(LfoShape.SINE, 60.0, 0.50, 0.0, 1.0, true, 1L)
                    .withSmoothTransitions(false));

            // First expression pedal move dispatches immediately
            engine.onTrigger(TriggerEvent.energy(0.0));
            driver.awaitIdle();
            assertEquals(0.0, api.status().state().knobs().get(MrtKnob.INPUT_GAIN_DB), 1e-4);

            // Rapid toe-down 0.1s later is rate-throttled, then flushed after minUpdateSec
            clock.set(50.1);
            engine.onTrigger(TriggerEvent.energy(1.0));
            driver.awaitIdle();
            assertEquals(0.0, api.status().state().knobs().get(MrtKnob.INPUT_GAIN_DB), 1e-4);

            clock.set(50.7);
            engine.tick();
            driver.awaitIdle();
            assertEquals(4.0, api.status().state().knobs().get(MrtKnob.INPUT_GAIN_DB), 1e-4);

            // JUMP_RUNG index 3 recalls Type-II Space profile directly
            engine.onTrigger(TriggerEvent.jumpRung(3));
            driver.awaitIdle();
            assertTrue(MrtProfiles.matches(api.status().state(), MrtProfiles.TYPE2_SPACE));

            // Ensure driver stays live
            assertNotNull(driver.latestReply());
            driver.submit(MrtApi::status);
            driver.awaitIdle();
        }
    }

    @Test
    void smoothTransitionsDefaultOnAndGlideTemperatureFrom110To100WithoutJumping() {
        assertTrue(KnobGlideConfig.DEFAULT.smoothTransitions());
        assertEquals(6.0, KnobGlideConfig.DEFAULT.transitionSec(), 1e-9);

        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(100.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                KnobGlideEngine engine = new KnobGlideEngine(driver, clock::get, Runnable::run)) {
            // Seed live Hello A2A state at Temp = 1.10
            driver.submit(a -> a.knobs(java.util.Map.of(MrtKnob.TEMPERATURE, 1.10)));
            driver.awaitIdle();
            assertEquals(1.10, api.status().state().knobs().get(MrtKnob.TEMPERATURE), 1e-4);

            engine.setConfig(KnobGlideConfig.DEFAULT.withMinUpdateSec(0.5).withTransitionSec(6.0));
            engine.applyProfile(MrtProfiles.LIVE_DEFAULT); // targets Temp = 1.00
            driver.awaitIdle();

            // Must NOT jump straight to 1.00 at t=0; starts smooth glide from 1.10
            assertTrue(engine.snapshot().transitioning());
            assertEquals(1.10, api.status().state().knobs().get(MrtKnob.TEMPERATURE), 1e-4);

            // Step smoothly at 1.5s, 3.0s (midpoint ~1.05), 4.5s, 6.0s (landed at 1.00)
            clock.set(101.5);
            engine.tick();
            driver.awaitIdle();
            double t15 = api.status().state().knobs().get(MrtKnob.TEMPERATURE);
            assertTrue(t15 < 1.10 && t15 > 1.05, "Expected gentle initial glide, got " + t15);

            clock.set(103.0);
            engine.tick();
            driver.awaitIdle();
            double t30 = api.status().state().knobs().get(MrtKnob.TEMPERATURE);
            assertEquals(1.05, t30, 0.015);
            assertTrue(engine.snapshot().transitioning());

            clock.set(104.5);
            engine.tick();
            driver.awaitIdle();
            double t45 = api.status().state().knobs().get(MrtKnob.TEMPERATURE);
            assertTrue(t45 < t30 && t45 > 1.00, "Expected smooth approach to 1.00, got " + t45);

            clock.set(106.0);
            engine.tick();
            driver.awaitIdle();
            assertFalse(engine.snapshot().transitioning());
            assertEquals(1.00, api.status().state().knobs().get(MrtKnob.TEMPERATURE), 1e-4);
            assertTrue(MrtProfiles.matches(api.status().state(), MrtProfiles.LIVE_DEFAULT));

            // Disabling smooth transitions restores instant snap
            engine.setConfig(engine.config().withSmoothTransitions(false));
            engine.applyProfile(MrtProfiles.TYPE2_SPACE);
            driver.awaitIdle();
            assertFalse(engine.snapshot().transitioning());
            assertEquals(1.18, api.status().state().knobs().get(MrtKnob.TEMPERATURE), 1e-4);
        }
    }

    @Test
    void switchingLfoModeAndEndpointsMidGlideMorphsSmoothlyAndManualEditCancelsMorph() {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(0.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                KnobGlideEngine engine = new KnobGlideEngine(driver, clock::get, Runnable::run)) {
            engine.setEndpoints(MrtProfiles.TIGHT_POCKET, MrtProfiles.TYPE2_SPACE);
            engine.setConfig(KnobGlideConfig.DEFAULT
                    .withShape(LfoShape.RAMP_UP)
                    .withPeriodSec(20.0)
                    .withMinUpdateSec(0.5)
                    .withTransitionSec(6.0));
            engine.start();
            driver.awaitIdle();

            // Climb to t=14s (pos=0.70 -> Temp ~ 1.10)
            clock.set(14.0);
            engine.tick();
            driver.awaitIdle();
            double tempBeforeSwitch = api.status().state().knobs().get(MrtKnob.TEMPERATURE);
            assertEquals(1.10, tempBeforeSwitch, 0.015);

            // Switch LFO shape to SINE (which at phase=0.70 is well below 0.70) -> MUST glide smoothly, not jump!
            engine.setConfig(engine.config().withShape(LfoShape.SINE));
            assertTrue(engine.snapshot().transitioning());
            clock.set(14.6);
            engine.tick();
            driver.awaitIdle();
            double tempJustAfter = api.status().state().knobs().get(MrtKnob.TEMPERATURE);
            assertTrue(Math.abs(tempJustAfter - tempBeforeSwitch) <= 0.03,
                    "LFO shape switch jumped too far: " + tempBeforeSwitch + " -> " + tempJustAfter);

            // Complete the 6s morph cleanly
            clock.set(20.5);
            engine.tick();
            driver.awaitIdle();
            assertFalse(engine.snapshot().transitioning());

            // Swap/change endpoints mid-flight -> engages smooth morph instead of slamming
            double tempBeforeEndpoint = api.status().state().knobs().get(MrtKnob.TEMPERATURE);
            engine.setEndpoints(MrtProfiles.LIVE_DEFAULT, MrtProfiles.PEAK_SHRED);
            assertTrue(engine.snapshot().transitioning());
            clock.set(21.1);
            engine.tick();
            driver.awaitIdle();
            assertTrue(Math.abs(api.status().state().knobs().get(MrtKnob.TEMPERATURE) - tempBeforeEndpoint) <= 0.03);

            // Hold LFO, run non-stopping overlay morph (Groove Lock), verify phase preserved + callback fires
            engine.setHolding(true);
            double heldPhase = engine.snapshot().phase();
            var completed = new java.util.concurrent.atomic.AtomicBoolean(false);
            engine.transitionTo(MrtProfiles.GROOVE_LOCK_KNOBS, EnumSet.allOf(MrtRole.class), false,
                    () -> completed.set(true));
            assertTrue(engine.snapshot().running());
            assertTrue(engine.snapshot().holding());
            assertTrue(engine.snapshot().transitioning());
            assertFalse(completed.get());

            clock.set(27.5);
            engine.tick();
            driver.awaitIdle();
            assertTrue(completed.get());
            assertFalse(engine.snapshot().transitioning());
            assertEquals(heldPhase, engine.snapshot().phase(), 1e-6);
            assertEquals(0.68, api.status().state().knobs().get(MrtKnob.TEMPERATURE), 1e-4);

            // Manual slider edit during an active profile morph cancels the morph immediately
            engine.applyProfile(MrtProfiles.TYPE2_SPACE);
            assertTrue(engine.snapshot().transitioning());
            engine.notifyManualKnobEdit(MrtKnob.TEMPERATURE, 0.95);
            assertFalse(engine.snapshot().transitioning());
        }
    }
}
