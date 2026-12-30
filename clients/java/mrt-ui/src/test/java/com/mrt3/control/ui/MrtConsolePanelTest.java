package com.mrt3.control.ui;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import java.util.concurrent.atomic.AtomicReference;

import javax.swing.SwingUtilities;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.mrt3.control.api.FakeMrtApi;
import com.mrt3.control.api.MrtApi;
import com.mrt3.control.api.MrtDriver;
import com.mrt3.control.glide.GlideConfig;
import com.mrt3.control.glide.GlideEngine;
import com.mrt3.control.glide.KnobGlideConfig;
import com.mrt3.control.glide.KnobGlideEngine;
import com.mrt3.control.glide.LfoShape;
import com.mrt3.control.model.MrtConsoleSnapshot;
import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtProfiles;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.preset.PresetStore;

class MrtConsolePanelTest {

    private static void flushEdt() throws Exception {
        SwingUtilities.invokeAndWait(() -> { });
    }

    @Test
    void consoleDrivesTransportLiveDefaultsBlindAbRungsGlideAndEmbeddingLifecycle(@TempDir Path emptyPresets)
            throws Exception {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<MrtConsolePanel> panelRef = new AtomicReference<>();

        MrtDriver driver = new MrtDriver(api, Runnable::run);
        PresetStore store = new PresetStore(emptyPresets);
        GlideEngine glide = new GlideEngine(
                driver,
                () -> panelRef.get() == null ? null : panelRef.get().activeRoles(),
                () -> 0.0,
                Runnable::run);

        SwingUtilities.invokeAndWait(() -> {
            MrtConsolePanel p = new MrtConsolePanel(
                    driver, store, glide, MrtConsolePanel.LayoutMode.FULL, "", true);
            panelRef.set(p);
        });

        MrtConsolePanel panel = panelRef.get();
        try {
            // Before initial state is reported, activeRoles() MUST be null (do not pin stale defaults)
            assertNull(panel.activeRoles());

            // Buttons must be non-focusable so Space always controls Play/Stop
            assertFalse(panel.transportBar().playButton().isFocusable());
            assertFalse(panel.glideControlPanel().holdButton().isFocusable());

            // Poll initial state
            driver.submit(MrtApi::status);
            driver.awaitIdle();
            flushEdt();
            assertEquals(StatusLight.State.READY, panel.transportBar().statusLight().state());
            assertEquals(3, panel.activeRoles().size());

            // Model & blind controls lock while loading=true
            api.setLoading(true);
            driver.submit(MrtApi::status);
            driver.awaitIdle();
            flushEdt();
            assertFalse(panel.transportBar().modelCombo().isEnabled());
            assertFalse(panel.transportBar().blindToggleButton().isEnabled());
            api.setLoading(false);
            driver.submit(MrtApi::status);
            driver.awaitIdle();
            flushEdt();
            assertTrue(panel.transportBar().modelCombo().isEnabled());

            // Silence countdown displays "Warming up (Ns)..."
            api.setSilenceCountdown(7, true);
            SwingUtilities.invokeAndWait(() -> panel.transportBar().playButton().doClick());
            driver.awaitIdle();
            flushEdt();
            assertTrue(api.recordedCalls().contains("play"));
            assertTrue(panel.transportBar().statusLabel().getText().contains("Warming up (7s)"));
            api.setSilenceCountdown(null, false);

            // Smooth switch checkboxes default to ON (6.0s) and are non-focusable
            assertTrue(panel.glideControlPanel().smoothSwitchCheck().isSelected());
            assertFalse(panel.glideControlPanel().smoothSwitchCheck().isFocusable());
            assertTrue(panel.knobGlidePanel().smoothSwitchCheck().isSelected());
            assertFalse(panel.knobGlidePanel().smoothSwitchCheck().isFocusable());
            assertTrue(panel.knobGlidePanel().transitionSecSpinner().isEnabled());

            // Toggle Smooth switch OFF on both panels for instant-snap assertions below
            SwingUtilities.invokeAndWait(() -> {
                panel.glideControlPanel().smoothSwitchCheck().doClick();
                panel.knobGlidePanel().smoothSwitchCheck().doClick();
            });
            flushEdt();
            assertFalse(glide.config().smoothTransitions());
            assertFalse(panel.knobGlideEngine().config().smoothTransitions());
            assertFalse(panel.knobGlidePanel().transitionSecSpinner().isEnabled());

            // Click Live Defaults (instant with Smooth switch OFF)
            SwingUtilities.invokeAndWait(() -> panel.transportBar().liveDefaultsButton().doClick());
            driver.awaitIdle();
            flushEdt();
            assertTrue(api.recordedCalls().stream().anyMatch(
                    c -> c.startsWith("knobs:") && c.contains("STYLE_RESOLUTION=4.0")));

            // Toggle Blind A/B and verify name hiding + reveal
            SwingUtilities.invokeAndWait(() -> panel.transportBar().blindToggleButton().doClick());
            driver.awaitIdle();
            flushEdt();
            assertTrue(panel.transportBar().isBlindActive());
            assertFalse(panel.transportBar().isBlindRevealed());
            assertTrue(panel.transportBar().blindAButton().getText().contains("Model A"));

            SwingUtilities.invokeAndWait(() -> panel.transportBar().revealButton().doClick());
            assertTrue(panel.transportBar().isBlindRevealed());
            assertTrue(panel.transportBar().blindAButton().getText().startsWith("A: "));

            // Click Peak rung (index 2 on demo Dynamic Pocket Gain Ladder)
            assertEquals(3, panel.ladderPanel().rungPads().size());
            SwingUtilities.invokeAndWait(() -> panel.ladderPanel().rungPads().get(2).doClick());
            driver.awaitIdle();
            flushEdt();
            assertTrue(api.recordedCalls().stream().anyMatch(c -> c.contains("preset:pocket_gain_peak")));

            // Slider valueIsAdjusting guard: polling must NOT overwrite an actively dragged slider
            SwingUtilities.invokeAndWait(() -> {
                var slider = panel.knobDeck().sliderFor(MrtKnob.INPUT_STRENGTH);
                slider.setValueIsAdjusting(true);
                slider.setValue(MrtKnob.INPUT_STRENGTH.toStep(1.8));
            });
            driver.submit(MrtApi::status);
            driver.awaitIdle();
            flushEdt();
            SwingUtilities.invokeAndWait(() -> {
                var slider = panel.knobDeck().sliderFor(MrtKnob.INPUT_STRENGTH);
                assertEquals(MrtKnob.INPUT_STRENGTH.toStep(1.8), slider.getValue());
                slider.setValueIsAdjusting(false);
            });
            driver.awaitIdle();
            assertTrue(api.recordedCalls().stream().anyMatch(c -> c.contains("INPUT_STRENGTH=1.8")));

            // Start & Hold Glide
            SwingUtilities.invokeAndWait(() -> panel.glideControlPanel().startStopButton().doClick());
            driver.awaitIdle();
            flushEdt();
            assertTrue(glide.snapshot().running());
            SwingUtilities.invokeAndWait(() -> panel.glideControlPanel().holdButton().doClick());
            flushEdt();
            assertTrue(glide.snapshot().holding());

            // 1-click Random Preset stops Prompt Glide, avoids repeating active preset, and respects Pin Roles
            assertFalse(panel.ladderPanel().randomPresetButton().isFocusable());
            assertTrue(panel.ladderPanel().randomPresetButton().isEnabled());
            String beforeRandom = api.status().state().promptId();
            SwingUtilities.invokeAndWait(() -> panel.ladderPanel().randomPresetButton().doClick());
            driver.awaitIdle();
            flushEdt();
            assertFalse(glide.snapshot().running());
            String afterRandom = api.status().state().promptId();
            assertFalse(afterRandom.isBlank());
            assertFalse(afterRandom.startsWith("glide_"));
            assertFalse(afterRandom.equals(beforeRandom), "Random preset should pick a different preset");

            // Creativity / Knob Glide start, hold, swap, and 1-click Profile recall
            assertFalse(panel.knobGlidePanel().startStopButton().isFocusable());
            assertFalse(panel.knobDeck().profileButton(MrtProfiles.TYPE2_SPACE).isFocusable());
            SwingUtilities.invokeAndWait(() -> panel.knobGlidePanel().startStopButton().doClick());
            driver.awaitIdle();
            flushEdt();
            assertTrue(panel.knobGlideEngine().snapshot().running());
            SwingUtilities.invokeAndWait(() -> panel.knobGlidePanel().holdButton().doClick());
            flushEdt();
            assertTrue(panel.knobGlideEngine().snapshot().holding());

            // Clicking Type-II Space profile stops Knob Glide and applies knobs + Auto roles
            SwingUtilities.invokeAndWait(() -> panel.knobDeck().profileButton(MrtProfiles.TYPE2_SPACE).doClick());
            driver.awaitIdle();
            flushEdt();
            assertFalse(panel.knobGlideEngine().snapshot().running());
            assertTrue(MrtProfiles.matches(api.status().state(), MrtProfiles.TYPE2_SPACE));

            // Clicking Peak / Shred profile restores B+D+K roles + +4 dB input gain
            SwingUtilities.invokeAndWait(() -> panel.knobDeck().profileButton(MrtProfiles.PEAK_SHRED).doClick());
            driver.awaitIdle();
            flushEdt();
            assertTrue(MrtProfiles.matches(api.status().state(), MrtProfiles.PEAK_SHRED));
            assertEquals(3, panel.activeRoles().size());

            // Swap From/To endpoints in KnobGlidePanel
            var fromBefore = panel.knobGlideEngine().fromProfile();
            var toBefore = panel.knobGlideEngine().toProfile();
            SwingUtilities.invokeAndWait(() -> panel.knobGlidePanel().swapButton().doClick());
            flushEdt();
            assertEquals(toBefore, panel.knobGlideEngine().fromProfile());
            assertEquals(fromBefore, panel.knobGlideEngine().toProfile());

            // Groove Lock from Type-II Space (Auto roles, Temp 1.18, Top-K 70, Coh 0.92) + running Prompt Glide:
            // holds running LFOs, locks Temp=0.68 / Top-K=10 / Coh=1.0 / k=6 / Role=3.6 + pins B+D+K,
            // then restores exact prior knobs, Auto roles, and resumes LFOs on unlock!
            assertFalse(panel.knobDeck().grooveLockButton().isFocusable());
            SwingUtilities.invokeAndWait(() -> panel.knobDeck().profileButton(MrtProfiles.TYPE2_SPACE).doClick());
            driver.awaitIdle();
            flushEdt();
            SwingUtilities.invokeAndWait(glide::start);
            driver.awaitIdle();
            flushEdt();
            assertTrue(glide.snapshot().running() && !glide.snapshot().holding());

            // Lock ON
            SwingUtilities.invokeAndWait(() -> panel.knobDeck().grooveLockButton().doClick());
            driver.awaitIdle();
            flushEdt();
            assertTrue(panel.isGrooveLockActive());
            assertTrue(glide.snapshot().holding());
            assertEquals(0.68, api.status().state().knobs().get(MrtKnob.TEMPERATURE), 1e-4);
            assertEquals(10.0, api.status().state().knobs().get(MrtKnob.TOP_K), 1e-4);
            assertEquals(1.00, api.status().state().knobs().get(MrtKnob.COHERENCE), 1e-4);
            assertEquals(6.0, api.status().state().knobs().get(MrtKnob.STYLE_RESOLUTION), 1e-4);
            assertEquals(3, api.status().state().roles().size());

            // Lock OFF -> restores exact prior knobs, Auto roles, and resumes LFO
            SwingUtilities.invokeAndWait(() -> panel.knobDeck().grooveLockButton().doClick());
            driver.awaitIdle();
            flushEdt();
            assertFalse(panel.isGrooveLockActive());
            assertFalse(glide.snapshot().holding());
            assertEquals(1.18, api.status().state().knobs().get(MrtKnob.TEMPERATURE), 1e-4);
            assertEquals(70.0, api.status().state().knobs().get(MrtKnob.TOP_K), 1e-4);
            assertEquals(0.92, api.status().state().knobs().get(MrtKnob.COHERENCE), 1e-4);
            assertEquals(2.0, api.status().state().knobs().get(MrtKnob.STYLE_RESOLUTION), 1e-4);
            assertTrue(api.status().state().roles().isEmpty(), "Expected Auto roles restored after Groove Lock off");

            // Also verify Groove Lock pauses & resumes a running KnobGlideEngine cleanly
            SwingUtilities.invokeAndWait(() -> panel.knobGlideEngine().start());
            driver.awaitIdle();
            flushEdt();
            assertTrue(panel.knobGlideEngine().snapshot().running() && !panel.knobGlideEngine().snapshot().holding());
            SwingUtilities.invokeAndWait(() -> panel.knobDeck().grooveLockButton().doClick());
            driver.awaitIdle();
            flushEdt();
            assertTrue(panel.knobGlideEngine().snapshot().holding());
            SwingUtilities.invokeAndWait(() -> panel.knobDeck().grooveLockButton().doClick());
            driver.awaitIdle();
            flushEdt();
            assertFalse(panel.knobGlideEngine().snapshot().holding());
            SwingUtilities.invokeAndWait(() -> panel.knobGlideEngine().stop());

            // Re-enable Smooth switch and verify clicking a different profile starts a smooth morph (transitioning=true)
            SwingUtilities.invokeAndWait(() -> panel.knobGlidePanel().smoothSwitchCheck().doClick());
            flushEdt();
            assertTrue(panel.knobGlideEngine().config().smoothTransitions());
            assertTrue(panel.knobGlidePanel().transitionSecSpinner().isEnabled());
            SwingUtilities.invokeAndWait(() -> panel.knobDeck().profileButton(MrtProfiles.LIVE_DEFAULT).doClick());
            flushEdt();
            assertTrue(panel.knobGlideEngine().snapshot().transitioning());
            SwingUtilities.invokeAndWait(() -> panel.knobGlideEngine().stop());

            // Host override for Random Prompt button fires custom callback instead of saved-preset randomizer
            var customHits = new java.util.concurrent.atomic.AtomicInteger();
            panel.setRandomPromptAction(customHits::incrementAndGet, "Custom Roulette randomizer");
            flushEdt();
            SwingUtilities.invokeAndWait(() -> panel.ladderPanel().randomPresetButton().doClick());
            assertEquals(1, customHits.get());
        } finally {
            // Closing panel must detach listeners WITHOUT closing host-owned driver or glideEngine
            panel.close();
            flushEdt();
            assertTrue(driver.submit(MrtApi::status), "MrtConsolePanel.close() must not close host MrtDriver");
            driver.awaitIdle();
            glide.stop();
            glide.close();
            driver.close();
        }
    }

    @Test
    void compactLayoutBuildsCleanlyAndHostOwnedKnobGlideSurvivesPanelClose(@TempDir Path emptyPresets)
            throws Exception {
        FakeMrtApi api = new FakeMrtApi();
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine glide = new GlideEngine(driver, () -> null, () -> 0.0, Runnable::run);
                KnobGlideEngine hostKnobGlide = new KnobGlideEngine(driver, () -> 0.0, Runnable::run)) {
            PresetStore store = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref.set(new MrtConsolePanel(
                    driver, store, glide, hostKnobGlide, MrtConsolePanel.LayoutMode.COMPACT, "", true)));
            try {
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();
                assertEquals(StatusLight.State.READY, ref.get().transportBar().statusLight().state());
                assertEquals(hostKnobGlide, ref.get().knobGlideEngine());
                // Collapsing Creativity Glide hides body cleanly
                SwingUtilities.invokeAndWait(() -> ref.get().knobGlidePanel().collapseToggleButton().doClick());
                flushEdt();
                assertFalse(ref.get().knobGlidePanel().collapseToggleButton().isSelected());
            } finally {
                ref.get().close();
            }
            // Host-owned KnobGlideEngine must remain usable after panel.close()
            hostKnobGlide.setConfig(hostKnobGlide.config().withSmoothTransitions(false));
            hostKnobGlide.applyProfile(MrtProfiles.TIGHT_POCKET);
            driver.awaitIdle();
            assertTrue(MrtProfiles.matches(api.status().state(), MrtProfiles.TIGHT_POCKET));
        }
    }

    @Test
    void smoothPresetSelectionDipsStyleStrengthSwapsPresetAndBloomsBack(@TempDir Path emptyPresets)
            throws Exception {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(100.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine glide = new GlideEngine(driver, () -> null, clock::get, Runnable::run);
                KnobGlideEngine knobGlide = new KnobGlideEngine(driver, clock::get, Runnable::run)) {
            PresetStore store = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref.set(new MrtConsolePanel(
                    driver, store, glide, knobGlide, MrtConsolePanel.LayoutMode.COMPACT, "", true)));
            MrtConsolePanel panel = ref.get();
            try {
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();

                // Seed live Style Strength = 1.40, Smooth switch ON, and opt in to Style dip
                assertFalse(panel.isPresetStyleDipEnabled(), "Style Strength dip must default to OFF");
                panel.setPresetStyleDipEnabled(true);
                assertEquals(0.4, MrtConsolePanel.PRESET_DIP_STYLE_FLOOR, 1e-9);
                assertEquals(
                        MrtKnob.STYLE_STRENGTH.atStep(
                                MrtKnob.STYLE_STRENGTH.toStep(MrtConsolePanel.PRESET_DIP_STYLE_FLOOR)),
                        MrtConsolePanel.PRESET_DIP_STYLE_FLOOR,
                        1e-9);
                driver.submit(a -> a.knobs(java.util.Map.of(MrtKnob.STYLE_STRENGTH, 1.40)));
                driver.awaitIdle();
                flushEdt();
                String beforePreset = api.status().state().promptId();
                assertTrue(glide.config().smoothTransitions());

                // Trigger built-in Random preset selection -> dips Style Strength first before swapping!
                SwingUtilities.invokeAndWait(() -> panel.ladderPanel().randomPresetButton().doClick());
                flushEdt();
                assertTrue(knobGlide.snapshot().transitioning());
                assertEquals(beforePreset, api.status().state().promptId(),
                        "Preset must wait for Style Strength dip trough before swapping");

                // Mid-dip (t + 1.0s): Style Strength gliding smoothly down toward 0.35
                clock.set(101.0);
                knobGlide.tick();
                driver.awaitIdle();
                flushEdt();
                double midDipStyle = api.status().state().knobs().get(MrtKnob.STYLE_STRENGTH);
                assertTrue(midDipStyle < 1.35 && midDipStyle > 0.35, "Expected mid-dip style, got " + midDipStyle);
                assertEquals(beforePreset, api.status().state().promptId());

                // Bottom of dip (t + 2.2s): reaches 0.35, swaps preset cleanly, starts bloom back to 1.40!
                clock.set(102.2);
                knobGlide.tick();
                driver.awaitIdle();
                flushEdt();
                driver.awaitIdle();
                flushEdt();
                String afterPreset = api.status().state().promptId();
                assertFalse(afterPreset.isBlank());
                assertFalse(afterPreset.equals(beforePreset));
                assertTrue(knobGlide.snapshot().transitioning(), "Expected Style Strength bloom after swap");

                // End of bloom (t + 6.5s): Style Strength restored cleanly back to 1.40!
                clock.set(106.5);
                knobGlide.tick();
                driver.awaitIdle();
                flushEdt();
                assertFalse(knobGlide.snapshot().transitioning());
                assertEquals(1.40, api.status().state().knobs().get(MrtKnob.STYLE_STRENGTH), 0.02);
            } finally {
                panel.close();
                flushEdt();
            }
        }
    }

    @Test
    void captureAndRestoreSnapshotPersistsAllSettingsAcrossRestartAndExcludesIoOffset(@TempDir Path dir)
            throws Exception {
        Path emptyPresets = dir.resolve("presets");
        Path snapshotFile = dir.resolve("session.json");
        MrtConsoleSnapshot captured;

        // ---- Session 1: configure everything, then capture snapshot ----
        FakeMrtApi api1 = new FakeMrtApi();
        try (MrtDriver driver1 = new MrtDriver(api1, Runnable::run);
                GlideEngine glide1 = new GlideEngine(driver1, () -> null, () -> 0.0, Runnable::run);
                KnobGlideEngine knobGlide1 = new KnobGlideEngine(driver1, () -> 0.0, Runnable::run)) {
            PresetStore store1 = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref1 = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref1.set(new MrtConsolePanel(
                    driver1, store1, glide1, knobGlide1, MrtConsolePanel.LayoutMode.COMPACT, "", true)));
            MrtConsolePanel p1 = ref1.get();
            try {
                driver1.submit(MrtApi::status);
                driver1.awaitIdle();
                flushEdt();

                // Pick 2nd model, Auto roles, custom knobs + distinct I/O offset, preset, and custom LFOs
                String secondModel = api1.status().state().localModels().get(1);
                driver1.submit(a -> {
                    a.selectModel(secondModel);
                    a.selectPreset("pocket_gain_peak", java.util.Set.of());
                    return a.knobs(java.util.Map.of(
                            MrtKnob.TEMPERATURE, 1.08,
                            MrtKnob.TOP_K, 45.0,
                            MrtKnob.IO_OFFSET_FRAMES, 3.5));
                });
                driver1.awaitIdle();
                flushEdt();

                SwingUtilities.invokeAndWait(() -> {
                    glide1.setConfig(GlideConfig.DEFAULT
                            .withShape(LfoShape.SINE)
                            .withPeriodSec(95.0)
                            .withPinRoles(false)
                            .withSmoothTransitions(false)
                            .withTransitionSec(9.0));
                    knobGlide1.setEndpoints(MrtProfiles.DYNAMIC_JAM, MrtProfiles.PEAK_SHRED);
                    knobGlide1.setConfig(KnobGlideConfig.DEFAULT
                            .withShape(LfoShape.TRIANGLE)
                            .withPeriodSec(55.0)
                            .withSwitchRoles(false)
                            .withTransitionSec(10.0));
                    p1.ladderPanel().selectLadderById("ambient_soaring_arc");
                    glide1.setLadder(store1.ladders().isEmpty()
                            ? PresetStore.demoLadders().get(1)
                            : store1.ladders().get(1));
                    p1.knobGlidePanel().setExpanded(false);
                    p1.knobDeck().setAdvancedExpanded(true);
                });
                flushEdt();

                captured = p1.captureSnapshot();
                captured.saveToFile(snapshotFile);
            } finally {
                p1.close();
                flushEdt();
            }
        }

        // ---- Session 2: boot fresh panel with different hardware I/O offset, restore BEFORE connect ----
        MrtConsoleSnapshot loaded = MrtConsoleSnapshot.loadFromFile(snapshotFile).orElseThrow();
        FakeMrtApi api2 = new FakeMrtApi();
        api2.knobs(java.util.Map.of(MrtKnob.IO_OFFSET_FRAMES, 1.75));
        try (MrtDriver driver2 = new MrtDriver(api2, Runnable::run);
                GlideEngine glide2 = new GlideEngine(driver2, () -> null, () -> 0.0, Runnable::run);
                KnobGlideEngine knobGlide2 = new KnobGlideEngine(driver2, () -> 0.0, Runnable::run)) {
            PresetStore store2 = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref2 = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref2.set(new MrtConsolePanel(
                    driver2, store2, glide2, knobGlide2, MrtConsolePanel.LayoutMode.COMPACT, "", true)));
            MrtConsolePanel p2 = ref2.get();
            try {
                // Restore BEFORE Hello A2A connects: local UI/LFO state restores immediately!
                p2.restoreSnapshot(loaded, true);
                flushEdt();

                assertEquals(LfoShape.SINE, glide2.config().shape());
                assertEquals(95.0, glide2.config().periodSec(), 1e-6);
                assertFalse(glide2.config().pinRoles());
                assertFalse(glide2.config().smoothTransitions());
                assertEquals(9.0, glide2.config().transitionSec(), 1e-6);
                assertEquals("ambient_soaring_arc", glide2.ladder().id());

                assertEquals(MrtProfiles.DYNAMIC_JAM, knobGlide2.fromProfile());
                assertEquals(MrtProfiles.PEAK_SHRED, knobGlide2.toProfile());
                assertEquals(LfoShape.TRIANGLE, knobGlide2.config().shape());
                assertEquals(55.0, knobGlide2.config().periodSec(), 1e-6);
                assertFalse(knobGlide2.config().switchRoles());
                assertEquals(10.0, knobGlide2.config().transitionSec(), 1e-6);
                assertFalse(p2.knobGlidePanel().isExpanded());
                assertTrue(p2.knobDeck().isAdvancedExpanded());
                assertFalse(glide2.snapshot().running());
                assertFalse(knobGlide2.snapshot().running());

                // Now simulate Hello A2A connecting -> pending remote restore fires in order!
                driver2.submit(MrtApi::status);
                driver2.awaitIdle();
                flushEdt();
                driver2.awaitIdle();
                flushEdt();
                driver2.awaitIdle();
                flushEdt();

                var st2 = api2.status().state();
                assertEquals(loaded.modelName(), st2.model());
                assertEquals("pocket_gain_peak", st2.promptId());
                assertEquals(1.08, st2.knobs().get(MrtKnob.TEMPERATURE), 1e-4);
                assertEquals(45.0, st2.knobs().get(MrtKnob.TOP_K), 1e-4);
                assertTrue(st2.roles().isEmpty(), "Expected Auto roles restored");
                assertEquals(1.75, st2.knobs().get(MrtKnob.IO_OFFSET_FRAMES), 1e-4,
                        "Hardware I/O Offset must NEVER be overwritten by restored snapshot");
            } finally {
                p2.close();
                flushEdt();
            }
        }
    }

    @Test
    void grooveLockReleaseInterruptedByManualEditStillUnHoldsLfos(@TempDir Path emptyPresets) throws Exception {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(100.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine glide = new GlideEngine(driver, () -> null, clock::get, Runnable::run);
                KnobGlideEngine knobGlide = new KnobGlideEngine(driver, clock::get, Runnable::run)) {
            PresetStore store = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref.set(new MrtConsolePanel(
                    driver, store, glide, knobGlide, MrtConsolePanel.LayoutMode.COMPACT, "", true)));
            MrtConsolePanel panel = ref.get();
            try {
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();

                // Seed live knobs far from Groove Lock (Temp 1.18) with Smooth switch ON (6 s ramp)
                driver.submit(a -> a.knobs(java.util.Map.of(
                        MrtKnob.TEMPERATURE, 1.18,
                        MrtKnob.TOP_K, 70.0,
                        MrtKnob.COHERENCE, 0.92,
                        MrtKnob.STYLE_RESOLUTION, 2.0,
                        MrtKnob.ROLE_STRENGTH, 1.20)));
                driver.awaitIdle();
                flushEdt();

                // Start both LFOs
                SwingUtilities.invokeAndWait(() -> {
                    glide.start();
                    knobGlide.start();
                });
                driver.awaitIdle();
                flushEdt();
                assertTrue(glide.snapshot().running() && !glide.snapshot().holding());
                assertTrue(knobGlide.snapshot().running() && !knobGlide.snapshot().holding());

                // Engage Groove Lock -> holds both LFOs and starts smooth engage ramp
                SwingUtilities.invokeAndWait(() -> panel.knobDeck().grooveLockButton().doClick());
                driver.awaitIdle();
                flushEdt();
                assertTrue(panel.isGrooveLockActive());
                assertTrue(glide.snapshot().holding());
                assertTrue(knobGlide.snapshot().holding());

                // Finish engage ramp
                clock.set(107.0);
                knobGlide.tick();
                driver.awaitIdle();
                flushEdt();

                // Release Groove Lock -> starts smooth release ramp while LFOs wait to un-hold
                SwingUtilities.invokeAndWait(() -> panel.knobDeck().grooveLockButton().doClick());
                flushEdt();
                assertFalse(panel.isGrooveLockActive());
                assertTrue(knobGlide.snapshot().transitioning());

                // Interrupt the release ramp mid-way with a manual knob edit (R11)
                clock.set(109.0);
                knobGlide.notifyManualKnobEdit(MrtKnob.TEMPERATURE, 1.10);
                flushEdt();

                assertFalse(knobGlide.snapshot().transitioning());
                assertFalse(glide.snapshot().holding(),
                        "Interrupted Groove Lock release must still un-hold Prompt Glide LFO (R11)");
                assertFalse(knobGlide.snapshot().holding(),
                        "Interrupted Groove Lock release must still un-hold Knob Glide LFO (R11)");
            } finally {
                panel.close();
                flushEdt();
            }
        }
    }

    @Test
    void presetClickWithSmoothSwitchOnDispatchesDirectlyByDefault(@TempDir Path emptyPresets) throws Exception {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<Double> clock = new AtomicReference<>(100.0);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine glide = new GlideEngine(driver, () -> null, clock::get, Runnable::run);
                KnobGlideEngine knobGlide = new KnobGlideEngine(driver, clock::get, Runnable::run)) {
            PresetStore store = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref.set(new MrtConsolePanel(
                    driver, store, glide, knobGlide, MrtConsolePanel.LayoutMode.COMPACT, "", true)));
            MrtConsolePanel panel = ref.get();
            try {
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();

                driver.submit(a -> a.knobs(java.util.Map.of(MrtKnob.STYLE_STRENGTH, 1.40)));
                driver.awaitIdle();
                flushEdt();
                String beforePreset = api.status().state().promptId();
                assertTrue(glide.config().smoothTransitions());
                assertFalse(panel.isPresetStyleDipEnabled());

                // With dip off by default, clicking preset dispatches directly with no Style dip ramp
                SwingUtilities.invokeAndWait(() -> panel.ladderPanel().randomPresetButton().doClick());
                driver.awaitIdle();
                flushEdt();

                String afterPreset = api.status().state().promptId();
                assertFalse(afterPreset.isBlank());
                assertFalse(afterPreset.equals(beforePreset),
                        "Preset click with dip off by default must dispatch immediately");
                assertFalse(knobGlide.snapshot().transitioning(),
                        "Preset click with dip off by default must not start a Style Strength dip");
                assertEquals(1.40, api.status().state().knobs().get(MrtKnob.STYLE_STRENGTH), 1e-4);
            } finally {
                panel.close();
                flushEdt();
            }
        }
    }

    @Test
    void ladderPanelDoesNotShowRouletteMorphSlotAsActiveLadderRung(@TempDir Path emptyPresets) throws Exception {
        FakeMrtApi api = new FakeMrtApi();
        api.registerPreset(new com.mrt3.control.model.MrtPreset(
                "glide_roulette_morph_a",
                "Gliding -> Roulette: Madhuvan (1/6)",
                java.util.EnumSet.allOf(MrtRole.class),
                false,
                true));
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine glide = new GlideEngine(driver, () -> null, () -> 0.0, Runnable::run);
                KnobGlideEngine knobGlide = new KnobGlideEngine(driver, () -> 0.0, Runnable::run)) {
            PresetStore store = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref.set(new MrtConsolePanel(
                    driver, store, glide, knobGlide, MrtConsolePanel.LayoutMode.COMPACT, "", true)));
            MrtConsolePanel panel = ref.get();
            try {
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();

                // Click Quiet rung so ladder has a known active rung label
                SwingUtilities.invokeAndWait(() -> panel.ladderPanel().rungPads().get(0).doClick());
                driver.awaitIdle();
                flushEdt();
                assertTrue(panel.ladderPanel().rungPads().get(0).isActive());

                // Now bridge reports a roulette morph slot live
                driver.submit(a -> a.selectPreset("glide_roulette_morph_a", null));
                driver.awaitIdle();
                flushEdt();

                for (var pad : panel.ladderPanel().rungPads()) {
                    assertFalse(pad.isActive(),
                            "Roulette morph slot must not highlight ladder rung " + pad.rung.label());
                }
                String lbl = panel.ladderPanel().activePromptLabelText();
                assertTrue(lbl.contains("Gliding -> Roulette:"),
                        "Expected roulette morph title, got: " + lbl);
                assertFalse(lbl.contains("Quiet"),
                        "Roulette morph slot must not be labeled as ladder rung Quiet: " + lbl);
            } finally {
                panel.close();
                flushEdt();
            }
        }
    }

    @Test
    void externalPromptTakeoverStopsGlideAndConsolePresetClickUsesOwnerAndKeepRoles(@TempDir Path emptyPresets)
            throws Exception {
        FakeMrtApi api = new FakeMrtApi();
        api.roles(java.util.Set.of()); // Auto roles on bridge
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine glide = new GlideEngine(driver, () -> null, () -> 0.0, Runnable::run);
                KnobGlideEngine knobGlide = new KnobGlideEngine(driver, () -> 0.0, Runnable::run)) {
            PresetStore store = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref.set(new MrtConsolePanel(
                    driver, store, glide, knobGlide, MrtConsolePanel.LayoutMode.COMPACT, "", true)));
            MrtConsolePanel panel = ref.get();
            try {
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();

                // Start glide, then call beginExternalPromptTakeover() -> stops GlideEngine cleanly
                SwingUtilities.invokeAndWait(glide::start);
                driver.awaitIdle();
                flushEdt();
                assertTrue(glide.snapshot().running());

                SwingUtilities.invokeAndWait(panel::beginExternalPromptTakeover);
                flushEdt();
                assertFalse(glide.snapshot().running(),
                        "beginExternalPromptTakeover() must stop GlideEngine (F4 item 6)");

                // Console preset click sends owner=console-preset and roles=keep (preserving Auto roles)
                SwingUtilities.invokeAndWait(() -> panel.ladderPanel().randomPresetButton().doClick());
                driver.awaitIdle();
                flushEdt();
                assertEquals("console-preset", api.status().promptOwner());
                assertTrue(api.status().state().roles().isEmpty(),
                        "Console preset click with Pin Roles on must send roles=keep and preserve Auto roles");
                assertTrue(api.recordedCalls().stream().anyMatch(
                        c -> c.contains("roles=keep") && c.contains("owner=console-preset")));
            } finally {
                panel.close();
                flushEdt();
            }
        }
    }

    @Test
    void captureSnapshotDuringPendingRestoreReturnsPendingRemoteState(@TempDir Path emptyPresets)
            throws Exception {
        // WP5.1 / Review 3 R3
        FakeMrtApi api = new FakeMrtApi();
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine glide = new GlideEngine(driver, () -> null, () -> 0.0, Runnable::run);
                KnobGlideEngine knobGlide = new KnobGlideEngine(driver, () -> 0.0, Runnable::run)) {
            PresetStore store = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref.set(new MrtConsolePanel(
                    driver, store, glide, knobGlide, MrtConsolePanel.LayoutMode.COMPACT, "", true)));
            MrtConsolePanel panel = ref.get();
            try {
                // Connect initially so lastConnectedState holds old values (model 0, groove preset, Temp 1.0, B+D+K)
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();

                // Go offline (simulating Hello A2A closed or mid-model-switch)
                api.setConnected(false);
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();

                MrtConsoleSnapshot target = new MrtConsoleSnapshot(
                        MrtConsoleSnapshot.CURRENT_SCHEMA_VERSION,
                        "mrt3_base_a2a_b8",
                        "pocket_gain",
                        "pocket_gain_peak",
                        "",
                        true,
                        GlideConfig.DEFAULT,
                        MrtProfiles.TIGHT_POCKET.id(),
                        MrtProfiles.TYPE2_SPACE.id(),
                        KnobGlideConfig.DEFAULT,
                        java.util.Map.of("temperature", 1.14, "top_k", 55.0),
                        java.util.List.of(), // Auto roles
                        true,
                        false);

                panel.restoreSnapshot(target, true);
                flushEdt();

                // Capture while restore is still pending -> MUST return pending target, NOT old lastConnectedState
                MrtConsoleSnapshot captured = panel.captureSnapshot();
                assertEquals("mrt3_base_a2a_b8", captured.modelName());
                assertEquals("pocket_gain_peak", captured.presetId());
                assertEquals(1.14, captured.knobs().get("temperature"), 1e-4);
                assertEquals(55.0, captured.knobs().get("top_k"), 1e-4);
                assertEquals(java.util.List.of(), captured.roles());
            } finally {
                panel.close();
                flushEdt();
            }
        }
    }

    @Test
    void restoreBatchReportsMissingPresetAndUsesRestoreOwner(@TempDir Path emptyPresets) throws Exception {
        // WP5.3 & WP5.6
        FakeMrtApi api = new FakeMrtApi();
        api.setRejectUnknownPresets(true);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine glide = new GlideEngine(driver, () -> null, () -> 0.0, Runnable::run);
                KnobGlideEngine knobGlide = new KnobGlideEngine(driver, () -> 0.0, Runnable::run)) {
            PresetStore store = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref.set(new MrtConsolePanel(
                    driver, store, glide, knobGlide, MrtConsolePanel.LayoutMode.COMPACT, "", true)));
            MrtConsolePanel panel = ref.get();
            try {
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();

                MrtConsoleSnapshot snap = new MrtConsoleSnapshot(
                        MrtConsoleSnapshot.CURRENT_SCHEMA_VERSION,
                        api.status().state().model(),
                        "pocket_gain",
                        "deleted_missing_preset",
                        "",
                        true,
                        GlideConfig.DEFAULT,
                        MrtProfiles.TIGHT_POCKET.id(),
                        MrtProfiles.TYPE2_SPACE.id(),
                        KnobGlideConfig.DEFAULT,
                        java.util.Map.of("temperature", 1.12),
                        java.util.List.of("bass", "drums"),
                        true,
                        false);

                panel.restoreSnapshot(snap, false);
                flushEdt();
                driver.awaitIdle();
                flushEdt();

                assertEquals("restore", api.status().promptOwner(),
                        "Restore batch must take ownership with owner='restore' (WP5.6)");
                String statusText = panel.transportBar().statusLabel().getText();
                assertTrue(statusText.contains("deleted_missing_preset")
                                || statusText.toLowerCase().contains("not applied")
                                || statusText.toLowerCase().contains("failed"),
                        "Missing preset during restore must be reported visibly, got: " + statusText);
            } finally {
                panel.close();
                flushEdt();
            }
        }
    }

    @Test
    void captureSnapshotWhileGrooveLockEngagedStoresPreLockValues(@TempDir Path emptyPresets)
            throws Exception {
        // WP5.4 / Review 2 silent failure 4
        FakeMrtApi api = new FakeMrtApi();
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine glide = new GlideEngine(driver, () -> null, () -> 0.0, Runnable::run);
                KnobGlideEngine knobGlide = new KnobGlideEngine(driver, () -> 0.0, Runnable::run)) {
            PresetStore store = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref.set(new MrtConsolePanel(
                    driver, store, glide, knobGlide, MrtConsolePanel.LayoutMode.COMPACT, "", true)));
            MrtConsolePanel panel = ref.get();
            try {
                knobGlide.setConfig(knobGlide.config().withSmoothTransitions(false));
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();

                // Apply Type-II Space (Temp 1.18, Top-K 70, Coh 0.92, k=2, Role 1.2, Auto roles)
                SwingUtilities.invokeAndWait(() -> panel.knobDeck().profileButton(MrtProfiles.TYPE2_SPACE).doClick());
                driver.awaitIdle();
                flushEdt();

                // Engage Groove Lock (live state becomes Temp 0.68, Top-K 10, Coh 1.0, k=6, Role 3.6, B+D+K)
                SwingUtilities.invokeAndWait(() -> panel.knobDeck().grooveLockButton().doClick());
                driver.awaitIdle();
                flushEdt();
                assertTrue(panel.isGrooveLockActive());
                assertEquals(0.68, api.status().state().knobs().get(MrtKnob.TEMPERATURE), 1e-4);

                // Snapshot captured during Groove Lock MUST store the pre-lock Type-II Space values!
                MrtConsoleSnapshot snap = panel.captureSnapshot();
                assertEquals(1.18, snap.knobs().get("temperature"), 1e-4);
                assertEquals(70.0, snap.knobs().get("top_k"), 1e-4);
                assertEquals(0.92, snap.knobs().get("coherence"), 1e-4);
                assertEquals(2.0, snap.knobs().get("style_resolution"), 1e-4);
                assertEquals(1.20, snap.knobs().get("role_strength"), 1e-4);
                assertEquals(java.util.List.of(), snap.roles(),
                        "Snapshot during Groove Lock must preserve pre-lock Auto roles");
            } finally {
                panel.close();
                flushEdt();
            }
        }
    }

    @Test
    void pendingRestoreExpiresAfter60sOfflineWithVisibleMessageAndClearsOnUserAndLadderActions(
            @TempDir Path emptyPresets) throws Exception {
        // WP5.2 / Review 3 R4
        FakeMrtApi api = new FakeMrtApi();
        var clockNanos = new java.util.concurrent.atomic.AtomicLong(1_000_000_000L);
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine glide = new GlideEngine(driver, () -> null, () -> 0.0, Runnable::run);
                KnobGlideEngine knobGlide = new KnobGlideEngine(driver, () -> 0.0, Runnable::run)) {
            PresetStore store = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref.set(new MrtConsolePanel(
                    driver, store, glide, knobGlide, MrtConsolePanel.LayoutMode.COMPACT, "", true, clockNanos::get)));
            MrtConsolePanel panel = ref.get();
            try {
                // Seed initial connected state
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();
                String originalPreset = api.status().state().promptId();

                MrtConsoleSnapshot target = new MrtConsoleSnapshot(
                        MrtConsoleSnapshot.CURRENT_SCHEMA_VERSION,
                        api.status().state().model(),
                        "pocket_gain",
                        "pocket_gain_peak",
                        "",
                        true,
                        GlideConfig.DEFAULT,
                        MrtProfiles.TIGHT_POCKET.id(),
                        MrtProfiles.TYPE2_SPACE.id(),
                        KnobGlideConfig.DEFAULT,
                        java.util.Map.of("temperature", 1.16),
                        java.util.List.of(),
                        true,
                        false);

                // 1. Go offline, queue restore, advance clock 60s -> expires with visible status message
                api.setConnected(false);
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();

                panel.restoreSnapshot(target, false);
                flushEdt();

                clockNanos.addAndGet(60_000_000_000L);
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();
                assertTrue(panel.transportBar().statusLabel().getText().toLowerCase().contains("expired"),
                        "Expected visible 60s offline expiry message, got: "
                                + panel.transportBar().statusLabel().getText());

                // Reconnect after expiry -> stale restore MUST NOT apply!
                api.setConnected(true);
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();
                assertEquals(originalPreset, api.status().state().promptId());

                // 2. Verify every user action & ladder rung push clears a pending restore
                java.util.List<Runnable> clearActions = java.util.List.of(
                        // User preset action
                        () -> panel.ladderPanel().randomPresetButton().doClick(),
                        // User text prompt action
                        () -> {
                            panel.ladderPanel().textPromptField().setText("funky clav");
                            panel.ladderPanel().sendPromptButton().doClick();
                        },
                        // User knob action
                        () -> {
                            var s = panel.knobDeck().sliderFor(MrtKnob.TEMPERATURE);
                            s.setValue(MrtKnob.TEMPERATURE.toStep(1.02));
                        },
                        // User role action
                        () -> panel.knobDeck().roleButton(MrtRole.BASS).doClick(),
                        // Ladder rung push (even directly on GlideEngine!)
                        () -> glide.jumpToRung(0));

                for (int i = 0; i < clearActions.size(); i++) {
                    // Start connected so controls are enabled, simulate loading=true so restore stays pending
                    api.setLoading(true);
                    driver.submit(MrtApi::status);
                    driver.awaitIdle();
                    flushEdt();

                    panel.restoreSnapshot(target, false);
                    flushEdt();
                    assertEquals("pocket_gain_peak", panel.captureSnapshot().presetId(),
                            "Restore should be pending before clear action #" + i);

                    Runnable act = clearActions.get(i);
                    SwingUtilities.invokeAndWait(act);
                    driver.awaitIdle();
                    flushEdt();

                    // Finish loading -> cleared restore must NOT overwrite current state with Temp 1.16!
                    api.setLoading(false);
                    driver.submit(MrtApi::status);
                    driver.awaitIdle();
                    flushEdt();
                    assertFalse(
                            Math.abs(api.status().state().knobs().get(MrtKnob.TEMPERATURE) - 1.16) < 1e-4,
                            "Pending restore must be cleared by action #" + i);
                }
            } finally {
                panel.close();
                flushEdt();
            }
        }
    }
}
