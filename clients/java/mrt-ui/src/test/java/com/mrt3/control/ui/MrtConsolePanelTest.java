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
import com.mrt3.control.glide.GlideEngine;
import com.mrt3.control.model.MrtKnob;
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

            // Click Live Defaults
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
    void compactLayoutBuildsCleanly(@TempDir Path emptyPresets) throws Exception {
        FakeMrtApi api = new FakeMrtApi();
        try (MrtDriver driver = new MrtDriver(api, Runnable::run);
                GlideEngine glide = new GlideEngine(driver, () -> null, () -> 0.0, Runnable::run)) {
            PresetStore store = new PresetStore(emptyPresets);
            AtomicReference<MrtConsolePanel> ref = new AtomicReference<>();
            SwingUtilities.invokeAndWait(() -> ref.set(new MrtConsolePanel(
                    driver, store, glide, MrtConsolePanel.LayoutMode.COMPACT, "", true)));
            try {
                driver.submit(MrtApi::status);
                driver.awaitIdle();
                flushEdt();
                assertEquals(StatusLight.State.READY, ref.get().transportBar().statusLight().state());
            } finally {
                ref.get().close();
            }
        }
    }
}
