package com.mrt3.control.ui;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;
import java.util.Set;
import java.util.concurrent.atomic.AtomicReference;

import javax.swing.SwingUtilities;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.mrt3.control.api.FakeMrtApi;
import com.mrt3.control.api.MrtApi;
import com.mrt3.control.api.MrtDriver;
import com.mrt3.control.glide.GlideEngine;
import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.preset.PresetStore;

class MrtConsolePanelTest {

    @Test
    void consoleDrivesTransportLiveDefaultsBlindAbRungsAndGlide(@TempDir Path emptyPresets) throws Exception {
        FakeMrtApi api = new FakeMrtApi();
        AtomicReference<MrtConsolePanel> panelRef = new AtomicReference<>();

        MrtDriver driver = new MrtDriver(api, Runnable::run);
        PresetStore store = new PresetStore(emptyPresets);
        GlideEngine glide = new GlideEngine(
                driver,
                () -> panelRef.get() == null ? Set.of() : panelRef.get().activeRoles(),
                () -> 0.0,
                Runnable::run);

        SwingUtilities.invokeAndWait(() -> {
            MrtConsolePanel p = new MrtConsolePanel(
                    driver, store, glide, MrtConsolePanel.LayoutMode.FULL, "", true);
            panelRef.set(p);
        });

        MrtConsolePanel panel = panelRef.get();
        try {
            // Poll initial state
            driver.submit(MrtApi::status);
            driver.awaitIdle();
            assertEquals(StatusLight.State.READY, panel.transportBar().statusLight().state());

            // Click Play
            SwingUtilities.invokeAndWait(() -> panel.transportBar().playButton().doClick());
            driver.awaitIdle();
            assertTrue(api.recordedCalls().contains("play"));

            // Click Live Defaults
            SwingUtilities.invokeAndWait(() -> panel.transportBar().liveDefaultsButton().doClick());
            driver.awaitIdle();
            assertTrue(api.recordedCalls().stream().anyMatch(c -> c.startsWith("knobs:") && c.contains("STYLE_RESOLUTION=4.0")));

            // Toggle Blind A/B and verify name hiding + reveal
            SwingUtilities.invokeAndWait(() -> panel.transportBar().blindToggleButton().doClick());
            driver.awaitIdle();
            assertTrue(panel.transportBar().isBlindActive());
            assertFalse(panel.transportBar().isBlindRevealed());
            assertTrue(panel.transportBar().blindAButton().getText().contains("Model A"));

            SwingUtilities.invokeAndWait(() -> panel.transportBar().revealButton().doClick());
            assertTrue(panel.transportBar().isBlindRevealed());
            assertTrue(panel.transportBar().blindAButton().getText().startsWith("A: "));

            // Click Peak rung (index 2 on demo Dynamic Pocket Gain Ladder) with pinned roles
            assertEquals(3, panel.ladderPanel().rungPads().size());
            SwingUtilities.invokeAndWait(() -> panel.ladderPanel().rungPads().get(2).doClick());
            driver.awaitIdle();
            assertTrue(api.recordedCalls().stream().anyMatch(c -> c.contains("preset:pocket_gain_peak")));

            // Drag Input Strength slider -> coalesced send
            SwingUtilities.invokeAndWait(() -> {
                var slider = panel.knobDeck().sliderFor(MrtKnob.INPUT_STRENGTH);
                slider.setValue(MrtKnob.INPUT_STRENGTH.toStep(1.5));
            });
            driver.awaitIdle();
            assertTrue(api.recordedCalls().stream().anyMatch(c -> c.contains("INPUT_STRENGTH=1.5")));

            // Start & Hold Glide
            SwingUtilities.invokeAndWait(() -> panel.glideControlPanel().startStopButton().doClick());
            driver.awaitIdle();
            assertTrue(glide.snapshot().running());
            SwingUtilities.invokeAndWait(() -> panel.glideControlPanel().holdButton().doClick());
            assertTrue(glide.snapshot().holding());
        } finally {
            panel.close();
        }
    }
}
