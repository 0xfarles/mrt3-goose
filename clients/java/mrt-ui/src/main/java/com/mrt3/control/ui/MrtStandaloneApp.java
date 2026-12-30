package com.mrt3.control.ui;

import java.awt.Dimension;
import java.awt.event.WindowAdapter;
import java.awt.event.WindowEvent;
import java.io.IOException;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import java.util.concurrent.atomic.AtomicReference;

import javax.swing.JFrame;
import javax.swing.SwingUtilities;
import javax.swing.WindowConstants;

import com.mrt3.control.api.FakeMrtApi;
import com.mrt3.control.api.HttpMrtApi;
import com.mrt3.control.api.MrtApi;
import com.mrt3.control.api.MrtDriver;
import com.mrt3.control.bridge.MrtBridgeServer;
import com.mrt3.control.glide.GlideEngine;
import com.mrt3.control.model.MrtConsoleSnapshot;
import com.mrt3.control.preset.PresetStore;

/**
 * Standalone desktop launcher for {@link MrtConsolePanel}.
 *
 * <p>CLI flags:
 * <ul>
 *   <li>{@code --fake} — offline simulator (no Hello A2A required)</li>
 *   <li>{@code --no-bridge} — connect to an already-running bridge on :62422</li>
 *   <li>{@code --compact} — vertical dock layout preview</li>
 *   <li>{@code --app-path <path>} — explicit path to {@code MRT3 - Hello A2A.app}</li>
 *   <li>{@code --presets-dir <path>} — custom {@code a2a_presets/} directory</li>
 * </ul>
 */
public final class MrtStandaloneApp {

    private MrtStandaloneApp() {
    }

    public static void main(String[] args) {
        List<String> flags = args == null ? List.of() : List.of(args);
        boolean fake = flags.contains("--fake");
        boolean noBridge = flags.contains("--no-bridge");
        boolean compact = flags.contains("--compact");
        String appPath = flagValue(flags, "--app-path");
        String presetsDirArg = flagValue(flags, "--presets-dir");

        Path presetsDir = presetsDirArg != null
                ? Path.of(presetsDirArg)
                : PresetStore.defaultHelloA2aPresetsDir();

        MrtBridgeServer bridge = null;
        String bridgeNote = "";
        MrtApi api;

        if (fake) {
            api = new FakeMrtApi();
            System.out.println("--fake mode: offline MRT3 simulator active (no Hello A2A needed).");
        } else {
            api = new HttpMrtApi();
            if (!noBridge) {
                try {
                    Path uiDir = MrtBridgeServer.findHelloA2aUi(appPath);
                    if (uiDir == null) {
                        bridgeNote = "Hello A2A.app not found (pass --app-path)";
                        System.err.println(bridgeNote);
                    } else {
                        bridge = new MrtBridgeServer(uiDir);
                        bridge.start();
                        System.out.println("MRT bridge listening on " + bridge.baseUrl()
                                + " (ui=" + uiDir + "). Open Hello A2A now.");
                    }
                } catch (IOException e) {
                    bridgeNote = "Port " + MrtBridgeServer.DEFAULT_PORT + " busy (using existing bridge)";
                    System.out.println(bridgeNote + ": " + e.getMessage());
                }
            }
        }

        MrtBridgeServer finalBridge = bridge;
        String finalBridgeNote = bridgeNote;

        SwingUtilities.invokeLater(() -> {
            ThemeSupport.installStandaloneTheme();
            MrtDriver driver = new MrtDriver(api, SwingUtilities::invokeLater);
            PresetStore store = new PresetStore(presetsDir);
            AtomicReference<MrtConsolePanel> panelRef = new AtomicReference<>();
            GlideEngine glide = new GlideEngine(
                    driver,
                    () -> {
                        MrtConsolePanel p = panelRef.get();
                        return p == null ? null : p.activeRoles();
                    },
                    SwingUtilities::invokeLater);

            MrtConsolePanel.LayoutMode mode = compact
                    ? MrtConsolePanel.LayoutMode.COMPACT
                    : MrtConsolePanel.LayoutMode.FULL;
            MrtConsolePanel console = new MrtConsolePanel(
                    driver, store, glide, mode, finalBridgeNote, fake);
            panelRef.set(console);

            Path sessionFile = Paths.get(System.getProperty("user.home"), ".mrt3-console", "last_session.json");
            if (!fake) {
                MrtConsoleSnapshot.loadFromFile(sessionFile)
                        .ifPresent(snap -> console.restoreSnapshot(snap, true));
            }

            JFrame frame = new JFrame(fake
                    ? "MRT3 Live Console [SIMULATOR]"
                    : "MRT3 Live Console");
            frame.setDefaultCloseOperation(WindowConstants.DISPOSE_ON_CLOSE);
            frame.setContentPane(console);
            frame.setMinimumSize(compact ? new Dimension(460, 680) : new Dimension(860, 620));
            frame.setSize(compact ? new Dimension(520, 840) : new Dimension(1080, 740));
            frame.setLocationRelativeTo(null);
            frame.addWindowListener(new WindowAdapter() {
                @Override
                public void windowClosed(WindowEvent e) {
                    if (!fake) {
                        try {
                            console.captureSnapshot().saveToFile(sessionFile);
                        } catch (IOException ex) {
                            System.err.println("Failed to save MRT3 console session: " + ex.getMessage());
                        }
                    }
                    console.close();
                    glide.close();
                    driver.close();
                    if (finalBridge != null) {
                        finalBridge.close();
                    }
                }
            });
            driver.startPolling(250L);
            frame.setVisible(true);
        });
    }

    private static String flagValue(List<String> flags, String key) {
        for (int i = 0; i < flags.size() - 1; i++) {
            if (flags.get(i).equals(key)) {
                return flags.get(i + 1);
            }
        }
        return null;
    }
}
