package com.mrt3.control.api;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import com.mrt3.control.model.MrtProfiles;
import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtPreset;
import com.mrt3.control.model.MrtPresetGroup;
import com.mrt3.control.model.MrtReply;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.model.MrtState;
import com.mrt3.control.model.MrtTelemetry;

/**
 * Rich in-memory simulator for offline UI walkthroughs (`--fake`) and automated
 * unit tests. Simulates Stock vs. custom fine-tuned A2A models, dynamic preset
 * ladders, and animated audio levels / Metal GPU frame timing while playing.
 */
public final class FakeMrtApi implements MrtApi {

    private final Object lock = new Object();
    private final List<String> localModels = List.of(
            "mrt3_custom_a2a_b8",
            "mrt3_base_a2a_b8");
    private final List<MrtPresetGroup> presetGroups;

    private boolean connected = true;
    private boolean playing;
    private boolean loading;
    private String prompt = "Dynamic Pocket — Groove (-6 dB)";
    private String promptKind = "preset";
    private String promptId = "pocket_gain_groove";
    private EnumSet<MrtRole> roles = EnumSet.allOf(MrtRole.class);
    private String model = "mrt3_custom_a2a_b8";
    private final EnumMap<MrtKnob, Double> knobs = new EnumMap<>(MrtKnob.class);
    private List<Integer> mulanTokens = List.of(646, 985, 132, 124, 52, 557, 547, 429, 43, 708, 685, 7);
    private final List<String> recordedCalls = new ArrayList<>();
    private final long startMs = System.currentTimeMillis();

    public FakeMrtApi() {
        knobs.putAll(MrtProfiles.LIVE_CALIBRATED);
        knobs.put(MrtKnob.INPUT_GAIN_DB, 0.0);
        knobs.put(MrtKnob.OUTPUT_GAIN_DB, 2.0);
        knobs.put(MrtKnob.VOLUME, 0.9);
        knobs.put(MrtKnob.IO_OFFSET_FRAMES, 1.5);
        knobs.put(MrtKnob.COARSE_STYLE, 0.0);
        knobs.put(MrtKnob.FINE_STYLE, 0.0);
        knobs.put(MrtKnob.COARSE_FINE_CUTOFF, 3.0);
        knobs.put(MrtKnob.STYLE_LINKED, 1.0);
        knobs.put(MrtKnob.AUTO_INC_INTERVAL_SEC, 1.0);

        List<MrtPreset> userPresets = List.of(
                new MrtPreset("pocket_gain_quiet", "Dynamic Pocket — Quiet (-12 dB)",
                        EnumSet.allOf(MrtRole.class), false, true),
                new MrtPreset("pocket_gain_groove", "Dynamic Pocket — Groove (-6 dB)",
                        EnumSet.allOf(MrtRole.class), false, true),
                new MrtPreset("pocket_gain_peak", "Dynamic Pocket — Peak (0 dB)",
                        EnumSet.allOf(MrtRole.class), false, true),
                new MrtPreset("arc_ambient_quiet", "Ambient -> Soaring — Quiet",
                        EnumSet.allOf(MrtRole.class), false, true),
                new MrtPreset("arc_soaring_peak", "Ambient -> Soaring — Peak",
                        EnumSet.allOf(MrtRole.class), false, true));
        this.presetGroups = List.of(new MrtPresetGroup("Saved Presets", true, userPresets));
    }

    public void setConnected(boolean connected) {
        synchronized (lock) {
            this.connected = connected;
        }
    }

    public List<String> recordedCalls() {
        synchronized (lock) {
            return List.copyOf(recordedCalls);
        }
    }

    @Override
    public MrtReply status() {
        synchronized (lock) {
            return okReply(null);
        }
    }

    @Override
    public MrtReply prompt(String text) {
        synchronized (lock) {
            if (!connected) {
                return disconnectedReply();
            }
            String clean = text == null ? "" : text.replaceAll("[\\r\\n\\t]+", " ").trim();
            recordedCalls.add("prompt:" + clean);
            this.prompt = clean;
            this.promptKind = clean.isEmpty() ? "" : "text";
            this.promptId = "";
            return okReply(Boolean.TRUE);
        }
    }

    @Override
    public MrtReply selectPreset(String presetId, Set<MrtRole> pinnedRoles) {
        synchronized (lock) {
            if (!connected) {
                return disconnectedReply();
            }
            recordedCalls.add("preset:" + presetId + (pinnedRoles == null ? "" : "|roles=" + pinnedRoles));
            this.promptId = presetId == null ? "" : presetId;
            this.promptKind = "preset";
            this.prompt = findTitle(this.promptId);
            if (pinnedRoles != null) {
                this.roles = pinnedRoles.isEmpty() ? EnumSet.noneOf(MrtRole.class) : EnumSet.copyOf(pinnedRoles);
            }
            int hash = Math.abs(this.promptId.hashCode());
            List<Integer> nextTokens = new ArrayList<>(12);
            for (int i = 0; i < 12; i++) {
                nextTokens.add((hash + i * 83) % 1024);
            }
            this.mulanTokens = nextTokens;
            return okReply(Boolean.TRUE);
        }
    }

    @Override
    public MrtReply selectModel(String modelName) {
        synchronized (lock) {
            if (!connected) {
                return disconnectedReply();
            }
            recordedCalls.add("model:" + modelName);
            this.model = modelName == null ? "" : modelName;
            this.playing = false;
            return okReply(null);
        }
    }

    @Override
    public MrtReply roles(Set<MrtRole> newRoles) {
        synchronized (lock) {
            if (!connected) {
                return disconnectedReply();
            }
            recordedCalls.add("roles:" + newRoles);
            this.roles = (newRoles == null || newRoles.isEmpty())
                    ? EnumSet.noneOf(MrtRole.class)
                    : EnumSet.copyOf(newRoles);
            return okReply(null);
        }
    }

    @Override
    public MrtReply knobs(Map<MrtKnob, Double> values) {
        synchronized (lock) {
            if (!connected) {
                return disconnectedReply();
            }
            recordedCalls.add("knobs:" + values);
            if (values != null) {
                for (Map.Entry<MrtKnob, Double> e : values.entrySet()) {
                    if (e.getKey() == MrtKnob.MIRROR) {
                        knobs.put(MrtKnob.LIVE_INPUT_STYLE, e.getKey().clamp(e.getValue()));
                    } else {
                        knobs.put(e.getKey(), e.getKey().clamp(e.getValue()));
                    }
                }
            }
            return okReply(null);
        }
    }

    @Override
    public MrtReply play() {
        synchronized (lock) {
            if (!connected) {
                return disconnectedReply();
            }
            recordedCalls.add("play");
            this.playing = true;
            return okReply(null);
        }
    }

    @Override
    public MrtReply stop() {
        synchronized (lock) {
            if (!connected) {
                return disconnectedReply();
            }
            recordedCalls.add("stop");
            this.playing = false;
            return okReply(null);
        }
    }

    @Override
    public MrtReply resetModel() {
        synchronized (lock) {
            if (!connected) {
                return disconnectedReply();
            }
            recordedCalls.add("reset");
            return okReply(null);
        }
    }

    @Override
    public MrtReply rawMessage(String jsonObject) {
        synchronized (lock) {
            if (!connected) {
                return disconnectedReply();
            }
            recordedCalls.add("raw:" + jsonObject);
            return okReply(null);
        }
    }

    private String findTitle(String id) {
        for (MrtPresetGroup g : presetGroups) {
            for (MrtPreset p : g.presets()) {
                if (p.id().equals(id)) {
                    return p.title();
                }
            }
        }
        return id;
    }

    private MrtReply disconnectedReply() {
        return new MrtReply(true, 409, false, "Hello A2A is not connected (fake)", false, null, null, "{}");
    }

    private MrtReply okReply(Boolean applied) {
        if (!connected) {
            return new MrtReply(true, 200, true, null, false, null, null, "{}");
        }
        double t = (System.currentTimeMillis() - startMs) / 1000.0;
        double inL = playing ? 0.35 + 0.30 * Math.abs(Math.sin(t * 3.1)) : 0.08 + 0.04 * Math.abs(Math.sin(t * 2.0));
        double inR = playing ? 0.32 + 0.28 * Math.abs(Math.sin(t * 3.1 + 0.4)) : inL * 0.95;
        double energyBoost = promptId.contains("peak") ? 1.25 : promptId.contains("quiet") ? 0.65 : 1.0;
        double outL = playing ? Math.min(0.95, energyBoost * (0.38 + 0.28 * Math.abs(Math.sin(t * 2.4)))) : 0.0;
        double outR = playing ? Math.min(0.95, energyBoost * (0.36 + 0.26 * Math.abs(Math.sin(t * 2.4 + 0.5)))) : 0.0;
        double frameMs = playing ? 23.6 + 1.4 * Math.sin(t * 1.7) : 0.0;
        MrtTelemetry tel = new MrtTelemetry(inL, inR, inL, inR, outL, outR, frameMs,
                frameMs * 0.85, 8.0, 24.0, 0, 0, System.currentTimeMillis());

        MrtState st = new MrtState(playing, loading,
                knobs.getOrDefault(MrtKnob.MIRROR_MODE, 0.0) >= 0.5,
                prompt, promptKind, promptId, roles, model, localModels, presetGroups,
                mulanTokens, knobs, tel, "");
        return new MrtReply(true, 200, true, null, true, applied, st, "{}");
    }
}
