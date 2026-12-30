package com.mrt3.control.api;

import java.util.ArrayList;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtPreset;
import com.mrt3.control.model.MrtPresetGroup;
import com.mrt3.control.model.MrtProfiles;
import com.mrt3.control.model.MrtReply;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.model.MrtState;
import com.mrt3.control.model.MrtTelemetry;

/**
 * Rich in-memory simulator for offline UI walkthroughs ({@code --fake}) and
 * automated unit tests. Matches native Hello A2A semantics:
 * <ul>
 *   <li>Returns {@code 409 Conflict} if {@link #selectModel} is called while loading.</li>
 *   <li>Optional strict unknown-preset rejection ({@code applied=false}, state unchanged).</li>
 *   <li>Applies preset's own roles when {@code pinnedRoles == null}.</li>
 *   <li>Restores classic mirror value when {@code MIRROR_MODE} switches {@code 1 -> 0}.</li>
 * </ul>
 */
public final class FakeMrtApi implements MrtApi {

    private final Object lock = new Object();
    private final List<String> localModels = List.of(
            "mrt3_custom_a2a_b8",
            "mrt3_base_a2a_b8");
    private final Map<String, MrtPreset> presetsById = new LinkedHashMap<>();

    private boolean connected = true;
    private boolean playing;
    private boolean loading;
    private boolean rejectUnknownPresets;
    private Integer silenceCountdown;
    private boolean silenceCountdownStarted;
    private double savedClassicMirror = 0.0;
    private String prompt = "Dynamic Pocket — Groove (-6 dB)";
    private String promptKind = "preset";
    private String promptId = "pocket_gain_groove";
    private EnumSet<MrtRole> roles = EnumSet.allOf(MrtRole.class);
    private String model = "mrt3_custom_a2a_b8";
    private final EnumMap<MrtKnob, Double> knobs = new EnumMap<>(MrtKnob.class);
    private List<Integer> mulanTokens = List.of(646, 985, 132, 124, 52, 557, 547, 429, 43, 708, 685, 7);
    private final List<String> recordedCalls = new ArrayList<>();
    private long promptEpoch;
    private String promptOwner = "";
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

        registerPreset(new MrtPreset("pocket_gain_quiet", "Dynamic Pocket — Quiet (-12 dB)",
                EnumSet.allOf(MrtRole.class), false, true));
        registerPreset(new MrtPreset("pocket_gain_groove", "Dynamic Pocket — Groove (-6 dB)",
                EnumSet.allOf(MrtRole.class), false, true));
        registerPreset(new MrtPreset("pocket_gain_peak", "Dynamic Pocket — Peak (0 dB)",
                EnumSet.allOf(MrtRole.class), false, true));
        registerPreset(new MrtPreset("arc_ambient_quiet", "Ambient -> Soaring — Quiet",
                EnumSet.of(MrtRole.BASS, MrtRole.OTHER), false, true));
        registerPreset(new MrtPreset("arc_soaring_peak", "Ambient -> Soaring — Peak",
                EnumSet.allOf(MrtRole.class), false, true));
        for (int i = 0; i < 15; i++) {
            String sid = String.format("glide_pocket_gain_s%02d", i);
            registerPreset(new MrtPreset(sid, "[Glide] Dynamic Pocket (" + (i + 1) + "/15)",
                    EnumSet.allOf(MrtRole.class), false, true));
        }
    }

    public void registerPreset(MrtPreset preset) {
        synchronized (lock) {
            if (preset != null && !preset.id().isBlank()) {
                presetsById.put(preset.id(), preset);
            }
        }
    }

    public void setConnected(boolean connected) {
        synchronized (lock) {
            this.connected = connected;
        }
    }

    public void setLoading(boolean loading) {
        synchronized (lock) {
            this.loading = loading;
        }
    }

    public void setRejectUnknownPresets(boolean reject) {
        synchronized (lock) {
            this.rejectUnknownPresets = reject;
        }
    }

    public void setSilenceCountdown(Integer seconds, boolean started) {
        synchronized (lock) {
            this.silenceCountdown = seconds;
            this.silenceCountdownStarted = started;
        }
    }

    public void setImprovedMirror(double savedClassic) {
        synchronized (lock) {
            this.savedClassicMirror = MrtKnob.LIVE_INPUT_STYLE.clamp(savedClassic);
            this.knobs.put(MrtKnob.MIRROR_MODE, 1.0);
            this.knobs.put(MrtKnob.LIVE_INPUT_STYLE, this.savedClassicMirror);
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
        return prompt(text, "anon");
    }

    @Override
    public MrtReply prompt(String text, String owner) {
        synchronized (lock) {
            if (!connected) {
                return disconnectedReply();
            }
            String clean = text == null ? "" : text.replaceAll("[\\r\\n\\t]+", " ").trim();
            String resolvedOwner = (owner == null || owner.isBlank()) ? "anon" : owner.trim();
            promptEpoch++;
            promptOwner = resolvedOwner;
            recordedCalls.add("prompt:" + clean + "|owner=" + resolvedOwner);
            this.prompt = clean;
            this.promptKind = clean.isEmpty() ? "" : "text";
            this.promptId = "";
            return okReply(Boolean.TRUE);
        }
    }

    @Override
    public MrtReply selectPreset(String presetId, Set<MrtRole> pinnedRoles) {
        return selectPreset(presetId, pinnedRoles, false, "anon", null);
    }

    @Override
    public MrtReply selectPreset(
            String presetId,
            Set<MrtRole> pinnedRoles,
            boolean keepRoles,
            String owner,
            Long ifEpoch) {
        synchronized (lock) {
            if (!connected) {
                return disconnectedReply();
            }
            String id = presetId == null ? "" : presetId.trim();
            String resolvedOwner = (owner == null || owner.isBlank()) ? "anon" : owner.trim();
            if (ifEpoch != null && ifEpoch.longValue() != promptEpoch) {
                recordedCalls.add("preset_superseded:" + id + "|if_epoch=" + ifEpoch);
                return new MrtReply(true, 412, false,
                        promptOwner.isBlank() ? "superseded" : ("superseded by " + promptOwner),
                        true, null, currentStateLocked(), "{}", true, promptEpoch, promptOwner);
            }
            if (ifEpoch == null) {
                promptEpoch++;
                promptOwner = resolvedOwner;
            }
            String rolesTag = keepRoles ? "|roles=keep" : (pinnedRoles == null ? "" : "|roles=" + pinnedRoles);
            recordedCalls.add("preset:" + id + rolesTag
                    + "|owner=" + resolvedOwner
                    + (ifEpoch == null ? "" : "|if_epoch=" + ifEpoch));
            MrtPreset known = presetsById.get(id);
            if (rejectUnknownPresets && known == null) {
                return okReply(Boolean.FALSE);
            }
            this.promptId = id;
            this.promptKind = "preset";
            this.prompt = known != null ? known.title() : id;
            if (keepRoles) {
                // Bridge-resolved keep: leave current roles untouched
            } else if (pinnedRoles != null) {
                this.roles = pinnedRoles.isEmpty()
                        ? EnumSet.noneOf(MrtRole.class)
                        : EnumSet.copyOf(pinnedRoles);
            } else if (known != null) {
                this.roles = known.roles().isEmpty()
                        ? EnumSet.noneOf(MrtRole.class)
                        : EnumSet.copyOf(known.roles());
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
    public MrtReply claim(String owner) {
        synchronized (lock) {
            String resolvedOwner = (owner == null || owner.isBlank()) ? "anon" : owner.trim();
            promptEpoch++;
            promptOwner = resolvedOwner;
            recordedCalls.add("claim:" + resolvedOwner);
            return okReply(null);
        }
    }

    @Override
    public MrtReply selectModel(String modelName) {
        synchronized (lock) {
            if (!connected) {
                return disconnectedReply();
            }
            if (loading) {
                return new MrtReply(true, 409, false, "model is currently loading",
                        true, null, currentStateLocked(), "{}");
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
                    MrtKnob k = e.getKey();
                    double clamped = k.clamp(e.getValue());
                    if (k == MrtKnob.MIRROR) {
                        knobs.put(MrtKnob.LIVE_INPUT_STYLE, clamped);
                    } else if (k == MrtKnob.MIRROR_MODE) {
                        boolean wasImproved = knobs.getOrDefault(MrtKnob.MIRROR_MODE, 0.0) >= 0.5;
                        boolean nowImproved = clamped >= 0.5;
                        knobs.put(MrtKnob.MIRROR_MODE, clamped);
                        // Mirror native HelloA2aController.mm:updateMirrorGuidance
                        if (wasImproved && !nowImproved) {
                            knobs.put(MrtKnob.LIVE_INPUT_STYLE, savedClassicMirror);
                        } else if (!wasImproved && nowImproved) {
                            savedClassicMirror = knobs.getOrDefault(MrtKnob.LIVE_INPUT_STYLE, 0.0);
                        }
                    } else if (k == MrtKnob.LIVE_INPUT_STYLE) {
                        knobs.put(MrtKnob.LIVE_INPUT_STYLE, clamped);
                        if (knobs.getOrDefault(MrtKnob.MIRROR_MODE, 0.0) < 0.5) {
                            savedClassicMirror = clamped;
                        }
                    } else {
                        knobs.put(k, clamped);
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

    private MrtReply disconnectedReply() {
        return new MrtReply(true, 409, false, "Hello A2A is not connected (fake)", false, null, null, "{}",
                false, promptEpoch, promptOwner);
    }

    private MrtReply okReply(Boolean applied) {
        if (!connected) {
            return new MrtReply(true, 200, true, null, false, null, null, "{}",
                    false, promptEpoch, promptOwner);
        }
        return new MrtReply(true, 200, true, null, true, applied, currentStateLocked(), "{}",
                false, promptEpoch, promptOwner);
    }

    private MrtState currentStateLocked() {
        double t = (System.currentTimeMillis() - startMs) / 1000.0;
        double inL = playing ? 0.35 + 0.30 * Math.abs(Math.sin(t * 3.1)) : 0.08 + 0.04 * Math.abs(Math.sin(t * 2.0));
        double inR = playing ? 0.32 + 0.28 * Math.abs(Math.sin(t * 3.1 + 0.4)) : inL * 0.95;
        double energyBoost = promptId.contains("peak") ? 1.25 : promptId.contains("quiet") ? 0.65 : 1.0;
        double outL = playing ? Math.min(0.95, energyBoost * (0.38 + 0.28 * Math.abs(Math.sin(t * 2.4)))) : 0.0;
        double outR = playing ? Math.min(0.95, energyBoost * (0.36 + 0.26 * Math.abs(Math.sin(t * 2.4 + 0.5)))) : 0.0;
        double frameMs = playing ? 23.6 + 1.4 * Math.sin(t * 1.7) : 0.0;
        MrtTelemetry tel = new MrtTelemetry(inL, inR, inL, inR, outL, outR, frameMs,
                frameMs * 0.85, 8.0, 24.0, 0, 0, System.currentTimeMillis());

        List<MrtPresetGroup> groups = List.of(
                new MrtPresetGroup("Saved Presets", true, new ArrayList<>(presetsById.values())));
        return new MrtState(playing, loading,
                knobs.getOrDefault(MrtKnob.MIRROR_MODE, 0.0) >= 0.5,
                prompt, promptKind, promptId, roles, model, localModels, groups,
                mulanTokens, knobs, tel, "", silenceCountdown, silenceCountdownStarted);
    }
}
