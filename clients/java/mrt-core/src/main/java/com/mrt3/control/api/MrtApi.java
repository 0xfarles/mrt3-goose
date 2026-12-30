package com.mrt3.control.api;

import java.util.Map;
import java.util.Set;

import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtReply;
import com.mrt3.control.model.MrtRole;

/**
 * Blocking, never-throwing control API for Magenta RealTime 3 Hello A2A
 * through {@link com.mrt3.control.bridge.MrtBridgeServer}.
 *
 * <p>Call from {@link MrtDriver}'s single worker thread, never from a UI thread.
 */
public interface MrtApi {

    /** {@code /api/status}: snapshot of app state + live telemetry. */
    MrtReply status();

    /** {@code /api/prompt?text=...}: sets text prompt (blank clears). */
    MrtReply prompt(String text);

    /** {@code /api/prompt?text=...&owner=...}: takeover text prompt with owner label. */
    default MrtReply prompt(String text, String owner) {
        return prompt(text);
    }

    /**
     * {@code /api/preset?id=...[&roles=...]}: selects a factory or user preset
     * from {@code a2a_presets/}. When {@code pinnedRoles} is non-null, roles are
     * preserved atomically in the same message batch (empty set = Auto).
     */
    MrtReply selectPreset(String presetId, Set<MrtRole> pinnedRoles);

    /**
     * Epoch-arbitrated preset selection supporting bridge-resolved {@code roles=keep},
     * takeover {@code owner} labels, and conditional {@code if_epoch} continuations.
     */
    default MrtReply selectPreset(
            String presetId,
            Set<MrtRole> pinnedRoles,
            boolean keepRoles,
            String owner,
            Long ifEpoch) {
        return selectPreset(presetId, pinnedRoles);
    }

    /** {@code /api/claim?owner=...}: prompt ownership takeover that queues no app commands. */
    default MrtReply claim(String owner) {
        return status();
    }

    /** {@code /api/model?name=...}: loads one of the installed local models. */
    MrtReply selectModel(String modelName);

    /** {@code /api/roles?set=...}: empty set selects Auto. */
    MrtReply roles(Set<MrtRole> roles);

    /** {@code /api/knobs?...}: updates one or more knobs in a single call. */
    MrtReply knobs(Map<MrtKnob, Double> values);

    /** {@code /api/play}. */
    MrtReply play();

    /** {@code /api/stop}. */
    MrtReply stop();

    /** {@code /api/reset}: resets model streaming context & rings. */
    MrtReply resetModel();

    /** {@code POST /api/message}: sends a raw Hello A2A JSON message object. */
    MrtReply rawMessage(String jsonObject);
}
