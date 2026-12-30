package com.mrt3.control.model;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

import org.junit.jupiter.api.Test;

import com.mrt3.control.api.FakeMrtApi;
import com.mrt3.control.glide.GlideConfig;
import com.mrt3.control.glide.KnobGlideConfig;

class PendingRemoteRestoreTest {

    private static MrtConsoleSnapshot sampleSnapshot(String modelName, String presetId) {
        return new MrtConsoleSnapshot(
                MrtConsoleSnapshot.CURRENT_SCHEMA_VERSION,
                modelName,
                "pocket_gain",
                presetId,
                "",
                true,
                GlideConfig.DEFAULT,
                MrtProfiles.TIGHT_POCKET.id(),
                MrtProfiles.TYPE2_SPACE.id(),
                KnobGlideConfig.DEFAULT,
                Map.of("temperature", 1.12),
                List.of("bass", "drums"),
                true,
                false);
    }

    @Test
    void expiresAfter60SecondsOfflineAndNeverAppliesOnLateReconnect() {
        AtomicLong clockNanos = new AtomicLong(1_000_000_000L);
        PendingRemoteRestore sm = new PendingRemoteRestore(clockNanos::get);
        FakeMrtApi api = new FakeMrtApi();
        api.setConnected(false);

        MrtConsoleSnapshot snap = sampleSnapshot("mrt3_custom_a2a_b8", "pocket_gain_peak");
        sm.begin(snap, false);
        assertTrue(sm.isPending());
        assertEquals(snap, sm.pendingSnapshot());

        // At 59s offline -> still pending, no expiry yet
        clockNanos.addAndGet(59_000_000_000L);
        assertEquals(PendingRemoteRestore.ActionKind.NONE, sm.advance(api.status()).kind());
        assertNotNull(sm.pendingSnapshot());

        // At 60s offline -> expires with visible message
        clockNanos.addAndGet(1_000_000_000L);
        PendingRemoteRestore.Action expired = sm.advance(api.status());
        assertEquals(PendingRemoteRestore.ActionKind.EXPIRED, expired.kind());
        assertTrue(expired.message().contains("60s"));
        assertFalse(sm.isPending());
        assertNull(sm.pendingSnapshot());

        // Even with NO intermediate offline polls, reconnecting after >60s expires instead of applying
        sm.begin(snap, false);
        clockNanos.addAndGet(65_000_000_000L);
        api.setConnected(true);
        PendingRemoteRestore.Action lateReconnect = sm.advance(api.status());
        assertEquals(PendingRemoteRestore.ActionKind.EXPIRED, lateReconnect.kind());
        assertFalse(sm.isPending());
    }

    @Test
    void cancelPreventsLaterApplyAndModelSwitchWaitsUpTo15Seconds() {
        AtomicLong clockNanos = new AtomicLong(0L);
        PendingRemoteRestore sm = new PendingRemoteRestore(clockNanos::get);
        FakeMrtApi api = new FakeMrtApi();

        // Cancel clears pending restore before connect
        MrtConsoleSnapshot snap = sampleSnapshot("mrt3_base_a2a_b8", "pocket_gain_peak");
        sm.begin(snap, true);
        assertTrue(sm.isPending());
        sm.cancel();
        assertFalse(sm.isPending());
        assertEquals(PendingRemoteRestore.ActionKind.NONE, sm.advance(api.status()).kind());

        // Model switch flow: dispatches model switch, waits up to 15s while old model active, then applies
        long tok = sm.begin(snap, true);
        PendingRemoteRestore.Action a1 = sm.advance(api.status());
        assertEquals(PendingRemoteRestore.ActionKind.DISPATCH_MODEL_SWITCH, a1.kind());
        assertEquals(tok, a1.token());

        // Still reporting old model at +5s -> keep waiting
        clockNanos.addAndGet(5_000_000_000L);
        assertEquals(PendingRemoteRestore.ActionKind.NONE, sm.advance(api.status()).kind());

        // Model switches to target -> apply immediately
        api.selectModel("mrt3_base_a2a_b8");
        PendingRemoteRestore.Action a2 = sm.advance(api.status());
        assertEquals(PendingRemoteRestore.ActionKind.APPLY_REMOTE_STATE, a2.kind());
        assertEquals(snap, a2.snapshot());
        assertFalse(sm.isPending());
    }
}
