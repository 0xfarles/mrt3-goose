package com.mrt3.control.bridge;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import com.mrt3.control.api.HttpMrtApi;
import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtReply;
import com.mrt3.control.model.MrtRole;

class MrtBridgeServerContractTest {

    @Test
    void servesInjectedIndexAndHandlesAtomicPresetModelKnobsAndTelemetry(@TempDir Path uiDir) throws Exception {
        Files.writeString(uiDir.resolve("index.html"), "<html><head><title>A2A</title></head><body>ok</body></html>");

        try (MrtBridgeServer server = new MrtBridgeServer(uiDir, 0, false, true)) {
            server.start();
            HttpClient rawHttp = HttpClient.newHttpClient();
            HttpMrtApi api = new HttpMrtApi(server.baseUrl());

            // 1. index.html has /__bridge.js injected inside <head>
            HttpResponse<String> htmlResp = rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/")).GET().build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(200, htmlResp.statusCode());
            assertTrue(htmlResp.body().contains("<script src=\"/__bridge.js\"></script>"));

            // 2. Browser Origin header is rejected on /api/*
            HttpResponse<String> originResp = rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/api/status"))
                            .header("Origin", "http://evil.example")
                            .GET().build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(403, originResp.statusCode());

            // 3. Before any page connects, commands return 409
            MrtReply before = api.play();
            assertTrue(before.reachable());
            assertFalse(before.ok());
            assertEquals(409, before.httpStatus());

            // 4. Simulate Hello A2A page posting initial state + telemetry + polling /__bridge/next
            String stateBody = """
                    {"playing":true,"loading":false,"mirrorGuided":false,
                     "prompt":"Pocket Peak","promptKind":"preset","promptId":"pocket_peak",
                     "roles":["bass","drums"],"model":"mrt3_custom_a2a_b8",
                     "localModels":["mrt3_custom_a2a_b8","mrt3_base_a2a_b8"],
                     "promptPresets":[{"user":true,"presets":[{"id":"pocket_peak","title":"Pocket Peak","roles":["bass","drums"],"hasPreview":false}]}],
                     "mulanTokens":[10,20,30,40,50,60,70,80,90,100,110,120],
                     "knobs":{"input_strength":1.2,"coherence":1.0,"style_resolution":4},
                     "error":""}
                    """;
            rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/state"))
                            .POST(HttpRequest.BodyPublishers.ofString(stateBody)).build(),
                    HttpResponse.BodyHandlers.ofString());

            String telBody = """
                    {"rawInPeakL":0.42,"rawInPeakR":0.40,"modelInPeakL":0.45,"modelInPeakR":0.43,
                     "outPeakL":0.62,"outPeakR":0.60,"frameMs":24.1,"busyMs":20.3,
                     "micBacklogMs":8.0,"outQueueMs":24.0,"resyncEvents":0,"staleSteps":0,"timestampMs":12345}
                    """;
            rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/telemetry"))
                            .POST(HttpRequest.BodyPublishers.ofString(telBody)).build(),
                    HttpResponse.BodyHandlers.ofString());

            MrtReply st = api.status();
            assertTrue(st.ok());
            assertTrue(st.connected());
            assertNotNull(st.state());
            assertEquals("pocket_peak", st.state().promptId());
            assertEquals(EnumSet.of(MrtRole.BASS, MrtRole.DRUMS), st.state().roles());
            assertEquals(1.2, st.state().knobs().get(MrtKnob.INPUT_STRENGTH), 1e-3);
            assertEquals(24.1, st.state().telemetry().frameMs(), 1e-3);
            assertEquals(12, st.state().mulanTokens().size());

            // 5. Simulate background page long-polling /__bridge/next and verify atomic preset + roles batch
            List<String> receivedBatches = new CopyOnWriteArrayList<>();
            CountDownLatch gotBatch = new CountDownLatch(1);
            Thread fakePage = new Thread(() -> {
                try {
                    HttpResponse<String> r = rawHttp.send(
                            HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/next")).GET().build(),
                            HttpResponse.BodyHandlers.ofString());
                    receivedBatches.add(r.body());
                    gotBatch.countDown();
                } catch (Exception ignored) {
                }
            });
            fakePage.setDaemon(true);
            fakePage.start();
            Thread.sleep(60);

            MrtReply presetReply = api.selectPreset("pocket_gain_peak", EnumSet.of(MrtRole.BASS, MrtRole.DRUMS));
            assertTrue(presetReply.ok());
            assertTrue(gotBatch.await(3, TimeUnit.SECONDS));
            assertEquals(1, receivedBatches.size());
            String batch = receivedBatches.get(0);
            assertTrue(batch.contains("\"type\":\"selectPreset\",\"id\":\"pocket_gain_peak\""), batch);
            assertTrue(batch.contains("\"type\":\"setRoles\",\"roles\":[\"bass\",\"drums\"]"), batch);

            // 6. Verify knobs path encodes style_resolution and auto_inc toggles
            String kPath = HttpMrtApi.knobsPath(Map.of(
                    MrtKnob.STYLE_RESOLUTION, 4.0,
                    MrtKnob.AUTO_INC_SUB_SUB_VARIANT, 0.0));
            assertTrue(kPath.contains("style_resolution=4.000"));
            assertTrue(kPath.contains("auto_inc_sub_sub_variant=0.000"));
        }
    }
}
