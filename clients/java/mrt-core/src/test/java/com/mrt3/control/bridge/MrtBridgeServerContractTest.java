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

    private static final String READY_STATE = """
            {"playing":true,"loading":false,"mirrorGuided":false,
             "prompt":"Pocket Peak","promptKind":"preset","promptId":"pocket_peak",
             "roles":["bass","drums"],"model":"mrt3_custom_a2a_b8",
             "localModels":["mrt3_custom_a2a_b8","mrt3_base_a2a_b8"],
             "promptPresets":[{"user":true,"presets":[{"id":"pocket_peak","title":"Pocket Peak","roles":["bass","drums"],"hasPreview":false}]}],
             "mulanTokens":[10,20,30,40,50,60,70,80,90,100,110,120],
             "silenceCountdown":7,"silenceCountdownStarted":true,
             "knobs":{"input_strength":1.2,"coherence":1.0,"style_resolution":4},
             "error":""}
            """;

    @Test
    void servesInjectedIndexGuardsHeadersAndHandlesPresetApplyAndKnobOrder(@TempDir Path uiDir) throws Exception {
        Files.writeString(uiDir.resolve("index.html"), "<html><head><title>A2A</title></head><body>ok</body></html>");

        try (MrtBridgeServer server = new MrtBridgeServer(uiDir, 0, false, true)) {
            server.setTimeoutsForTest(400L, 400L);
            server.start();
            HttpClient rawHttp = HttpClient.newHttpClient();
            HttpMrtApi api = new HttpMrtApi(server.baseUrl());

            // 1. index.html injects /__bridge.js and bridge JS guards polling with hasAuHost()
            HttpResponse<String> htmlResp = rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/")).GET().build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(200, htmlResp.statusCode());
            assertTrue(htmlResp.body().contains("<script src=\"/__bridge.js\"></script>"));

            HttpResponse<String> jsResp = rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge.js")).GET().build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertTrue(jsResp.body().contains("hasAuHost()"));
            assertTrue(jsResp.body().contains("silenceCountdown"));

            // 2. Origin and cross-site Sec-Fetch-Site headers are rejected on /api/*
            HttpResponse<String> originResp = rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/api/status"))
                            .header("Origin", "http://evil.example").GET().build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(403, originResp.statusCode());

            HttpResponse<String> fetchSiteResp = rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/api/status"))
                            .header("Sec-Fetch-Site", "cross-site").GET().build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(403, fetchSiteResp.statusCode());

            // 3. Before any page connects, commands return 409
            MrtReply before = api.play();
            assertFalse(before.ok());
            assertEquals(409, before.httpStatus());

            // 4. Post state + telemetry
            rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/state?sid=s1"))
                            .POST(HttpRequest.BodyPublishers.ofString(READY_STATE)).build(),
                    HttpResponse.BodyHandlers.ofString());

            String telBody = """
                    {"rawInPeakL":0.42,"rawInPeakR":0.40,"modelInPeakL":0.45,"modelInPeakR":0.43,
                     "outPeakL":0.62,"outPeakR":0.60,"frameMs":24.1,"busyMs":20.3,
                     "micBacklogMs":8.0,"outQueueMs":24.0,"resyncEvents":0,"staleSteps":0,"timestampMs":12345}
                    """;
            rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/telemetry?sid=s1"))
                            .POST(HttpRequest.BodyPublishers.ofString(telBody)).build(),
                    HttpResponse.BodyHandlers.ofString());

            MrtReply st = api.status();
            assertTrue(st.ok() && st.connected());
            assertNotNull(st.state());
            assertEquals(Integer.valueOf(7), st.state().silenceCountdown());
            assertTrue(st.state().silenceCountdownStarted());

            // 5. /api/preset waits for promptId == id and returns applied=true (and false on missing preset)
            List<String> receivedBatches = new CopyOnWriteArrayList<>();
            Thread fakePage = new Thread(() -> {
                try {
                    HttpResponse<String> r1 = rawHttp.send(
                            HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/next?sid=s1")).GET().build(),
                            HttpResponse.BodyHandlers.ofString());
                    receivedBatches.add(r1.body());
                    // Simulate Hello A2A applying pocket_gain_peak
                    rawHttp.send(
                            HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/state?sid=s1"))
                                    .POST(HttpRequest.BodyPublishers.ofString(
                                            READY_STATE.replace("pocket_peak", "pocket_gain_peak"))).build(),
                            HttpResponse.BodyHandlers.ofString());

                    // Second poll: missing preset (state does not change promptId)
                    HttpResponse<String> r2 = rawHttp.send(
                            HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/next?sid=s1")).GET().build(),
                            HttpResponse.BodyHandlers.ofString());
                    receivedBatches.add(r2.body());

                    // Third poll: reversed knobs query -> verify MIRROR_MODE precedes LIVE_INPUT_STYLE
                    HttpResponse<String> r3 = rawHttp.send(
                            HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/next?sid=s1")).GET().build(),
                            HttpResponse.BodyHandlers.ofString());
                    receivedBatches.add(r3.body());
                } catch (Exception ignored) {
                }
            });
            fakePage.setDaemon(true);
            fakePage.start();
            Thread.sleep(60);

            MrtReply appliedReply = api.selectPreset("pocket_gain_peak", EnumSet.of(MrtRole.BASS, MrtRole.DRUMS));
            assertTrue(appliedReply.ok());
            assertEquals(Boolean.TRUE, appliedReply.applied());
            assertTrue(receivedBatches.get(0).contains("\"type\":\"selectPreset\",\"id\":\"pocket_gain_peak\""));
            assertTrue(receivedBatches.get(0).contains("\"type\":\"setRoles\",\"roles\":[\"bass\",\"drums\"]"));

            MrtReply missingReply = api.selectPreset("does_not_exist", null);
            assertTrue(missingReply.ok());
            assertEquals(Boolean.FALSE, missingReply.applied());

            // Even if raw query sends live_input_style first, bridge emits mirror_mode (79) before live_input_style (73)
            HttpResponse<String> knobsResp = rawHttp.send(
                    HttpRequest.newBuilder(URI.create(
                            server.baseUrl() + "/api/knobs?live_input_style=0.0&mirror_mode=0.0")).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            assertEquals(200, knobsResp.statusCode());
            fakePage.join(2000);
            String knobsBatch = receivedBatches.get(2);
            assertTrue(knobsBatch.indexOf("\"index\":79") < knobsBatch.indexOf("\"index\":73"), knobsBatch);

            // 6. /api/message validates JSON strictly via Jackson
            MrtReply badMsg = api.rawMessage("{not valid json \"type\":1}");
            assertFalse(badMsg.ok());
            assertEquals(400, badMsg.httpStatus());
            MrtReply badType = api.rawMessage("{\"type\":123}");
            assertFalse(badType.ok());
            assertEquals(400, badType.httpStatus());
        }
    }

    @Test
    void rejectsModelSelectWhileLoading(@TempDir Path uiDir) throws Exception {
        try (MrtBridgeServer server = new MrtBridgeServer(uiDir, 0, false, true)) {
            server.start();
            HttpClient rawHttp = HttpClient.newHttpClient();
            HttpMrtApi api = new HttpMrtApi(server.baseUrl());

            rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/state?sid=s1"))
                            .POST(HttpRequest.BodyPublishers.ofString(
                                    READY_STATE.replace("\"loading\":false", "\"loading\":true"))).build(),
                    HttpResponse.BodyHandlers.ofString());

            MrtReply r = api.selectModel("mrt3_base_a2a_b8");
            assertFalse(r.ok());
            assertEquals(409, r.httpStatus());
        }
    }

    @Test
    void timeoutRemovesUndeliveredCommandAndNewPollerSupersedesOld(@TempDir Path uiDir) throws Exception {
        try (MrtBridgeServer server = new MrtBridgeServer(uiDir, 0, false, true)) {
            server.setTimeoutsForTest(150L, 150L);
            server.start();
            HttpClient rawHttp = HttpClient.newHttpClient();
            HttpMrtApi api = new HttpMrtApi(server.baseUrl());

            // Mark connected via state post without an active poller
            rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/state?sid=s1"))
                            .POST(HttpRequest.BodyPublishers.ofString(READY_STATE)).build(),
                    HttpResponse.BodyHandlers.ofString());

            // Command times out with 504 and MUST be purged from the queue
            MrtReply timedOut = api.play();
            assertFalse(timedOut.ok());
            assertEquals(504, timedOut.httpStatus());

            // Start poller 1 (sid=s1), then immediately launch poller 2 (sid=s2) -> poller 1 superseded!
            CountDownLatch p1Done = new CountDownLatch(1);
            List<HttpResponse<String>> p1Res = new CopyOnWriteArrayList<>();
            Thread poller1 = new Thread(() -> {
                try {
                    p1Res.add(rawHttp.send(
                            HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/next?sid=s1")).GET().build(),
                            HttpResponse.BodyHandlers.ofString()));
                } catch (Exception ignored) {
                } finally {
                    p1Done.countDown();
                }
            });
            poller1.setDaemon(true);
            poller1.start();
            Thread.sleep(60);

            // Poller 2 connects with new sid=s2 and must receive a fresh command (NOT the stale timed-out play!)
            List<String> p2Batches = new CopyOnWriteArrayList<>();
            CountDownLatch p2Done = new CountDownLatch(1);
            Thread poller2 = new Thread(() -> {
                try {
                    HttpResponse<String> r = rawHttp.send(
                            HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/next?sid=s2")).GET().build(),
                            HttpResponse.BodyHandlers.ofString());
                    p2Batches.add(r.body());
                } catch (Exception ignored) {
                } finally {
                    p2Done.countDown();
                }
            });
            poller2.setDaemon(true);
            poller2.start();

            assertTrue(p1Done.await(2, TimeUnit.SECONDS));
            assertEquals("1", p1Res.get(0).headers().firstValue("X-Bridge-Superseded").orElse(""));
            assertEquals("[]", p1Res.get(0).body());

            // Send stop -> poller 2 receives ONLY stop (timed-out play was removed!)
            MrtReply stopReply = api.stop();
            assertTrue(stopReply.ok());
            assertTrue(p2Done.await(2, TimeUnit.SECONDS));
            assertEquals(1, p2Batches.size());
            assertTrue(p2Batches.get(0).contains("\"value\":false"), p2Batches.get(0));
            assertFalse(p2Batches.get(0).contains("\"value\":true"), p2Batches.get(0));

            // Verify knobs path encodes style_resolution and auto_inc toggles
            String kPath = HttpMrtApi.knobsPath(Map.of(
                    MrtKnob.STYLE_RESOLUTION, 4.0,
                    MrtKnob.AUTO_INC_SUB_SUB_VARIANT, 0.0));
            assertTrue(kPath.contains("style_resolution=4.000"));
            assertTrue(kPath.contains("auto_inc_sub_sub_variant=0.000"));
        }
    }

    @Test
    void promptEpochArbitrationAndRolesKeepContract(@TempDir Path uiDir) throws Exception {
        try (MrtBridgeServer server = new MrtBridgeServer(uiDir, 0, false, true)) {
            server.setTimeoutsForTest(400L, 200L);
            server.start();
            HttpClient rawHttp = HttpClient.newHttpClient();
            var mapper = new com.fasterxml.jackson.databind.ObjectMapper();

            rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/state?sid=s1"))
                            .POST(HttpRequest.BodyPublishers.ofString(READY_STATE)).build(),
                    HttpResponse.BodyHandlers.ofString());

            // 1. /api/status carries prompt_epoch and prompt_owner
            HttpResponse<String> st0 = rawHttp.send(
                    HttpRequest.newBuilder(URI.create(server.baseUrl() + "/api/status")).GET().build(),
                    HttpResponse.BodyHandlers.ofString());
            assertEquals(200, st0.statusCode());
            var st0Json = mapper.readTree(st0.body());
            assertTrue(st0Json.has("prompt_epoch"), "Status must include prompt_epoch: " + st0.body());
            assertTrue(st0Json.has("prompt_owner"), "Status must include prompt_owner: " + st0.body());
            long e0 = st0Json.get("prompt_epoch").asLong();

            // Background fake Hello A2A page that records every command batch it pulls
            List<String> batches = new CopyOnWriteArrayList<>();
            var stopPoller = new java.util.concurrent.atomic.AtomicBoolean(false);
            Thread fakePage = new Thread(() -> {
                while (!stopPoller.get()) {
                    try {
                        HttpResponse<String> r = rawHttp.send(
                                HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/next?sid=s1"))
                                        .GET().build(),
                                HttpResponse.BodyHandlers.ofString());
                        String b = r.body();
                        if (b != null && !b.equals("[]")) {
                            batches.add(b);
                            // If selectPreset was delivered, report matching promptId in state
                            var arr = mapper.readTree(b);
                            for (var cmd : arr) {
                                if ("selectPreset".equals(cmd.path("type").asText())) {
                                    String pid = cmd.path("id").asText();
                                    rawHttp.send(
                                            HttpRequest.newBuilder(URI.create(server.baseUrl() + "/__bridge/state?sid=s1"))
                                                    .POST(HttpRequest.BodyPublishers.ofString(
                                                            READY_STATE.replace("pocket_peak", pid)))
                                                    .build(),
                                            HttpResponse.BodyHandlers.ofString());
                                }
                            }
                        }
                    } catch (Exception ignored) {
                        break;
                    }
                }
            });
            fakePage.setDaemon(true);
            fakePage.start();
            Thread.sleep(60);

            try {
                // 2. Takeover with owner=roulette increments epoch
                HttpResponse<String> r1 = rawHttp.send(
                        HttpRequest.newBuilder(URI.create(
                                server.baseUrl() + "/api/preset?id=stone1&owner=roulette")).GET().build(),
                        HttpResponse.BodyHandlers.ofString());
                assertEquals(200, r1.statusCode());
                var j1 = mapper.readTree(r1.body());
                long e1 = j1.get("prompt_epoch").asLong();
                assertEquals(e0 + 1, e1);
                assertEquals("roulette", j1.get("prompt_owner").asText());

                // 3. Continuation with matching if_epoch succeeds and keeps epoch unchanged
                HttpResponse<String> r2 = rawHttp.send(
                        HttpRequest.newBuilder(URI.create(
                                server.baseUrl() + "/api/preset?id=stone2&owner=roulette&if_epoch=" + e1))
                                .GET().build(),
                        HttpResponse.BodyHandlers.ofString());
                assertEquals(200, r2.statusCode());
                assertEquals(e1, mapper.readTree(r2.body()).get("prompt_epoch").asLong());

                // 4. Takeover by console-preset increments epoch to e2
                HttpResponse<String> r3 = rawHttp.send(
                        HttpRequest.newBuilder(URI.create(
                                server.baseUrl() + "/api/preset?id=user_pick&owner=console-preset"))
                                .GET().build(),
                        HttpResponse.BodyHandlers.ofString());
                assertEquals(200, r3.statusCode());
                long e2 = mapper.readTree(r3.body()).get("prompt_epoch").asLong();
                assertEquals(e1 + 1, e2);
                assertEquals("console-preset", mapper.readTree(r3.body()).get("prompt_owner").asText());

                // 5. Stale continuation with if_epoch=e1 returns HTTP 412 superseded and queues NOTHING
                int batchesBeforeStale = batches.size();
                HttpResponse<String> stale = rawHttp.send(
                        HttpRequest.newBuilder(URI.create(
                                server.baseUrl() + "/api/preset?id=stone3&owner=roulette&if_epoch=" + e1))
                                .GET().build(),
                        HttpResponse.BodyHandlers.ofString());
                assertEquals(412, stale.statusCode());
                var staleJson = mapper.readTree(stale.body());
                assertFalse(staleJson.get("ok").asBoolean());
                assertTrue(staleJson.get("superseded").asBoolean());
                assertEquals(e2, staleJson.get("prompt_epoch").asLong());
                assertEquals("console-preset", staleJson.get("prompt_owner").asText());
                Thread.sleep(50);
                assertEquals(batchesBeforeStale, batches.size(),
                        "Stale if_epoch request must queue nothing");

                // 6. /api/claim increments epoch without queueing any commands
                int batchesBeforeClaim = batches.size();
                HttpResponse<String> claim = rawHttp.send(
                        HttpRequest.newBuilder(URI.create(server.baseUrl() + "/api/claim?owner=ladder"))
                                .GET().build(),
                        HttpResponse.BodyHandlers.ofString());
                assertEquals(200, claim.statusCode());
                var claimJson = mapper.readTree(claim.body());
                assertTrue(claimJson.get("ok").asBoolean());
                long e3 = claimJson.get("prompt_epoch").asLong();
                assertEquals(e2 + 1, e3);
                assertEquals("ladder", claimJson.get("prompt_owner").asText());
                Thread.sleep(50);
                assertEquals(batchesBeforeClaim, batches.size(), "/api/claim must queue nothing");

                // 7. /api/prompt with owner=text increments epoch
                HttpResponse<String> promptResp = rawHttp.send(
                        HttpRequest.newBuilder(URI.create(
                                server.baseUrl() + "/api/prompt?text=dark+funk&owner=text")).GET().build(),
                        HttpResponse.BodyHandlers.ofString());
                assertEquals(200, promptResp.statusCode());
                var promptJson = mapper.readTree(promptResp.body());
                assertEquals(e3 + 1, promptJson.get("prompt_epoch").asLong());
                assertEquals("text", promptJson.get("prompt_owner").asText());

                // 8. roles=keep resolves to the last commanded roles (within 1s) even before state updates
                HttpResponse<String> roleSet = rawHttp.send(
                        HttpRequest.newBuilder(URI.create(server.baseUrl() + "/api/roles?set=auto"))
                                .GET().build(),
                        HttpResponse.BodyHandlers.ofString());
                assertEquals(200, roleSet.statusCode());
                int idxBeforeKeep = batches.size();
                HttpResponse<String> keepResp = rawHttp.send(
                        HttpRequest.newBuilder(URI.create(
                                server.baseUrl() + "/api/preset?id=keep_test&roles=keep&owner=ladder"))
                                .GET().build(),
                        HttpResponse.BodyHandlers.ofString());
                assertEquals(200, keepResp.statusCode());
                assertTrue(batches.size() > idxBeforeKeep);
                String keepBatch = batches.get(batches.size() - 1);
                assertTrue(keepBatch.contains("\"type\":\"selectPreset\",\"id\":\"keep_test\""), keepBatch);
                assertTrue(keepBatch.contains("\"type\":\"setRoles\",\"roles\":[]"),
                        "roles=keep must resolve to recently queued Auto roles: " + keepBatch);
            } finally {
                stopPoller.set(true);
            }
        }
    }
}
