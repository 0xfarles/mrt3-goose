package com.mrt3.control.api;

import java.io.IOException;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.mrt3.control.bridge.MrtBridgeServer;
import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtPreset;
import com.mrt3.control.model.MrtPresetGroup;
import com.mrt3.control.model.MrtReply;
import com.mrt3.control.model.MrtRole;
import com.mrt3.control.model.MrtState;
import com.mrt3.control.model.MrtTelemetry;

/**
 * {@link MrtApi} backed by {@code java.net.http.HttpClient} and Jackson.
 * URL builders and reply parsers are static pure functions for offline testing.
 */
public final class HttpMrtApi implements MrtApi {

    public static final String DEFAULT_BASE_URL = "http://127.0.0.1:" + MrtBridgeServer.DEFAULT_PORT;

    private static final Duration CONNECT_TIMEOUT = Duration.ofSeconds(2);
    private static final Duration REQUEST_TIMEOUT = Duration.ofSeconds(10);
    private static final ObjectMapper MAPPER = new ObjectMapper();

    private final String baseUrl;
    private final HttpClient http;

    public HttpMrtApi() {
        this(DEFAULT_BASE_URL);
    }

    public HttpMrtApi(String baseUrl) {
        this.baseUrl = baseUrl.endsWith("/") ? baseUrl.substring(0, baseUrl.length() - 1) : baseUrl;
        this.http = HttpClient.newBuilder()
                .version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(CONNECT_TIMEOUT)
                .build();
    }

    @Override
    public MrtReply status() {
        return get("/api/status");
    }

    @Override
    public MrtReply prompt(String text) {
        return get(promptPath(text));
    }

    @Override
    public MrtReply prompt(String text, String owner) {
        return get(promptPath(text, owner));
    }

    @Override
    public MrtReply selectPreset(String presetId, Set<MrtRole> pinnedRoles) {
        return get(presetPath(presetId, pinnedRoles));
    }

    @Override
    public MrtReply selectPreset(
            String presetId,
            Set<MrtRole> pinnedRoles,
            boolean keepRoles,
            String owner,
            Long ifEpoch) {
        return get(presetPath(presetId, pinnedRoles, keepRoles, owner, ifEpoch));
    }

    @Override
    public MrtReply claim(String owner) {
        return get(claimPath(owner));
    }

    @Override
    public MrtReply selectModel(String modelName) {
        return get(modelPath(modelName));
    }

    @Override
    public MrtReply roles(Set<MrtRole> roles) {
        return get(rolesPath(roles));
    }

    @Override
    public MrtReply knobs(Map<MrtKnob, Double> values) {
        return get(knobsPath(values));
    }

    @Override
    public MrtReply play() {
        return get("/api/play");
    }

    @Override
    public MrtReply stop() {
        return get("/api/stop");
    }

    @Override
    public MrtReply resetModel() {
        return get("/api/reset");
    }

    @Override
    public MrtReply rawMessage(String jsonObject) {
        try {
            HttpResponse<String> response = http.send(
                    HttpRequest.newBuilder(URI.create(baseUrl + "/api/message"))
                            .timeout(REQUEST_TIMEOUT)
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString(
                                    jsonObject == null ? "" : jsonObject, StandardCharsets.UTF_8))
                            .build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            return parse(response.statusCode(), response.body());
        } catch (IOException e) {
            return MrtReply.unreachable(e.getClass().getSimpleName()
                    + (e.getMessage() == null ? "" : ": " + e.getMessage()));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return MrtReply.unreachable("interrupted");
        }
    }

    private MrtReply get(String path) {
        try {
            HttpResponse<String> response = http.send(
                    HttpRequest.newBuilder(URI.create(baseUrl + path))
                            .timeout(REQUEST_TIMEOUT)
                            .GET()
                            .build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            return parse(response.statusCode(), response.body());
        } catch (IOException e) {
            return MrtReply.unreachable(e.getClass().getSimpleName()
                    + (e.getMessage() == null ? "" : ": " + e.getMessage()));
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return MrtReply.unreachable("interrupted");
        }
    }

    // --------------------------------------------------------- pure builders

    public static String promptPath(String text) {
        return promptPath(text, null);
    }

    public static String promptPath(String text, String owner) {
        String base = "/api/prompt?text=" + encode(text == null ? "" : text);
        if (owner != null && !owner.isBlank()) {
            base += "&owner=" + encode(owner.trim());
        }
        return base;
    }

    public static String presetPath(String presetId, Set<MrtRole> pinnedRoles) {
        return presetPath(presetId, pinnedRoles, false, null, null);
    }

    public static String presetPath(
            String presetId,
            Set<MrtRole> pinnedRoles,
            boolean keepRoles,
            String owner,
            Long ifEpoch) {
        StringBuilder sb = new StringBuilder("/api/preset?id=")
                .append(encode(presetId == null ? "" : presetId));
        if (keepRoles) {
            sb.append("&roles=keep");
        } else if (pinnedRoles != null) {
            sb.append("&roles=").append(encode(rolesQueryValue(pinnedRoles)));
        }
        if (owner != null && !owner.isBlank()) {
            sb.append("&owner=").append(encode(owner.trim()));
        }
        if (ifEpoch != null) {
            sb.append("&if_epoch=").append(ifEpoch.longValue());
        }
        return sb.toString();
    }

    public static String claimPath(String owner) {
        if (owner == null || owner.isBlank()) {
            return "/api/claim";
        }
        return "/api/claim?owner=" + encode(owner.trim());
    }

    public static String modelPath(String modelName) {
        return "/api/model?name=" + encode(modelName == null ? "" : modelName);
    }

    public static String rolesPath(Set<MrtRole> roles) {
        return "/api/roles?set=" + encode(rolesQueryValue(roles));
    }

    public static String knobsPath(Map<MrtKnob, Double> set) {
        StringBuilder sb = new StringBuilder("/api/knobs");
        char sep = '?';
        for (MrtKnob knob : MrtKnob.values()) {
            Double v = set == null ? null : set.get(knob);
            if (v != null && Double.isFinite(v)) {
                sb.append(sep).append(knob.param()).append('=')
                        .append(String.format(Locale.ROOT, "%.3f", knob.clamp(v)));
                sep = '&';
            }
        }
        return sb.toString();
    }

    private static String rolesQueryValue(Set<MrtRole> roles) {
        if (roles == null || roles.isEmpty()) {
            return "auto";
        }
        StringBuilder sb = new StringBuilder();
        for (MrtRole r : MrtRole.values()) {
            if (roles.contains(r)) {
                if (sb.length() > 0) {
                    sb.append(',');
                }
                sb.append(r.wireName());
            }
        }
        return sb.length() == 0 ? "auto" : sb.toString();
    }

    private static String encode(String s) {
        return URLEncoder.encode(s, StandardCharsets.UTF_8);
    }

    // ---------------------------------------------------------- reply parser

    public static MrtReply parse(int httpStatus, String body) {
        String raw = body == null ? "" : body;
        JsonNode root;
        try {
            root = MAPPER.readTree(raw);
        } catch (IOException e) {
            return new MrtReply(true, httpStatus, false,
                    "reply is not JSON (HTTP " + httpStatus + ")", false, null, null, raw);
        }
        if (root == null || !root.isObject()) {
            return new MrtReply(true, httpStatus, false,
                    "reply is not a JSON object (HTTP " + httpStatus + ")", false, null, null, raw);
        }

        boolean ok = root.path("ok").asBoolean(false);
        boolean superseded = root.path("superseded").asBoolean(false) || httpStatus == 412;
        long promptEpoch = root.path("prompt_epoch").asLong(0L);
        String promptOwner = root.path("prompt_owner").asText("");
        String error = root.path("error").isTextual() ? root.path("error").asText() : null;
        if (!ok && (error == null || error.isBlank())) {
            if (superseded) {
                error = promptOwner.isBlank() ? "superseded" : ("superseded by " + promptOwner);
            } else {
                error = httpStatus == 504
                        ? "Hello A2A did not take the command (HTTP 504)"
                        : "request refused (HTTP " + httpStatus + ")";
            }
        }
        boolean connected = root.path("connected").asBoolean(false);
        Boolean applied = root.has("applied") && root.get("applied").isBoolean()
                ? root.get("applied").asBoolean()
                : null;
        MrtTelemetry telemetry = parseTelemetry(root.get("telemetry"));
        MrtState state = parseState(root.get("state"), telemetry);
        return new MrtReply(true, httpStatus, ok, ok ? null : error, connected, applied, state, raw,
                superseded, promptEpoch, promptOwner);
    }

    private static MrtTelemetry parseTelemetry(JsonNode node) {
        if (node == null || !node.isObject() || node.isEmpty()) {
            return MrtTelemetry.EMPTY;
        }
        return new MrtTelemetry(
                node.path("rawInPeakL").asDouble(0.0),
                node.path("rawInPeakR").asDouble(0.0),
                node.path("modelInPeakL").asDouble(0.0),
                node.path("modelInPeakR").asDouble(0.0),
                node.path("outPeakL").asDouble(0.0),
                node.path("outPeakR").asDouble(0.0),
                node.path("frameMs").asDouble(0.0),
                node.path("busyMs").asDouble(0.0),
                node.path("micBacklogMs").asDouble(0.0),
                node.path("outQueueMs").asDouble(0.0),
                node.path("resyncEvents").asLong(0L),
                node.path("staleSteps").asLong(0L),
                node.path("timestampMs").asLong(0L));
    }

    private static MrtState parseState(JsonNode node, MrtTelemetry telemetry) {
        if (node == null || !node.isObject() || node.isEmpty()) {
            return null;
        }
        EnumSet<MrtRole> roles = parseRoles(node.get("roles"));
        List<String> localModels = new ArrayList<>();
        JsonNode modelsNode = node.get("localModels");
        if (modelsNode != null && modelsNode.isArray()) {
            for (JsonNode m : modelsNode) {
                if (m.isTextual()) {
                    localModels.add(m.asText());
                }
            }
        }
        List<MrtPresetGroup> groups = parsePresetGroups(node.get("promptPresets"));
        List<Integer> mulanTokens = new ArrayList<>();
        JsonNode tokNode = node.get("mulanTokens");
        if (tokNode != null && tokNode.isArray()) {
            for (JsonNode t : tokNode) {
                if (t.isNumber()) {
                    mulanTokens.add(t.asInt());
                }
            }
        }
        EnumMap<MrtKnob, Double> knobs = new EnumMap<>(MrtKnob.class);
        JsonNode knobsNode = node.get("knobs");
        if (knobsNode != null && knobsNode.isObject()) {
            for (MrtKnob knob : MrtKnob.values()) {
                JsonNode val = knobsNode.get(knob.param());
                if (val != null && val.isNumber() && Double.isFinite(val.asDouble())) {
                    knobs.put(knob, val.asDouble());
                }
            }
        }
        Integer silenceCountdown = (node.has("silenceCountdown") && node.get("silenceCountdown").isNumber())
                ? node.get("silenceCountdown").asInt()
                : null;
        boolean silenceCountdownStarted = node.path("silenceCountdownStarted").asBoolean(false);
        return new MrtState(
                node.path("playing").asBoolean(false),
                node.path("loading").asBoolean(false),
                node.path("mirrorGuided").asBoolean(false),
                node.path("prompt").asText(""),
                node.path("promptKind").asText(""),
                node.path("promptId").asText(""),
                roles,
                node.path("model").asText(""),
                localModels,
                groups,
                mulanTokens,
                knobs,
                telemetry,
                node.path("error").asText(""),
                silenceCountdown,
                silenceCountdownStarted);
    }

    private static List<MrtPresetGroup> parsePresetGroups(JsonNode groupsNode) {
        if (groupsNode == null || !groupsNode.isArray()) {
            return List.of();
        }
        List<MrtPresetGroup> groups = new ArrayList<>();
        for (JsonNode g : groupsNode) {
            if (!g.isObject()) {
                continue;
            }
            boolean user = g.path("user").asBoolean(false);
            String name = g.path("name").asText(user ? "Saved Presets" : "Presets");
            List<MrtPreset> presets = new ArrayList<>();
            JsonNode list = g.get("presets");
            if (list != null && list.isArray()) {
                for (JsonNode p : list) {
                    if (!p.isObject()) {
                        continue;
                    }
                    presets.add(new MrtPreset(
                            p.path("id").asText(""),
                            p.path("title").asText(""),
                            parseRoles(p.get("roles")),
                            p.path("hasPreview").asBoolean(false),
                            user));
                }
            }
            groups.add(new MrtPresetGroup(name, user, presets));
        }
        return groups;
    }

    private static EnumSet<MrtRole> parseRoles(JsonNode rolesNode) {
        EnumSet<MrtRole> roles = EnumSet.noneOf(MrtRole.class);
        if (rolesNode != null && rolesNode.isArray()) {
            for (JsonNode r : rolesNode) {
                MrtRole parsed = r.isTextual() ? MrtRole.byWireName(r.asText()) : null;
                if (parsed != null) {
                    roles.add(parsed);
                }
            }
        }
        return roles;
    }
}
