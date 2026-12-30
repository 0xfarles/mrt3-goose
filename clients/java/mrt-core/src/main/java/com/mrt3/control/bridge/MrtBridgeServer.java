package com.mrt3.control.bridge;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.DirectoryStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.EnumMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.mrt3.control.model.MrtKnob;
import com.mrt3.control.model.MrtRole;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

/**
 * Embedded or standalone HTTP proxy bridge for Magenta RealTime 3 "Hello A2A".
 *
 * <p>At launch, Hello A2A loads its web UI from {@code http://localhost:62422}
 * if a server is listening there. This server serves Hello A2A's bundled UI
 * unchanged plus {@code /__bridge.js}, which intercepts {@code window.updateState}
 * and {@code window.handleNativeEvent} and forwards queued commands over
 * {@code window.webkit.messageHandlers.auHost.postMessage(...)}.
 *
 * <p>Key invariants:
 * <ul>
 *   <li>Only pages with {@code window.webkit.messageHandlers.auHost} poll the queue.</li>
 *   <li>Per-page {@code sid} session ID supersedes stale pollers immediately on relaunch
 *       and resets stale state/telemetry.</li>
 *   <li>Per-command IDs are removed from the queue on {@code 504} timeout so timed-out
 *       commands never fire late on reconnect.</li>
 *   <li>{@code /api/model} rejects with {@code 409 Conflict} while {@code loading == true}.</li>
 *   <li>{@code /api/preset} waits for {@code state.promptId == id} and reports {@code applied}.</li>
 *   <li>{@code /api/knobs} always emits {@link MrtKnob#MIRROR_MODE} before {@link MrtKnob#LIVE_INPUT_STYLE}.</li>
 * </ul>
 */
public final class MrtBridgeServer implements AutoCloseable {

    private static final Logger LOG = LoggerFactory.getLogger(MrtBridgeServer.class);
    private static final ObjectMapper MAPPER = new ObjectMapper();

    public static final int DEFAULT_PORT = 62422;

    private record QueuedCmd(long id, String json) {
    }

    private final Path uiDir;
    private final int requestedPort;
    private final boolean bindIpv6;
    private final boolean daemonThreads;
    private final String bridgeJs;

    private final Object lock = new Object();
    private final List<QueuedCmd> queue = new ArrayList<>();
    private final Set<Long> deliveredIds = new HashSet<>();
    private long nextCmdId;
    private String activeSessionId = "";
    private long pollEpoch;
    private long promptEpoch;
    private String promptOwner = "";
    private String lastQueuedRolesCmd;
    private long lastQueuedRolesMs;
    private String stateJson = "{}";
    private long stateSeq;
    private String telemetryJson = "{}";
    private long lastPollMs;

    private volatile long deliveryTimeoutMs = 3000L;
    private volatile long applyWaitMs = 2500L;

    private final List<HttpServer> servers = new ArrayList<>();
    private ExecutorService executor;
    private int boundPort = -1;

    public MrtBridgeServer(Path uiDir) {
        this(uiDir, DEFAULT_PORT, true, true);
    }

    public MrtBridgeServer(Path uiDir, int port, boolean bindIpv6, boolean daemonThreads) {
        this.uiDir = uiDir;
        this.requestedPort = port;
        this.bindIpv6 = bindIpv6;
        this.daemonThreads = daemonThreads;
        this.bridgeJs = buildBridgeJs();
    }

    void setTimeoutsForTest(long deliveryTimeoutMs, long applyWaitMs) {
        this.deliveryTimeoutMs = Math.max(50L, deliveryTimeoutMs);
        this.applyWaitMs = Math.max(50L, applyWaitMs);
    }

    /**
     * Locates {@code <app>/Contents/Resources/ui} from an explicit path or
     * standard macOS install locations ({@code /Applications},
     * {@code ~/Applications}, {@code ~/Downloads}).
     */
    public static Path findHelloA2aUi(String explicitPath) throws IOException {
        List<Path> candidates = new ArrayList<>();
        if (explicitPath != null && !explicitPath.isBlank()) {
            Path p = Paths.get(explicitPath.trim());
            candidates.add(p);
            candidates.add(p.resolve("Contents/Resources/ui"));
        } else {
            String home = System.getProperty("user.home");
            Path[] roots = new Path[] {
                Paths.get("/Applications"),
                Paths.get(home, "Applications"),
                Paths.get(home, "Downloads")
            };
            for (Path root : roots) {
                if (!Files.isDirectory(root)) {
                    continue;
                }
                try (DirectoryStream<Path> ds = Files.newDirectoryStream(root, "*Hello A2A*.app")) {
                    for (Path app : ds) {
                        candidates.add(app.resolve("Contents/Resources/ui"));
                    }
                }
            }
        }
        for (Path candidate : candidates) {
            if (Files.isRegularFile(candidate.resolve("index.html"))) {
                return candidate.toRealPath();
            }
        }
        return null;
    }

    /** Starts listening on loopback IPv4 (and optionally IPv6). */
    public synchronized int start() throws IOException {
        if (!servers.isEmpty()) {
            return boundPort;
        }
        executor = Executors.newCachedThreadPool(r -> {
            Thread t = new Thread(r, "mrt-bridge-http");
            t.setDaemon(daemonThreads);
            return t;
        });

        HttpServer v4 = HttpServer.create(
                new InetSocketAddress(InetAddress.getByName("127.0.0.1"), requestedPort), 32);
        v4.createContext("/", this::handle);
        v4.setExecutor(executor);
        v4.start();
        servers.add(v4);
        boundPort = v4.getAddress().getPort();

        if (bindIpv6) {
            try {
                HttpServer v6 = HttpServer.create(
                        new InetSocketAddress(InetAddress.getByName("::1"), boundPort), 32);
                v6.createContext("/", this::handle);
                v6.setExecutor(executor);
                v6.start();
                servers.add(v6);
            } catch (IOException e) {
                LOG.warn("IPv6 loopback ::1:{} unavailable ({}); IPv4 active. "
                        + "If Hello A2A resolves localhost to ::1, restart after freeing ::1.",
                        boundPort, e.getMessage());
            }
        }
        LOG.info("MrtBridgeServer listening on http://127.0.0.1:{} (ui={})", boundPort, uiDir);
        return boundPort;
    }

    public int port() {
        return boundPort;
    }

    public String baseUrl() {
        if (boundPort <= 0) {
            throw new IllegalStateException("MrtBridgeServer is not started");
        }
        return "http://127.0.0.1:" + boundPort;
    }

    public boolean isConnected() {
        synchronized (lock) {
            return connectedLocked();
        }
    }

    @Override
    public synchronized void close() {
        for (HttpServer s : servers) {
            s.stop(0);
        }
        servers.clear();
        synchronized (lock) {
            lock.notifyAll();
        }
        if (executor != null) {
            executor.shutdownNow();
            executor = null;
        }
        boundPort = -1;
    }

    public static void main(String[] args) throws Exception {
        Path ui = findHelloA2aUi(args.length > 0 ? args[0] : null);
        if (ui == null) {
            System.err.println("Could not find MRT3 - Hello A2A.app. Pass its path as arg[0].");
            System.exit(1);
        }
        MrtBridgeServer server = new MrtBridgeServer(ui, DEFAULT_PORT, true, false);
        try {
            server.start();
            System.out.println("MrtBridgeServer serving " + ui + " on " + server.baseUrl());
            System.out.println("Launch Hello A2A now (quit it first if already open).");
        } catch (IOException e) {
            System.err.println("Could not bind port " + DEFAULT_PORT + ": " + e.getMessage());
            System.exit(1);
        }
    }

    // --------------------------------------------------------------- routing

    private void handle(HttpExchange ex) throws IOException {
        try {
            String path = ex.getRequestURI().getPath();
            String host = ex.getRequestHeaders().getFirst("Host");
            if (host == null || !host.matches("(?i)(localhost|127\\.0\\.0\\.1|\\[::1\\])(:\\d+)?")) {
                send(ex, 403, "application/json", "{\"ok\":false,\"error\":\"bad Host header\"}\n");
                return;
            }
            String origin = ex.getRequestHeaders().getFirst("Origin");
            boolean ownOrigin = origin == null
                    || origin.matches("(?i)http://(localhost|127\\.0\\.0\\.1|\\[::1\\]):" + boundPort);
            String fetchSite = ex.getRequestHeaders().getFirst("Sec-Fetch-Site");

            if (path.startsWith("/api/")) {
                if (origin != null) {
                    send(ex, 403, "application/json",
                            "{\"ok\":false,\"error\":\"browser requests are not allowed\"}\n");
                    return;
                }
                if (fetchSite != null && !fetchSite.isBlank()
                        && !fetchSite.equalsIgnoreCase("none")
                        && !fetchSite.equalsIgnoreCase("same-origin")) {
                    send(ex, 403, "application/json",
                            "{\"ok\":false,\"error\":\"cross-site Sec-Fetch-Site rejected\"}\n");
                    return;
                }
                handleApi(ex, path.substring(5));
            } else if (path.equals("/__bridge.js")) {
                send(ex, 200, "text/javascript; charset=utf-8", bridgeJs);
            } else if (path.equals("/__bridge/next")) {
                if (!ownOrigin) {
                    send(ex, 403, "text/plain", "forbidden");
                    return;
                }
                handleNext(ex);
            } else if (path.equals("/__bridge/state")) {
                if (!ownOrigin) {
                    send(ex, 403, "text/plain", "forbidden");
                    return;
                }
                Map<String, String> q = parseQuery(ex.getRequestURI().getRawQuery());
                String sid = q.getOrDefault("sid", "").trim();
                String body = new String(readAll(ex.getRequestBody(), 262144), StandardCharsets.UTF_8).trim();
                synchronized (lock) {
                    if (acceptSessionPostLocked(sid)) {
                        if (isJsonObject(body)) {
                            stateJson = body;
                            stateSeq++;
                        }
                        lastPollMs = System.currentTimeMillis();
                        lock.notifyAll();
                    }
                }
                send(ex, 200, "text/plain", "ok");
            } else if (path.equals("/__bridge/telemetry")) {
                if (!ownOrigin) {
                    send(ex, 403, "text/plain", "forbidden");
                    return;
                }
                Map<String, String> q = parseQuery(ex.getRequestURI().getRawQuery());
                String sid = q.getOrDefault("sid", "").trim();
                String body = new String(readAll(ex.getRequestBody(), 16384), StandardCharsets.UTF_8).trim();
                synchronized (lock) {
                    if (acceptSessionPostLocked(sid)) {
                        if (isJsonObject(body)) {
                            telemetryJson = body;
                        }
                        lastPollMs = System.currentTimeMillis();
                    }
                }
                send(ex, 200, "text/plain", "ok");
            } else {
                serveUiFile(ex, path);
            }
        } catch (Exception e) {
            try {
                send(ex, 500, "application/json",
                        "{\"ok\":false,\"error\":" + quote(String.valueOf(e)) + "}\n");
            } catch (IOException ignored) {
                // response already committed or client closed
            }
        } finally {
            ex.close();
        }
    }

    private boolean acceptSessionPostLocked(String sid) {
        if (sid.isEmpty()) {
            return true; // legacy / test caller without session ID
        }
        if (activeSessionId.isEmpty() || !connectedLocked()) {
            activeSessionId = sid;
            return true;
        }
        return activeSessionId.equals(sid);
    }

    private void serveUiFile(HttpExchange ex, String path) throws IOException {
        if (uiDir == null) {
            send(ex, 404, "text/plain", "UI directory not configured");
            return;
        }
        String rel = path.equals("/") ? "/index.html" : path;
        Path file = uiDir.resolve(rel.substring(1)).normalize();
        if (!file.startsWith(uiDir) || !Files.isRegularFile(file)) {
            send(ex, 404, "text/plain", "not found");
            return;
        }
        byte[] data = Files.readAllBytes(file);
        String name = file.getFileName().toString().toLowerCase(Locale.ROOT);
        if (name.equals("index.html")) {
            String html = new String(data, StandardCharsets.UTF_8);
            String tag = "<script src=\"/__bridge.js\"></script>";
            Matcher m = Pattern.compile("(?i)<head[^>]*>").matcher(html);
            html = m.find() ? html.substring(0, m.end()) + tag + html.substring(m.end()) : tag + html;
            data = html.getBytes(StandardCharsets.UTF_8);
        }
        ex.getResponseHeaders().set("Cache-Control", "no-store");
        send(ex, 200, mime(name), data);
    }

    private void handleNext(HttpExchange ex) throws IOException, InterruptedException {
        Map<String, String> q = parseQuery(ex.getRequestURI().getRawQuery());
        String sid = q.getOrDefault("sid", "").trim();

        List<QueuedCmd> batch;
        long myEpoch;
        boolean superseded = false;

        synchronized (lock) {
            if (!sid.isEmpty() && !sid.equals(activeSessionId)) {
                // Fresh Hello A2A page load supersedes any prior session immediately
                activeSessionId = sid;
                promptEpoch++;
                promptOwner = "";
                stateJson = "{}";
                telemetryJson = "{}";
                stateSeq++;
            }
            myEpoch = ++pollEpoch;
            lastPollMs = System.currentTimeMillis();
            lock.notifyAll();

            long deadline = System.currentTimeMillis() + 20000;
            while (queue.isEmpty() && !servers.isEmpty() && pollEpoch == myEpoch) {
                long left = deadline - System.currentTimeMillis();
                if (left <= 0) {
                    break;
                }
                lock.wait(left);
            }
            if (pollEpoch != myEpoch) {
                superseded = true;
                batch = List.of();
            } else {
                batch = new ArrayList<>(queue);
                queue.clear();
                lastPollMs = System.currentTimeMillis();
            }
        }

        if (superseded) {
            ex.getResponseHeaders().set("X-Bridge-Superseded", "1");
            send(ex, 200, "application/json", "[]");
            return;
        }

        StringBuilder out = new StringBuilder("[");
        for (int i = 0; i < batch.size(); i++) {
            if (i > 0) {
                out.append(',');
            }
            out.append(batch.get(i).json());
        }
        out.append(']');
        send(ex, 200, "application/json", out.toString());

        if (!batch.isEmpty()) {
            synchronized (lock) {
                for (QueuedCmd cmd : batch) {
                    deliveredIds.add(cmd.id());
                }
                if (deliveredIds.size() > 2048) {
                    long cutoff = nextCmdId - 1024;
                    deliveredIds.removeIf(id -> id < cutoff);
                }
                lock.notifyAll();
            }
        }
    }

    // ------------------------------------------------------------------ api

    private void handleApi(HttpExchange ex, String what) throws IOException, InterruptedException {
        Map<String, String> q = parseQuery(ex.getRequestURI().getRawQuery());
        String body = new String(readAll(ex.getRequestBody(), 65536), StandardCharsets.UTF_8).trim();
        List<String> cmds = new ArrayList<>();
        String wantPrompt = null;
        String wantPresetId = null;
        boolean rejectIfLoading = false;
        boolean isPromptWrite = false;
        boolean isClaim = false;
        String reqOwner = sanitizeOwner(q.get("owner"));
        Long ifEpoch = null;
        boolean keepRoles = false;
        String explicitRolesCmd = null;

        switch (what) {
            case "status":
                break;

            case "claim":
                isClaim = true;
                break;

            case "prompt": {
                String text = q.containsKey("text") ? q.get("text") : body;
                text = text.replaceAll("[\\r\\n\\t]+", " ").trim();
                if (text.length() > 300) {
                    fail(ex, 400, "prompt is limited to 300 characters");
                    return;
                }
                isPromptWrite = true;
                cmds.add(text.isEmpty()
                        ? "{\"type\":\"clearPrompt\"}"
                        : "{\"type\":\"textPrompt\",\"value\":" + quote(text) + "}");
                wantPrompt = text;
                if (q.containsKey("roles") && !q.get("roles").isBlank()) {
                    String rawRoles = q.get("roles").trim();
                    if ("keep".equalsIgnoreCase(rawRoles)) {
                        keepRoles = true;
                    } else {
                        String r = rolesCommand(rawRoles);
                        if (r == null) {
                            fail(ex, 400, "roles must be bass, drums, other, auto, or keep");
                            return;
                        }
                        explicitRolesCmd = r;
                        cmds.add(r);
                    }
                }
                break;
            }

            case "preset": {
                String id = q.containsKey("id") ? q.get("id") : body;
                id = id == null ? "" : id.trim();
                if (id.isEmpty() || id.contains("/") || id.startsWith(".")) {
                    fail(ex, 400, "invalid preset id");
                    return;
                }
                if (q.containsKey("if_epoch") && !q.get("if_epoch").isBlank()) {
                    try {
                        long parsedEpoch = Long.parseLong(q.get("if_epoch").trim());
                        if (parsedEpoch < 0) {
                            fail(ex, 400, "invalid if_epoch");
                            return;
                        }
                        ifEpoch = parsedEpoch;
                    } catch (NumberFormatException e) {
                        fail(ex, 400, "invalid if_epoch");
                        return;
                    }
                }
                isPromptWrite = true;
                wantPresetId = id;
                cmds.add("{\"type\":\"selectPreset\",\"id\":" + quote(id) + "}");
                if (q.containsKey("roles") && !q.get("roles").isBlank()) {
                    String rawRoles = q.get("roles").trim();
                    if ("keep".equalsIgnoreCase(rawRoles)) {
                        keepRoles = true;
                    } else {
                        String r = rolesCommand(rawRoles);
                        if (r == null) {
                            fail(ex, 400, "roles must be bass, drums, other, auto, or keep");
                            return;
                        }
                        explicitRolesCmd = r;
                        cmds.add(r);
                    }
                }
                break;
            }

            case "model": {
                String name = q.containsKey("name") ? q.get("name") : body;
                name = name == null ? "" : name.trim();
                if (name.isEmpty()) {
                    fail(ex, 400, "model name required");
                    return;
                }
                rejectIfLoading = true;
                cmds.add("{\"type\":\"selectModel\",\"name\":" + quote(name) + "}");
                break;
            }

            case "roles": {
                String r = rolesCommand(q.containsKey("set") ? q.get("set") : body);
                if (r == null) {
                    fail(ex, 400, "give ?set= with bass, drums, other (comma separated), or auto");
                    return;
                }
                explicitRolesCmd = r;
                cmds.add(r);
                break;
            }

            case "mirror": {
                double v = parseFinite(q.getOrDefault("value", ""));
                if (!(v >= 0.0 && v <= 1.0)) {
                    fail(ex, 400, "mirror must be between 0 and 1");
                    return;
                }
                cmds.add("{\"type\":\"setMirror\",\"value\":" + v + "}");
                break;
            }

            case "knobs": {
                EnumMap<MrtKnob, Double> ordered = new EnumMap<>(MrtKnob.class);
                for (Map.Entry<String, String> entry : q.entrySet()) {
                    MrtKnob knob = MrtKnob.byParam(entry.getKey());
                    if (knob == null) {
                        fail(ex, 400, "unknown knob: " + entry.getKey());
                        return;
                    }
                    double v = parseFinite(entry.getValue());
                    if (!(v >= knob.min() && v <= knob.max())) {
                        fail(ex, 400, knob.param() + " must be from " + knob.min() + " to " + knob.max());
                        return;
                    }
                    ordered.put(knob, v);
                }
                // EnumMap iterates in MrtKnob declaration order (MIRROR_MODE before LIVE_INPUT_STYLE)
                for (Map.Entry<MrtKnob, Double> entry : ordered.entrySet()) {
                    MrtKnob knob = entry.getKey();
                    double v = entry.getValue();
                    if (knob.messageType() != null) {
                        cmds.add("{\"type\":" + quote(knob.messageType()) + ",\"value\":" + v + "}");
                    } else {
                        cmds.add("{\"type\":\"param\",\"index\":" + knob.paramIndex() + ",\"value\":" + v + "}");
                    }
                }
                break;
            }

            case "play":
                cmds.add("{\"type\":\"togglePlay\",\"value\":true}");
                break;

            case "stop":
                cmds.add("{\"type\":\"togglePlay\",\"value\":false}");
                break;

            case "reset":
                cmds.add("{\"type\":\"resetModel\"}");
                break;

            case "message": {
                try {
                    JsonNode node = MAPPER.readTree(body);
                    if (node == null || !node.isObject()
                            || !node.path("type").isTextual()
                            || node.path("type").asText().isBlank()) {
                        fail(ex, 400, "POST a JSON object with a non-empty string \"type\"");
                        return;
                    }
                    cmds.add(MAPPER.writeValueAsString(node));
                } catch (IOException e) {
                    fail(ex, 400, "invalid JSON object: " + e.getMessage());
                    return;
                }
                break;
            }

            default:
                fail(ex, 404, "unknown endpoint: " + what);
                return;
        }

        boolean delivered = true;
        boolean applied = false;
        boolean trackApplied = wantPrompt != null || wantPresetId != null;
        String snapState;
        String snapTelemetry;
        boolean isConn;
        long snapEpoch;
        String snapOwner;

        synchronized (lock) {
            if (isClaim) {
                promptEpoch++;
                promptOwner = reqOwner;
            } else if (!cmds.isEmpty()) {
                if (!connectedLocked()) {
                    fail(ex, 409, "Hello A2A is not connected. Start bridge first, then open Hello A2A.");
                    return;
                }
                if (rejectIfLoading && isStateLoading(stateJson)) {
                    fail(ex, 409, "Hello A2A is currently loading a model; wait until load completes.");
                    return;
                }
                if (isPromptWrite) {
                    if (ifEpoch != null) {
                        if (promptEpoch != ifEpoch.longValue()) {
                            String supersededBody = "{\"ok\":false,\"superseded\":true"
                                    + ",\"connected\":" + connectedLocked()
                                    + ",\"prompt_epoch\":" + promptEpoch
                                    + ",\"prompt_owner\":" + quote(promptOwner)
                                    + ",\"state\":" + stateJson
                                    + ",\"telemetry\":" + telemetryJson
                                    + "}\n";
                            send(ex, 412, "application/json", supersededBody);
                            return;
                        }
                    } else {
                        promptEpoch++;
                        promptOwner = reqOwner;
                    }
                }
                List<String> effectiveCmds = new ArrayList<>(cmds);
                long nowMs = System.currentTimeMillis();
                if (keepRoles) {
                    String keepCmd = resolveKeepRolesLocked(nowMs);
                    if (keepCmd != null) {
                        effectiveCmds.add(keepCmd);
                    }
                } else if (explicitRolesCmd != null) {
                    lastQueuedRolesCmd = explicitRolesCmd;
                    lastQueuedRolesMs = nowMs;
                }
                Set<Long> myIds = new HashSet<>();
                for (String c : effectiveCmds) {
                    long id = ++nextCmdId;
                    queue.add(new QueuedCmd(id, c));
                    myIds.add(id);
                }
                lock.notifyAll();

                long deadline = System.currentTimeMillis() + deliveryTimeoutMs;
                while (!deliveredIds.containsAll(myIds) && System.currentTimeMillis() < deadline) {
                    long left = deadline - System.currentTimeMillis();
                    if (left <= 0) {
                        break;
                    }
                    lock.wait(Math.min(50L, left));
                }
                delivered = deliveredIds.containsAll(myIds);

                if (!delivered) {
                    // Remove undelivered commands so timed-out requests never fire late on reconnect
                    queue.removeIf(item -> myIds.contains(item.id()));
                } else if (wantPrompt != null) {
                    long applyDeadline = System.currentTimeMillis() + applyWaitMs;
                    while (!(applied = wantPrompt.equals(extractStateText(stateJson, "prompt")))
                            && System.currentTimeMillis() < applyDeadline) {
                        long left = applyDeadline - System.currentTimeMillis();
                        if (left <= 0) {
                            break;
                        }
                        lock.wait(Math.min(50L, left));
                    }
                } else if (wantPresetId != null) {
                    long applyDeadline = System.currentTimeMillis() + applyWaitMs;
                    while (!(applied = wantPresetId.equals(extractStateText(stateJson, "promptId")))
                            && System.currentTimeMillis() < applyDeadline) {
                        long left = applyDeadline - System.currentTimeMillis();
                        if (left <= 0) {
                            break;
                        }
                        lock.wait(Math.min(50L, left));
                    }
                } else {
                    long seen = stateSeq;
                    long waitEnd = System.currentTimeMillis() + 350L;
                    while (stateSeq == seen && System.currentTimeMillis() < waitEnd) {
                        lock.wait(25L);
                    }
                }
            }
            snapState = stateJson;
            snapTelemetry = telemetryJson;
            isConn = connectedLocked();
            snapEpoch = promptEpoch;
            snapOwner = promptOwner;
        }

        StringBuilder out = new StringBuilder("{\"ok\":").append(delivered);
        if (!cmds.isEmpty()) {
            out.append(",\"delivered\":").append(delivered);
        }
        if (trackApplied) {
            out.append(",\"applied\":").append(applied);
        }
        out.append(",\"connected\":").append(isConn)
                .append(",\"prompt_epoch\":").append(snapEpoch)
                .append(",\"prompt_owner\":").append(quote(snapOwner))
                .append(",\"state\":").append(snapState)
                .append(",\"telemetry\":").append(snapTelemetry)
                .append("}\n");
        send(ex, delivered ? 200 : 504, "application/json", out.toString());
    }

    private String resolveKeepRolesLocked(long nowMs) {
        if (lastQueuedRolesCmd != null && (nowMs - lastQueuedRolesMs) <= 1000L) {
            return lastQueuedRolesCmd;
        }
        return rolesCommandFromStateJson(stateJson);
    }

    private static String rolesCommandFromStateJson(String json) {
        try {
            JsonNode n = MAPPER.readTree(json);
            if (n == null || !n.has("roles") || !n.get("roles").isArray()) {
                return null;
            }
            List<String> roles = new ArrayList<>();
            for (JsonNode r : n.get("roles")) {
                if (r.isTextual()) {
                    MrtRole parsed = MrtRole.byWireName(r.asText());
                    if (parsed != null && !roles.contains(parsed.wireName())) {
                        roles.add(parsed.wireName());
                    }
                }
            }
            StringBuilder sb = new StringBuilder("{\"type\":\"setRoles\",\"roles\":[");
            for (int i = 0; i < roles.size(); i++) {
                if (i > 0) {
                    sb.append(',');
                }
                sb.append(quote(roles.get(i)));
            }
            return sb.append("]}").toString();
        } catch (IOException e) {
            return null;
        }
    }

    private static String sanitizeOwner(String raw) {
        if (raw == null) {
            return "anon";
        }
        String trimmed = raw.trim();
        if (trimmed.isEmpty()) {
            return "anon";
        }
        return trimmed.length() > 64 ? trimmed.substring(0, 64) : trimmed;
    }

    private boolean connectedLocked() {
        return lastPollMs > 0 && (System.currentTimeMillis() - lastPollMs) < 30000;
    }

    private static boolean isJsonObject(String raw) {
        if (raw == null || raw.isEmpty() || !raw.startsWith("{")) {
            return false;
        }
        try {
            JsonNode n = MAPPER.readTree(raw);
            return n != null && n.isObject();
        } catch (IOException e) {
            return false;
        }
    }

    private static boolean isStateLoading(String json) {
        try {
            JsonNode n = MAPPER.readTree(json);
            return n != null && n.path("loading").asBoolean(false);
        } catch (IOException e) {
            return false;
        }
    }

    private static String extractStateText(String json, String field) {
        try {
            JsonNode n = MAPPER.readTree(json);
            return n != null && n.has(field) && n.get(field).isTextual()
                    ? n.get(field).asText()
                    : "";
        } catch (IOException e) {
            return "";
        }
    }

    private static double parseFinite(String raw) {
        try {
            double v = Double.parseDouble(raw);
            return Double.isFinite(v) ? v : Double.NaN;
        } catch (NumberFormatException e) {
            return Double.NaN;
        }
    }

    static String rolesCommand(String list) {
        List<String> roles = new ArrayList<>();
        if (list != null) {
            for (String token : list.toLowerCase(Locale.ROOT).split("[,+\\s]+")) {
                if (token.isEmpty() || token.equals("auto")) {
                    continue;
                }
                MrtRole role = MrtRole.byWireName(token);
                if (role == null) {
                    return null;
                }
                if (!roles.contains(role.wireName())) {
                    roles.add(role.wireName());
                }
            }
        }
        StringBuilder sb = new StringBuilder("{\"type\":\"setRoles\",\"roles\":[");
        for (int i = 0; i < roles.size(); i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append(quote(roles.get(i)));
        }
        return sb.append("]}").toString();
    }

    // --------------------------------------------------------------- helpers

    private void fail(HttpExchange ex, int code, String msg) throws IOException {
        boolean conn;
        long ep;
        String own;
        synchronized (lock) {
            conn = connectedLocked();
            ep = promptEpoch;
            own = promptOwner;
        }
        send(ex, code, "application/json",
                "{\"ok\":false,\"error\":" + quote(msg)
                        + ",\"connected\":" + conn
                        + ",\"prompt_epoch\":" + ep
                        + ",\"prompt_owner\":" + quote(own)
                        + "}\n");
    }

    private static void send(HttpExchange ex, int code, String type, String body) throws IOException {
        send(ex, code, type, body.getBytes(StandardCharsets.UTF_8));
    }

    private static void send(HttpExchange ex, int code, String type, byte[] body) throws IOException {
        ex.getResponseHeaders().set("Content-Type", type);
        ex.sendResponseHeaders(code, body.length == 0 ? -1 : body.length);
        if (body.length > 0) {
            try (OutputStream os = ex.getResponseBody()) {
                os.write(body);
            }
        }
    }

    private static byte[] readAll(InputStream in, int max) throws IOException {
        byte[] buf = new byte[max];
        int n = 0;
        int k;
        while (n < max && (k = in.read(buf, n, max - n)) > 0) {
            n += k;
        }
        return Arrays.copyOf(buf, n);
    }

    private static Map<String, String> parseQuery(String raw) {
        Map<String, String> m = new LinkedHashMap<>();
        if (raw == null || raw.isEmpty()) {
            return m;
        }
        for (String pair : raw.split("&")) {
            int eq = pair.indexOf('=');
            try {
                String k = URLDecoder.decode(eq < 0 ? pair : pair.substring(0, eq), StandardCharsets.UTF_8);
                String v = eq < 0 ? "" : URLDecoder.decode(pair.substring(eq + 1), StandardCharsets.UTF_8);
                m.put(k, v);
            } catch (IllegalArgumentException ignored) {
                // skip malformed escape
            }
        }
        return m;
    }

    private static String mime(String name) {
        String ext = name.contains(".") ? name.substring(name.lastIndexOf('.') + 1) : "";
        return switch (ext) {
            case "html" -> "text/html; charset=utf-8";
            case "js", "mjs" -> "text/javascript; charset=utf-8";
            case "css" -> "text/css; charset=utf-8";
            case "json", "map" -> "application/json";
            case "svg" -> "image/svg+xml";
            case "png" -> "image/png";
            case "jpg", "jpeg" -> "image/jpeg";
            case "gif" -> "image/gif";
            case "ico" -> "image/x-icon";
            case "woff" -> "font/woff";
            case "woff2" -> "font/woff2";
            case "ttf" -> "font/ttf";
            case "wasm" -> "application/wasm";
            case "m4a" -> "audio/mp4";
            case "mp3" -> "audio/mpeg";
            case "wav" -> "audio/wav";
            default -> "application/octet-stream";
        };
    }

    static String quote(String s) {
        StringBuilder sb = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            if (c == '"' || c == '\\') {
                sb.append('\\').append(c);
            } else if (c < 0x20 || c == 0x2028 || c == 0x2029) {
                sb.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
            } else {
                sb.append(c);
            }
        }
        return sb.append('"').toString();
    }

    static String knobIndexJson() {
        StringBuilder sb = new StringBuilder("{");
        boolean first = true;
        for (MrtKnob knob : MrtKnob.values()) {
            if (knob.paramIndex() < 0) {
                continue;
            }
            if (!first) {
                sb.append(',');
            }
            first = false;
            sb.append(quote(knob.param())).append(':').append(knob.paramIndex());
        }
        return sb.append('}').toString();
    }

    private static String buildBridgeJs() {
        return String.join("\n",
                "(function () {",
                "  'use strict';",
                "  var sid = 's_' + Math.random().toString(36).slice(2) + '_' + Date.now().toString(36);",
                "  var sidParam = '?sid=' + encodeURIComponent(sid);",
                "  var realState = null, realEvent = null, last = {}, sent = '', stateTimer = null;",
                "  var latestFrame = null, lastTelMs = 0, pollStarted = false, needResendOnReconnect = true;",
                "  var KNOBS = " + knobIndexJson() + ";",
                "  function hasAuHost() {",
                "    return !!(window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.auHost);",
                "  }",
                "  function summary() {",
                "    var p = last.currentPrompt || null, s = last.settings || {};",
                "    return JSON.stringify({",
                "      playing: !!last.isPlaying,",
                "      loading: !!last.isLoading,",
                "      mirrorGuided: !!last.mirrorGuided,",
                "      prompt: p && p.name ? String(p.name) : '',",
                "      promptKind: p && p.kind ? String(p.kind) : '',",
                "      promptId: p && p.id ? String(p.id) : '',",
                "      roles: last.roles || [],",
                "      model: s.modelName || '',",
                "      localModels: last.localModels || [],",
                "      promptPresets: last.promptPresets || [],",
                "      mulanTokens: last.mulanTokens || [],",
                "      encoderStatus: last.encoderStatus === undefined ? null : last.encoderStatus,",
                "      silenceCountdown: typeof last.silenceCountdown === 'number' ? last.silenceCountdown : null,",
                "      silenceCountdownStarted: !!last.silenceCountdownStarted,",
                "      knobs: knobs(),",
                "      error: last.error || ''",
                "    });",
                "  }",
                "  function knobs() {",
                "    var p = last.params || {}, out = {};",
                "    for (var name in KNOBS) {",
                "      var v = p[KNOBS[name]];",
                "      if (typeof v === 'number' && isFinite(v)) out[name] = Math.round(v * 1000) / 1000;",
                "    }",
                "    return out;",
                "  }",
                "  function reportState(force) {",
                "    stateTimer = null;",
                "    if (!hasAuHost()) return;",
                "    var body = summary();",
                "    if (!force && body === sent) return;",
                "    sent = body;",
                "    fetch('/__bridge/state' + sidParam, {method: 'POST', body: body}).catch(function () { sent = ''; });",
                "  }",
                "  function reportTelemetry() {",
                "    if (!hasAuHost()) return;",
                "    var f = latestFrame;",
                "    if (!f) return;",
                "    var now = Date.now();",
                "    if (now - lastTelMs < 90) return;",
                "    lastTelMs = now;",
                "    var payload = JSON.stringify({",
                "      rawInPeakL: f.rawInPeakL || 0, rawInPeakR: f.rawInPeakR || 0,",
                "      modelInPeakL: f.modelInPeakL || 0, modelInPeakR: f.modelInPeakR || 0,",
                "      outPeakL: f.outPeakL || 0, outPeakR: f.outPeakR || 0,",
                "      frameMs: f.frameMs || 0, busyMs: f.busyMs || 0,",
                "      micBacklogMs: f.micBacklogMs || 0, outQueueMs: f.outQueueMs || 0,",
                "      resyncEvents: f.resyncEvents || 0, staleSteps: f.staleSteps || 0,",
                "      timestampMs: now",
                "    });",
                "    fetch('/__bridge/telemetry' + sidParam, {method: 'POST', body: payload}).catch(function () { });",
                "  }",
                "  function wrappedState(state) {",
                "    try {",
                "      if (state && typeof state === 'object') {",
                "        for (var k in state) { if (k !== 'inputLevels') last[k] = state[k]; }",
                "        if (state.inputLevels && !last.isPlaying) {",
                "          latestFrame = { modelInPeakL: state.inputLevels.peakL || 0,",
                "            modelInPeakR: state.inputLevels.peakR || 0,",
                "            rawInPeakL: state.inputLevels.peakL || 0, rawInPeakR: state.inputLevels.peakR || 0,",
                "            outPeakL: 0, outPeakR: 0, frameMs: 0, busyMs: 0,",
                "            micBacklogMs: 0, outQueueMs: 0, resyncEvents: 0, staleSteps: 0 };",
                "          reportTelemetry();",
                "        }",
                "      }",
                "      if (!stateTimer) stateTimer = setTimeout(function () { reportState(false); }, 120);",
                "    } catch (e) { }",
                "    if (realState) return realState.apply(window, arguments);",
                "  }",
                "  function wrappedEvent(ev) {",
                "    try {",
                "      if (ev && ev.name === 'frame' && ev.value) {",
                "        latestFrame = ev.value;",
                "        reportTelemetry();",
                "      }",
                "    } catch (e) { }",
                "    if (realEvent) return realEvent.apply(window, arguments);",
                "  }",
                "  function stateGetter() { return wrappedState; }",
                "  function eventGetter() { return wrappedEvent; }",
                "  function install() {",
                "    var ds = Object.getOwnPropertyDescriptor(window, 'updateState');",
                "    if (!ds || ds.get !== stateGetter) {",
                "      realState = ds && typeof ds.value === 'function' ? ds.value : realState;",
                "      Object.defineProperty(window, 'updateState', {",
                "        configurable: true, enumerable: true, get: stateGetter, set: function (fn) { realState = fn; }",
                "      });",
                "    }",
                "    var de = Object.getOwnPropertyDescriptor(window, 'handleNativeEvent');",
                "    if (!de || de.get !== eventGetter) {",
                "      realEvent = de && typeof de.value === 'function' ? de.value : realEvent;",
                "      Object.defineProperty(window, 'handleNativeEvent', {",
                "        configurable: true, enumerable: true, get: eventGetter, set: function (fn) { realEvent = fn; }",
                "      });",
                "    }",
                "    if (!pollStarted && hasAuHost()) {",
                "      pollStarted = true;",
                "      poll();",
                "    }",
                "  }",
                "  install();",
                "  setInterval(install, 150);",
                "  function post(msg) {",
                "    var h = window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.auHost;",
                "    if (h) h.postMessage(msg);",
                "  }",
                "  function poll() {",
                "    if (!hasAuHost()) { pollStarted = false; return; }",
                "    if (needResendOnReconnect) {",
                "      needResendOnReconnect = false;",
                "      reportState(true);",
                "    }",
                "    fetch('/__bridge/next' + sidParam, {cache: 'no-store'})",
                "      .then(function (r) {",
                "        if (r.headers.get('X-Bridge-Superseded') === '1') { return []; }",
                "        return r.json();",
                "      })",
                "      .then(function (cmds) { cmds.forEach(post); poll(); })",
                "      .catch(function () {",
                "        needResendOnReconnect = true;",
                "        sent = '';",
                "        setTimeout(poll, 1000);",
                "      });",
                "  }",
                "  setInterval(function () { reportState(true); }, 10000);",
                "})();",
                "");
    }
}
