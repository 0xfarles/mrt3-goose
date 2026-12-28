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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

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
 * <p>Key upgrades over single-file bridges:
 * <ul>
 *   <li>Instance-based &amp; {@link AutoCloseable} (bind port {@code 0} in tests).</li>
 *   <li>Single source of truth for knobs via {@link MrtKnob}.</li>
 *   <li>Atomic {@code /api/preset?id=...&amp;roles=...} dispatching {@code selectPreset}
 *       + optional {@code setRoles} in one JS turn (zero role flicker).</li>
 *   <li>{@code /api/model?name=...} and {@code /api/reset} support.</li>
 *   <li>Separate {@code /__bridge/telemetry} channel (~10 Hz peaks + GPU frame ms).</li>
 *   <li>Auto-discovers Hello A2A in {@code /Applications}, {@code ~/Applications},
 *       and {@code ~/Downloads}.</li>
 * </ul>
 */
public final class MrtBridgeServer implements AutoCloseable {

    private static final Logger LOG = LoggerFactory.getLogger(MrtBridgeServer.class);

    public static final int DEFAULT_PORT = 62422;

    private final Path uiDir;
    private final int requestedPort;
    private final boolean bindIpv6;
    private final boolean daemonThreads;
    private final String bridgeJs;

    private final Object lock = new Object();
    private final List<String> queue = new ArrayList<>();
    private long queuedSeq;
    private long deliveredSeq;
    private String stateJson = "{}";
    private long stateSeq;
    private String telemetryJson = "{}";
    private long lastPollMs;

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
                LOG.debug("IPv6 loopback ::1:{} unavailable ({}); IPv4 active.", boundPort, e.getMessage());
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

            if (path.startsWith("/api/")) {
                if (origin != null) {
                    send(ex, 403, "application/json",
                            "{\"ok\":false,\"error\":\"browser requests are not allowed\"}\n");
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
                String body = new String(readAll(ex.getRequestBody(), 262144), StandardCharsets.UTF_8).trim();
                synchronized (lock) {
                    if (body.startsWith("{") && body.endsWith("}")) {
                        stateJson = body;
                        stateSeq++;
                    }
                    lastPollMs = System.currentTimeMillis();
                    lock.notifyAll();
                }
                send(ex, 200, "text/plain", "ok");
            } else if (path.equals("/__bridge/telemetry")) {
                if (!ownOrigin) {
                    send(ex, 403, "text/plain", "forbidden");
                    return;
                }
                String body = new String(readAll(ex.getRequestBody(), 16384), StandardCharsets.UTF_8).trim();
                synchronized (lock) {
                    if (body.startsWith("{") && body.endsWith("}")) {
                        telemetryJson = body;
                    }
                    lastPollMs = System.currentTimeMillis();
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
        String out;
        long upTo;
        synchronized (lock) {
            lastPollMs = System.currentTimeMillis();
            lock.notifyAll();
            long deadline = System.currentTimeMillis() + 20000;
            while (queue.isEmpty() && !servers.isEmpty()) {
                long left = deadline - System.currentTimeMillis();
                if (left <= 0) {
                    break;
                }
                lock.wait(left);
            }
            out = "[" + String.join(",", queue) + "]";
            queue.clear();
            upTo = queuedSeq;
            lastPollMs = System.currentTimeMillis();
        }
        send(ex, 200, "application/json", out);
        synchronized (lock) {
            if (upTo > deliveredSeq) {
                deliveredSeq = upTo;
            }
            lock.notifyAll();
        }
    }

    // ------------------------------------------------------------------ api

    private void handleApi(HttpExchange ex, String what) throws IOException, InterruptedException {
        Map<String, String> q = parseQuery(ex.getRequestURI().getRawQuery());
        String body = new String(readAll(ex.getRequestBody(), 65536), StandardCharsets.UTF_8).trim();
        List<String> cmds = new ArrayList<>();
        String wantPrompt = null;

        switch (what) {
            case "status":
                break;

            case "prompt": {
                String text = q.containsKey("text") ? q.get("text") : body;
                text = text.replaceAll("[\\r\\n\\t]+", " ").trim();
                if (text.length() > 300) {
                    fail(ex, 400, "prompt is limited to 300 characters");
                    return;
                }
                cmds.add(text.isEmpty()
                        ? "{\"type\":\"clearPrompt\"}"
                        : "{\"type\":\"textPrompt\",\"value\":" + quote(text) + "}");
                wantPrompt = text;
                if (q.containsKey("roles")) {
                    String r = rolesCommand(q.get("roles"));
                    if (r == null) {
                        fail(ex, 400, "roles must be bass, drums, other, or auto");
                        return;
                    }
                    cmds.add(r);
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
                cmds.add("{\"type\":\"selectPreset\",\"id\":" + quote(id) + "}");
                if (q.containsKey("roles") && !q.get("roles").isBlank()) {
                    String r = rolesCommand(q.get("roles"));
                    if (r == null) {
                        fail(ex, 400, "roles must be bass, drums, other, or auto");
                        return;
                    }
                    cmds.add(r);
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
                cmds.add("{\"type\":\"selectModel\",\"name\":" + quote(name) + "}");
                break;
            }

            case "roles": {
                String r = rolesCommand(q.containsKey("set") ? q.get("set") : body);
                if (r == null) {
                    fail(ex, 400, "give ?set= with bass, drums, other (comma separated), or auto");
                    return;
                }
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

            case "message":
                if (body.startsWith("{") && body.endsWith("}") && body.contains("\"type\"")) {
                    cmds.add(body);
                } else {
                    fail(ex, 400, "POST a JSON object with a \"type\"");
                    return;
                }
                break;

            default:
                fail(ex, 404, "unknown endpoint: " + what);
                return;
        }

        boolean delivered = true;
        boolean applied = false;
        String snapState;
        String snapTelemetry;
        boolean isConn;

        synchronized (lock) {
            if (!cmds.isEmpty()) {
                if (!connectedLocked()) {
                    fail(ex, 409, "Hello A2A is not connected. Start bridge first, then open Hello A2A.");
                    return;
                }
                queue.addAll(cmds);
                long mySeq = (queuedSeq += cmds.size());
                lock.notifyAll();

                long deadline = System.currentTimeMillis() + 3000;
                while (deliveredSeq < mySeq && System.currentTimeMillis() < deadline) {
                    lock.wait(50);
                }
                delivered = deliveredSeq >= mySeq;

                if (delivered && wantPrompt != null) {
                    deadline = System.currentTimeMillis() + 2500;
                    while (!(applied = wantPrompt.equals(extractStatePrompt(stateJson)))
                            && System.currentTimeMillis() < deadline) {
                        lock.wait(50);
                    }
                } else if (delivered) {
                    long seen = stateSeq;
                    deadline = System.currentTimeMillis() + 350;
                    while (stateSeq == seen && System.currentTimeMillis() < deadline) {
                        lock.wait(25);
                    }
                }
            }
            snapState = stateJson;
            snapTelemetry = telemetryJson;
            isConn = connectedLocked();
        }

        StringBuilder out = new StringBuilder("{\"ok\":").append(delivered);
        if (!cmds.isEmpty()) {
            out.append(",\"delivered\":").append(delivered);
        }
        if (wantPrompt != null) {
            out.append(",\"applied\":").append(applied);
        }
        out.append(",\"connected\":").append(isConn)
                .append(",\"state\":").append(snapState)
                .append(",\"telemetry\":").append(snapTelemetry)
                .append("}\n");
        send(ex, delivered ? 200 : 504, "application/json", out.toString());
    }

    private boolean connectedLocked() {
        return lastPollMs > 0 && (System.currentTimeMillis() - lastPollMs) < 30000;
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

    private static String extractStatePrompt(String json) {
        Matcher m = Pattern.compile("\"prompt\":\"((?:[^\"\\\\]|\\\\.)*)\"").matcher(json);
        return m.find() ? unquote(m.group(1)) : "";
    }

    // --------------------------------------------------------------- helpers

    private void fail(HttpExchange ex, int code, String msg) throws IOException {
        send(ex, code, "application/json",
                "{\"ok\":false,\"error\":" + quote(msg) + ",\"connected\":" + isConnected() + "}\n");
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

    private static String unquote(String s) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c != '\\' || i + 1 >= s.length()) {
                sb.append(c);
                continue;
            }
            char e = s.charAt(++i);
            switch (e) {
                case 'n' -> sb.append('\n');
                case 't' -> sb.append('\t');
                case 'r' -> sb.append('\r');
                case 'u' -> {
                    if (i + 4 < s.length()) {
                        sb.append((char) Integer.parseInt(s.substring(i + 1, i + 5), 16));
                        i += 4;
                    }
                }
                default -> sb.append(e);
            }
        }
        return sb.toString();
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
                "  var realState = null, realEvent = null, last = {}, sent = '', stateTimer = null;",
                "  var latestFrame = null, lastTelMs = 0;",
                "  var KNOBS = " + knobIndexJson() + ";",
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
                "  function reportState() {",
                "    stateTimer = null;",
                "    var body = summary();",
                "    if (body === sent) return;",
                "    sent = body;",
                "    fetch('/__bridge/state', {method: 'POST', body: body}).catch(function () { sent = ''; });",
                "  }",
                "  function reportTelemetry() {",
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
                "    fetch('/__bridge/telemetry', {method: 'POST', body: payload}).catch(function () { });",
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
                "      if (!stateTimer) stateTimer = setTimeout(reportState, 120);",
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
                "  }",
                "  install();",
                "  setInterval(install, 150);",
                "  function post(msg) {",
                "    var h = window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.auHost;",
                "    if (h) h.postMessage(msg);",
                "  }",
                "  function poll() {",
                "    fetch('/__bridge/next', {cache: 'no-store'})",
                "      .then(function (r) { return r.json(); })",
                "      .then(function (cmds) { cmds.forEach(post); poll(); })",
                "      .catch(function () { setTimeout(poll, 1000); });",
                "  }",
                "  poll();",
                "  setInterval(function () { sent = ''; reportState(); }, 10000);",
                "})();",
                "");
    }
}
