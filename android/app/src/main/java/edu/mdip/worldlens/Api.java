package edu.mdip.worldlens;

import org.json.JSONObject;
import java.io.*;
import java.net.*;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.cert.CertificateException;
import java.security.cert.X509Certificate;
import java.util.*;
import javax.net.ssl.*;

/**
 * One paired World Lens server.
 *
 * Authentication: a per-phone bearer token received once at pairing (never the admin access code).
 * Transport: HTTPS with the server certificate pinned by SHA-256, so it works on any laptop address
 * (USB 127.0.0.1, Wi-Fi, tethering) without installing a CA. Plain HTTP is only allowed to 127.0.0.1
 * in debug builds (USB with adb reverse and a server started with --local).
 * Failover: if the current address stops answering, {@link #locate} tries the other known addresses
 * and the laptop's local-network announcement, and switches to whichever is reachable.
 */
final class Api {
    private final List<URI> addresses = new ArrayList<>();
    private volatile URI base;
    private final String token;
    private final String pin; // lowercase hex SHA-256 of the server certificate, or "" when not pinned
    private SSLSocketFactory pinnedSockets;
    private final ServerFinder finder;

    /** HTTP failure with its status code, so callers can tell "unavailable" from "bad request". */
    static final class HttpException extends IOException {
        final int code;
        final String detail;
        HttpException(int code, String path, String detail) {
            super(detail.isEmpty() ? "Server returned HTTP " + code + " for " + path : detail);
            this.code = code; this.detail = detail;
        }
    }

    Api(Collection<String> urls, String preferred, String token, String pin, ServerFinder finder) throws IOException {
        this.token = token == null ? "" : token;
        this.pin = pin == null ? "" : pin.toLowerCase(Locale.ROOT);
        this.finder = finder;
        if (preferred != null && !preferred.isEmpty()) add(preferred);
        for (String url : urls) add(url);
        if (addresses.isEmpty()) throw new IOException("No server address. Pair this phone again.");
        base = addresses.get(0);
    }

    private void add(String url) throws IOException {
        URI uri;
        try { uri = new URI(url.trim()); } catch (URISyntaxException e) { throw new IOException("Invalid server address: " + url); }
        if (!allowed(uri)) throw new IOException("Use the HTTPS address shown on the dashboard.");
        String clean = uri.getScheme() + "://" + uri.getHost() + (uri.getPort() > 0 ? ":" + uri.getPort() : "");
        URI normal = URI.create(clean);
        if (!addresses.contains(normal)) addresses.add(normal);
    }

    static boolean allowed(URI uri) {
        if (uri.getHost() == null || uri.getUserInfo() != null) return false;
        if ("https".equalsIgnoreCase(uri.getScheme())) return true;
        return BuildConfig.DEBUG && "http".equals(uri.getScheme()) && "127.0.0.1".equals(uri.getHost());
    }

    String current() { return base.toString(); }
    List<String> known() { List<String> out = new ArrayList<>(); for (URI u : addresses) out.add(u.toString()); return out; }

    JSONObject request(String path, JSONObject body) throws Exception {
        return send(path, body == null ? null : body.toString().getBytes(StandardCharsets.UTF_8), "application/json");
    }

    /** Uploads one in-memory file as multipart/form-data field "file". */
    JSONObject upload(String path, String filename, String type, byte[] data) throws Exception {
        String boundary = "worldlens" + Long.toHexString(System.nanoTime());
        ByteArrayOutputStream body = new ByteArrayOutputStream(data.length + 256);
        body.write(("--" + boundary + "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"" + filename
                + "\"\r\nContent-Type: " + type + "\r\n\r\n").getBytes(StandardCharsets.UTF_8));
        body.write(data);
        body.write(("\r\n--" + boundary + "--\r\n").getBytes(StandardCharsets.UTF_8));
        return send(path, body.toByteArray(), "multipart/form-data; boundary=" + boundary);
    }

    JSONObject send(String path, byte[] body, String contentType) throws Exception {
        return send(base, path, body, contentType, null);
    }

    JSONObject delete(String path) throws Exception { return send(base, path, null, null, "DELETE"); }

    private JSONObject send(URI target, String path, byte[] body, String contentType, String method) throws Exception {
        URI uri = target.resolve("/api/" + path);
        HttpURLConnection c = open(uri);
        try {
            c.setInstanceFollowRedirects(false);
            c.setConnectTimeout(6000);
            c.setReadTimeout("image/jpeg".equals(contentType) ? 4000 : (path.startsWith("rtc/offer") ? 30000 : path.equals("ask") ? 70000 : path.startsWith("transcribe") ? 60000 : 10000));
            if (!token.isEmpty()) c.setRequestProperty("Authorization", "Bearer " + token);
            if (method != null) c.setRequestMethod(method);
            if (body != null) {
                c.setRequestMethod("POST");
                c.setDoOutput(true);
                c.setRequestProperty("Content-Type", contentType);
                c.setFixedLengthStreamingMode(body.length);
                try (OutputStream out = c.getOutputStream()) { out.write(body); }
            }
            int code = c.getResponseCode();
            if (code != 200) throw new HttpException(code, path, detail(c));
            return new JSONObject(read(c.getInputStream()));
        } finally { c.disconnect(); }
    }

    private HttpURLConnection open(URI uri) throws IOException {
        HttpURLConnection c = (HttpURLConnection) uri.toURL().openConnection();
        if (c instanceof HttpsURLConnection && !pin.isEmpty()) {
            HttpsURLConnection https = (HttpsURLConnection) c;
            https.setSSLSocketFactory(pinned());
            // Safe: the exact certificate was already verified by fingerprint; the laptop's IP changes.
            https.setHostnameVerifier((host, session) -> true);
        }
        return c;
    }

    private synchronized SSLSocketFactory pinned() throws IOException {
        if (pinnedSockets == null) pinnedSockets = pinnedFactory(pin, null);
        return pinnedSockets;
    }

    /** Trusts exactly one certificate (by SHA-256). With pin == "" it records the presented one (pairing by hand). */
    private static SSLSocketFactory pinnedFactory(String expected, String[] seen) throws IOException {
        X509TrustManager trust = new X509TrustManager() {
            public void checkClientTrusted(X509Certificate[] chain, String type) throws CertificateException { throw new CertificateException("Not a client"); }
            public void checkServerTrusted(X509Certificate[] chain, String type) throws CertificateException {
                if (chain == null || chain.length == 0) throw new CertificateException("No server certificate");
                String actual = sha256(chain[0].getEncoded());
                if (seen != null) { seen[0] = actual; if (expected.isEmpty()) return; }
                if (!actual.equals(expected)) throw new CertificateException("The server certificate changed. Pair this phone again.");
            }
            public X509Certificate[] getAcceptedIssuers() { return new X509Certificate[0]; }
        };
        try {
            SSLContext context = SSLContext.getInstance("TLS");
            context.init(null, new TrustManager[]{trust}, null);
            return context.getSocketFactory();
        } catch (Exception e) { throw new IOException("TLS unavailable", e); }
    }

    static String sha256(byte[] data) {
        try {
            StringBuilder hex = new StringBuilder();
            for (byte b : MessageDigest.getInstance("SHA-256").digest(data)) hex.append(String.format(Locale.ROOT, "%02x", b));
            return hex.toString();
        } catch (Exception e) { throw new IllegalStateException(e); }
    }

    private static String read(InputStream stream) throws IOException {
        if (stream == null) return "";
        try (BufferedReader in = new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
            StringBuilder result = new StringBuilder();
            String line;
            while ((line = in.readLine()) != null) result.append(line);
            return result.toString();
        }
    }

    private static String detail(HttpURLConnection c) {
        try { return new JSONObject(read(c.getErrorStream())).optString("detail", ""); }
        catch (Exception e) { return ""; }
    }

    /** Quick reachability check of one address: GET /api/ping (no login needed). */
    private boolean reachable(URI target) {
        try {
            HttpURLConnection c = open(target.resolve("/api/ping"));
            try {
                c.setConnectTimeout(2500);
                c.setReadTimeout(2500);
                return c.getResponseCode() == 200 && "worldlens".equals(new JSONObject(read(c.getInputStream())).optString("app"));
            } finally { c.disconnect(); }
        } catch (Exception e) { return false; }
    }

    /** Find a reachable address (current first, then the others, then the local-network announcement). */
    synchronized boolean locate() {
        if (reachable(base)) return true;
        for (URI candidate : new ArrayList<>(addresses)) {
            if (!candidate.equals(base) && reachable(candidate)) { base = candidate; return true; }
        }
        if (finder != null && !pin.isEmpty()) {
            for (String found : finder.find(pin, 3000)) {
                try {
                    URI candidate = URI.create(found);
                    if (reachable(candidate)) {
                        if (!addresses.contains(candidate)) addresses.add(0, candidate);
                        base = candidate;
                        return true;
                    }
                } catch (IllegalArgumentException ignored) {}
            }
        }
        return false;
    }

    /** Result of pairing: everything the phone must remember. */
    static final class Paired {
        String token, device, name, url, pin;
        List<String> urls = new ArrayList<>();
    }

    /**
     * Redeem a one-time pairing code. With a QR code the certificate pin is known in advance; when typed by
     * hand the certificate presented now is remembered and required from then on (trust on first use).
     */
    static Paired pair(List<String> urls, String pin, String code, String device, String name) throws Exception {
        Exception last = null;
        for (String url : urls) {
            try {
                URI target = new URI(url.trim());
                if (!allowed(target)) throw new IOException("Use the HTTPS address shown on the dashboard.");
                HttpURLConnection c = (HttpURLConnection) target.resolve("/api/pair").toURL().openConnection();
                String[] seen = new String[1];
                if (c instanceof HttpsURLConnection) {
                    ((HttpsURLConnection) c).setSSLSocketFactory(pinnedFactory(pin == null ? "" : pin.toLowerCase(Locale.ROOT), seen));
                    ((HttpsURLConnection) c).setHostnameVerifier((h, s) -> true);
                }
                try {
                    c.setConnectTimeout(4000);
                    c.setReadTimeout(10000);
                    c.setRequestMethod("POST");
                    c.setDoOutput(true);
                    c.setRequestProperty("Content-Type", "application/json");
                    byte[] body = new JSONObject().put("code", code).put("device", device).put("name", name)
                            .put("platform", "android " + android.os.Build.VERSION.RELEASE).toString().getBytes(StandardCharsets.UTF_8);
                    c.setFixedLengthStreamingMode(body.length);
                    try (OutputStream out = c.getOutputStream()) { out.write(body); }
                    int status = c.getResponseCode();
                    if (status != 200) throw new HttpException(status, "pair", detail(c));
                    JSONObject result = new JSONObject(read(c.getInputStream()));
                    Paired paired = new Paired();
                    paired.token = result.getString("token");
                    paired.device = result.getString("device");
                    paired.name = result.optString("name", device);
                    paired.url = target.getScheme() + "://" + target.getHost() + (target.getPort() > 0 ? ":" + target.getPort() : "");
                    paired.pin = seen[0] == null ? "" : seen[0];
                    paired.urls.addAll(urls);
                    return paired;
                } finally { c.disconnect(); }
            } catch (HttpException e) {
                throw e; // reached the server: a wrong/expired code will not work on another address either
            } catch (Exception e) {
                last = e;
            }
        }
        throw last == null ? new IOException("No server address") : last;
    }
}
