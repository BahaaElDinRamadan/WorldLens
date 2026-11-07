package edu.mdip.worldlens;

import org.json.JSONObject;
import java.net.*;
import java.io.*;
import java.nio.charset.StandardCharsets;

final class Api {
    private final URI base;
    private final CookieManager cookies = new CookieManager(null, CookiePolicy.ACCEPT_ORIGINAL_SERVER);

    Api(String address) throws Exception {
        base = new URI(address.trim());
        boolean usb = BuildConfig.DEBUG && "http".equals(base.getScheme()) && "127.0.0.1".equals(base.getHost());
        if ((!usb && !"https".equalsIgnoreCase(base.getScheme())) || base.getHost() == null || base.getUserInfo() != null)
            throw new IOException("Enter the HTTPS address of your laptop.");
    }

    JSONObject request(String path, JSONObject body) throws Exception {
        return send(path, body == null ? null : body.toString().getBytes(StandardCharsets.UTF_8), "application/json");
    }

    JSONObject send(String path, byte[] body, String contentType) throws Exception {
        URI uri = base.resolve("/api/" + path);
        HttpURLConnection c = (HttpURLConnection) uri.toURL().openConnection();
        try {
            c.setInstanceFollowRedirects(false);
            c.setConnectTimeout(8000);
            c.setReadTimeout("image/jpeg".equals(contentType) ? 4000 : 60000);
            cookies.get(uri, java.util.Collections.emptyMap()).forEach((key, values) -> {
                for (String value : values) c.addRequestProperty(key, value);
            });
            if (body != null) {
                c.setRequestMethod("POST");
                c.setDoOutput(true);
                c.setRequestProperty("Content-Type", contentType);
                c.setFixedLengthStreamingMode(body.length);
                try (OutputStream out = c.getOutputStream()) {
                    out.write(body);
                }
            }
            int code = c.getResponseCode();
            cookies.put(uri, c.getHeaderFields());
            if (code != 200) throw new IOException("Server returned HTTP " + code + " for " + path);
            try (BufferedReader in = new BufferedReader(new InputStreamReader(c.getInputStream(), StandardCharsets.UTF_8))) {
                StringBuilder result = new StringBuilder();
                String line;
                while ((line = in.readLine()) != null) result.append(line);
                return new JSONObject(result.toString());
            }
        } finally { c.disconnect(); }
    }
}
