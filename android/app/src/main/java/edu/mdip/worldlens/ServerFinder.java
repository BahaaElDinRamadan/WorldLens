package edu.mdip.worldlens;

import android.content.Context;
import android.net.nsd.NsdManager;
import android.net.nsd.NsdServiceInfo;
import java.net.InetAddress;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;

/**
 * Finds the paired laptop on the local network (mDNS / DNS-SD "_worldlens._tcp"), so the phone keeps
 * working after the laptop gets a new IP address. Only announcements carrying the pinned certificate
 * fingerprint are used, and {@link Api} still verifies that certificate on every connection.
 */
final class ServerFinder {
    private static final String TYPE = "_worldlens._tcp.";
    private final NsdManager nsd;

    ServerFinder(Context context) { nsd = (NsdManager) context.getApplicationContext().getSystemService(Context.NSD_SERVICE); }

    /** Any World Lens server announced on this network, as {url, certificate fingerprint}. For pairing by code. */
    List<String[]> findAny(long timeoutMs) {
        List<String[]> servers = new ArrayList<>();
        for (String entry : find(null, timeoutMs)) servers.add(entry.split("\\|", 2));
        return servers;
    }

    /** Blocking; call from a background thread. Returns https URLs, best first (pin == null: "url|fp" of any server). */
    List<String> find(String pin, long timeoutMs) {
        List<String> found = Collections.synchronizedList(new ArrayList<>());
        if (nsd == null) return found;
        BlockingQueue<NsdServiceInfo> discovered = new LinkedBlockingQueue<>();
        NsdManager.DiscoveryListener listener = new NsdManager.DiscoveryListener() {
            public void onDiscoveryStarted(String type) {}
            public void onDiscoveryStopped(String type) {}
            public void onStartDiscoveryFailed(String type, int error) {}
            public void onStopDiscoveryFailed(String type, int error) {}
            public void onServiceFound(NsdServiceInfo info) { discovered.offer(info); }
            public void onServiceLost(NsdServiceInfo info) {}
        };
        try {
            nsd.discoverServices(TYPE, NsdManager.PROTOCOL_DNS_SD, listener);
        } catch (RuntimeException e) { return found; }
        long deadline = System.currentTimeMillis() + timeoutMs;
        try {
            NsdServiceInfo info;
            while ((info = discovered.poll(Math.max(1, deadline - System.currentTimeMillis()), TimeUnit.MILLISECONDS)) != null) {
                String url = resolve(info, pin, Math.max(500, deadline - System.currentTimeMillis()));
                if (url != null && !found.contains(url)) found.add(url);
                if (System.currentTimeMillis() >= deadline) break;
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        } finally {
            try { nsd.stopServiceDiscovery(listener); } catch (RuntimeException ignored) {}
        }
        return found;
    }

    @SuppressWarnings("deprecation") // resolveService is the API available on every supported Android version
    private String resolve(NsdServiceInfo service, String pin, long timeoutMs) throws InterruptedException {
        CountDownLatch done = new CountDownLatch(1);
        String[] result = new String[1];
        try {
            nsd.resolveService(service, new NsdManager.ResolveListener() {
                public void onResolveFailed(NsdServiceInfo info, int error) { done.countDown(); }
                public void onServiceResolved(NsdServiceInfo info) {
                    byte[] fp = info.getAttributes().get("fp");
                    InetAddress host = info.getHost();
                    String announced = fp == null ? "" : new String(fp, StandardCharsets.UTF_8);
                    if (host != null && !announced.isEmpty()) {
                        String url = "https://" + host.getHostAddress() + ":" + info.getPort();
                        if (pin == null) result[0] = url + "|" + announced;
                        else if (announced.equalsIgnoreCase(pin)) result[0] = url;
                    }
                    done.countDown();
                }
            });
        } catch (RuntimeException e) { return null; }
        done.await(timeoutMs, TimeUnit.MILLISECONDS);
        return result[0];
    }
}
