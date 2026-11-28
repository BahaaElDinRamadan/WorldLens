package edu.mdip.worldlens;

/** One transmission gate shared by capture and the serial connection controller. */
final class TransportPolicy {
    enum Source { NONE, WEBRTC, HTTP }
    private volatile Source source = Source.NONE;
    private volatile String label = "reconnecting";
    private int attempts;
    private long nextAttempt;
    Source source() { return source; }
    String label() { return label; }
    void negotiating() { source = Source.NONE; label = "reconnecting"; }
    void rtcConnected() { source = Source.WEBRTC; label = "reconnecting"; }
    void rtcReceived() { source = Source.WEBRTC; label = "WebRTC"; }
    void stableRtc() { attempts = 0; }
    void fallbackReady() { source = Source.HTTP; label = "reconnecting"; }
    void fallbackReceived() { source = Source.HTTP; label = "HTTP fallback"; }
    void failedRtc(long now) {
        source = Source.NONE; label = "reconnecting";
        nextAttempt = now + Math.min(60_000L, 2_000L << Math.min(5, attempts++));
    }
    boolean retryDue(long now) { return source != Source.WEBRTC && now >= nextAttempt; }
    void disconnected() { source = Source.NONE; label = "disconnected"; }
}
