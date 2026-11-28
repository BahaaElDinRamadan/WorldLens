package edu.mdip.worldlens;
import java.nio.charset.StandardCharsets;
import java.util.Base64;
public final class TransportHarness {
    private static void check(boolean value) { if (!value) throw new AssertionError(); }
    public static void main(String[] args) {
        if (args.length > 0) {
            byte[] payload=Base64.getDecoder().decode(args[0]);
            System.out.println(Base64.getEncoder().encodeToString(FrameMetadataEncoder.sei(payload)));
            return;
        }
        TransportPolicy p=new TransportPolicy();
        check(p.source()==TransportPolicy.Source.NONE);
        check(p.retryDue(0));
        p.negotiating();check(p.source()==TransportPolicy.Source.NONE);
        p.rtcConnected();check(p.source()==TransportPolicy.Source.WEBRTC);check(p.label().equals("reconnecting"));
        p.rtcReceived();check(p.label().equals("WebRTC"));
        long now=10_000;
        for(int i=0;i<80;i++){
            p.failedRtc(now);check(p.source()==TransportPolicy.Source.NONE);
            check(!p.retryDue(now+1999));
            p.fallbackReady();check(p.source()==TransportPolicy.Source.HTTP);
            p.fallbackReceived();check(p.label().equals("HTTP fallback"));
            check(p.retryDue(now+60_000));
            p.negotiating();check(p.source()==TransportPolicy.Source.NONE);
            p.rtcConnected();check(p.source()==TransportPolicy.Source.WEBRTC);
            now+=60_000;
        }
        p.stableRtc();p.failedRtc(now);check(p.retryDue(now+2000));
        p.disconnected();check(p.source()==TransportPolicy.Source.NONE);check(p.label().equals("disconnected"));
        System.out.println("Transport gate, capped retry backoff, recovery and stop passed");
    }
}
