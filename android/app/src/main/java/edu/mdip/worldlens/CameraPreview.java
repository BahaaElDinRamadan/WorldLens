package edu.mdip.worldlens;

import android.graphics.ImageFormat;
import android.graphics.Rect;
import android.content.Context;
import android.hardware.Sensor;
import android.hardware.SensorEvent;
import android.hardware.SensorEventListener;
import android.hardware.SensorManager;
import android.graphics.YuvImage;
import android.os.SystemClock;
import org.json.*;
import org.webrtc.*;
import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.concurrent.*;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Consumer;

/** Serial session controller. Camera capture never waits for signaling or HTTP.
 * The same camera feeds either an H.264 WebRTC sender or one in-flight JPEG.
 * ICE candidates are gathered into SDP (non-trickle), in both offer and answer.
 */
final class CameraPreview implements VideoSink, SensorEventListener, AutoCloseable {
    interface Link {
        void connected(int received, int saved);
        void reconnecting(String reason);
        void revoked(String reason);
    }
    private final Api api;
    private final String device;
    private final Link link;
    private final LocationTracker location;
    private final PeerConnectionFactory factory;
    private final FrameMetadataEncoder metadataEncoder;
    private final Consumer<String> status;
    private final ScheduledExecutorService sender = Executors.newSingleThreadScheduledExecutor();
    private final AtomicBoolean busy = new AtomicBoolean();
    private final TransportPolicy policy = new TransportPolicy();
    private final VideoSource rtcSource;
    private final VideoTrack rtcTrack;
    // Camera timestamps can use a different clock (e.g. boot time on Samsung) than WebRTC's.
    // WebRTC then rewrites "future" timestamps, so the encoder never finds the frame's metadata by
    // timestamp. Translating to WebRTC's own clock first keeps the two in step.
    private final TimestampAligner aligner = new TimestampAligner();
    private volatile PeerConnection peer;
    private volatile String session;
    private volatile boolean closed;
    private boolean suspended;
    private String sessionKind = "usb";
    private final String cameraOwner = newSession();
    private long leaseSequence;
    private long lastStatus;
    private String publishedLabel = "";
    private long lastFrame, retryHttpAt, rtcStarted, rtcConnectedAt, lastReceiptAt, frameId;
    private long previousReceived = -1;
    private int httpFailures;
    private final SensorManager sensors;
    private double heading;
    private long headingTime;

    @Override public synchronized void onSensorChanged(SensorEvent e) {
        float[] matrix = new float[9];
        SensorManager.getRotationMatrixFromVector(matrix, e.values);
        double east = -matrix[2], north = -matrix[5];
        headingTime = 0;
        if (Math.hypot(east, north) > 0.5) {
            heading = Math.toDegrees(Math.atan2(east, north));
            headingTime = e.timestamp;
        }
    }
    @Override public void onAccuracyChanged(Sensor sensor, int accuracy) {}

    CameraPreview(Context context, Api api, String device, Link link, LocationTracker location,
                  boolean rearCamera, PeerConnectionFactory factory, FrameMetadataEncoder metadataEncoder,
                  Consumer<String> status) {
        this.api = api; this.device = device; this.link = link; this.location = location;
        this.factory = factory; this.metadataEncoder = metadataEncoder; this.status = status;
        rtcSource = factory.createVideoSource(false, false);
        rtcSource.getCapturerObserver().onCapturerStarted(true);
        rtcTrack = factory.createVideoTrack("android-camera", rtcSource);
        sensors = (SensorManager) context.getSystemService(Context.SENSOR_SERVICE);
        Sensor rotation = sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR);
        if (rotation == null) rotation = sensors.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR);
        if (rearCamera && rotation != null) sensors.registerListener(this, rotation, SensorManager.SENSOR_DELAY_GAME);
        sender.scheduleWithFixedDelay(this::tick, 0, 2, TimeUnit.SECONDS);
    }
    private void publish() {
        String current = policy.label();
        if (!current.equals(publishedLabel)) { publishedLabel = current; status.accept(current); }
    }
    private void post(Runnable action) {
        if (closed) return;
        try { sender.execute(() -> { if (!closed) action.run(); }); }
        catch (RejectedExecutionException ignored) {}
    }
    private String query(String token) { return "?device=" + device + "&session=" + token; }
    private static String newSession() { return UUID.randomUUID().toString().replace("-", ""); }

    private void tick() {
        if (closed || suspended) return;
        try {
            long now = SystemClock.elapsedRealtime();
            if (peer != null) {
                if (rtcConnectedAt == 0) {
                    if (now-rtcStarted > 20_000) throw new IllegalStateException("WebRTC connection timed out");
                    return;
                }
                JSONObject ack = api.request("rtc/session" + query(session), null);
                JSONObject stream = ack.getJSONObject("stream");
                long received = ack.getLong("received");
                if (ack.optInt("metadata_received", 0) == 0 && now-rtcConnectedAt > 8000)
                    throw new IllegalStateException("WebRTC frame metadata unavailable");
                if (received != previousReceived && stream.optDouble("incoming_frame_age_ms", 1e9) < 5000) {
                    previousReceived = received; lastReceiptAt = now;
                    policy.rtcReceived(); publish();
                    link.connected(ack.getInt("received"), ack.getInt("saved"));
                    if (now-rtcConnectedAt > 30_000) policy.stableRtc();
                } else if (now-lastReceiptAt > 8000) {
                    throw new IllegalStateException("No new WebRTC video received");
                }
                return;
            }
            if (policy.retryDue(now)) { connectRtc(); return; }
            if (policy.source() == TransportPolicy.Source.NONE && now >= retryHttpAt) openHttp();
        } catch (Exception error) { failedRtc(error); }
    }
    private static final class Sdp extends CompletableFuture<SessionDescription> implements SdpObserver {
        public void onCreateSuccess(SessionDescription sdp) { complete(sdp); }
        public void onSetSuccess() { complete(null); }
        public void onCreateFailure(String reason) { completeExceptionally(new IllegalStateException(reason)); }
        public void onSetFailure(String reason) { onCreateFailure(reason); }
    }
    private void connectRtc() throws Exception {
        policy.negotiating(); publish();
        closeRtc(); // no video uploads may run while this serial transition negotiates
        JSONObject config = api.request("config", null);
        List<PeerConnection.IceServer> ice = new ArrayList<>();
        JSONArray servers = config.optJSONArray("iceServers");
        if (servers != null) for (int i=0; i<servers.length(); i++) {
            JSONObject item = servers.getJSONObject(i);
            Object urls = item.get("urls");
            List<String> list = new ArrayList<>();
            if (urls instanceof JSONArray) for (int j=0; j<((JSONArray)urls).length(); j++) list.add(((JSONArray)urls).getString(j));
            else list.add(urls.toString());
            ice.add(PeerConnection.IceServer.builder(list).setUsername(item.optString("username", ""))
                    .setPassword(item.optString("credential", "")).createIceServer());
        }
        if (closed) return;
        String previous = session;
        String proposed = newSession();
        CompletableFuture<Void> gathered = new CompletableFuture<>();
        PeerConnection.RTCConfiguration rtc = new PeerConnection.RTCConfiguration(ice);
        rtc.sdpSemantics = PeerConnection.SdpSemantics.UNIFIED_PLAN;
        PeerConnection pc = factory.createPeerConnection(rtc, new PeerConnection.Observer() {
            public void onSignalingChange(PeerConnection.SignalingState state) {}
            public void onIceConnectionChange(PeerConnection.IceConnectionState state) {
                if (state == PeerConnection.IceConnectionState.FAILED || state == PeerConnection.IceConnectionState.DISCONNECTED)
                    post(() -> { if (session != null && session.equals(proposed)) failedRtc(new IllegalStateException("ICE " + state)); });
            }
            public void onConnectionChange(PeerConnection.PeerConnectionState state) {
                post(() -> {
                    if (peer == null || !proposed.equals(session)) return;
                    if (state == PeerConnection.PeerConnectionState.CONNECTED) {
                        rtcConnectedAt = lastReceiptAt = SystemClock.elapsedRealtime();
                        policy.rtcConnected(); publish();
                    } else if (state == PeerConnection.PeerConnectionState.FAILED)
                        failedRtc(new IllegalStateException("WebRTC failed"));
                });
            }
            public void onIceConnectionReceivingChange(boolean receiving) {}
            public void onIceGatheringChange(PeerConnection.IceGatheringState state) {
                if (state == PeerConnection.IceGatheringState.COMPLETE) gathered.complete(null);
            }
            public void onIceCandidate(IceCandidate candidate) {} // included in localDescription after gathering
            public void onIceCandidatesRemoved(IceCandidate[] candidates) {}
            public void onAddStream(MediaStream stream) {}
            public void onRemoveStream(MediaStream stream) {}
            public void onDataChannel(DataChannel channel) { channel.close(); channel.dispose(); }
            public void onRenegotiationNeeded() {}
        });
        if (pc == null) throw new IllegalStateException("WebRTC unavailable");
        peer = pc; rtcStarted = SystemClock.elapsedRealtime(); rtcConnectedAt = 0; previousReceived = -1;
        RtpTransceiver transceiver = pc.addTransceiver(rtcTrack,
                new RtpTransceiver.RtpTransceiverInit(RtpTransceiver.RtpTransceiverDirection.SEND_ONLY));
        List<RtpCapabilities.CodecCapability> codecs = new ArrayList<>();
        for (RtpCapabilities.CodecCapability codec : factory.getRtpSenderCapabilities(MediaStreamTrack.MediaType.MEDIA_TYPE_VIDEO).codecs)
            if (codec.name.equalsIgnoreCase("H264")) codecs.add(codec);
        if (codecs.isEmpty()) throw new IllegalStateException("H.264 WebRTC encoder unavailable");
        transceiver.setCodecPreferences(codecs);
        RtpSender videoSender = transceiver.getSender();
        RtpParameters parameters = videoSender.getParameters();
        for (RtpParameters.Encoding encoding : parameters.encodings) encoding.maxFramerate = 15;
        videoSender.setParameters(parameters);
        Sdp created = new Sdp(); pc.createOffer(created, new MediaConstraints());
        SessionDescription offer = created.get(8, TimeUnit.SECONDS);
        Sdp local = new Sdp(); pc.setLocalDescription(local, offer); local.get(8, TimeUnit.SECONDS);
        gathered.get(12, TimeUnit.SECONDS);
        if (closed) return;
        // Claim the proposed token before signaling: even a lost HTTP answer can be cleaned up safely.
        session = proposed; sessionKind = "rtc";
        JSONObject body = new JSONObject().put("device", device).put("session", proposed)
                .put("owner", cameraOwner).put("sequence", ++leaseSequence)
                .put("sdp", pc.getLocalDescription().description).put("type", "offer");
        if (previous != null) body.put("previous", previous);
        JSONObject answer = api.request("rtc/offer", body);
        if (closed || peer != pc) return;
        Sdp remote = new Sdp();
        pc.setRemoteDescription(remote, new SessionDescription(SessionDescription.Type.ANSWER, answer.getString("sdp")));
        remote.get(8, TimeUnit.SECONDS);
    }
    private void closeRtc() {
        policy.negotiating();
        PeerConnection pc = peer; peer = null;
        rtcConnectedAt = 0;
        if (pc != null) { pc.close(); pc.dispose(); }
        metadataEncoder.clear();
    }
    private boolean terminal(Exception error) {
        int code = error instanceof Api.HttpException ? ((Api.HttpException)error).code : 0;
        if (code == 401 || code == 403) {
            closed = true; policy.disconnected(); publish();
            link.revoked(error.getMessage());
            return true;
        }
        if (code == 409 && error.getMessage().contains("ownership changed")) {
            suspended = true; policy.disconnected(); publish();
            link.reconnecting(error.getMessage());
            return true;
        }
        return false;
    }
    private void failedRtc(Exception error) {
        if (closed) return;
        closeRtc();
        policy.failedRtc(SystemClock.elapsedRealtime()); publish();
        if (terminal(error)) return;
        link.reconnecting(error.getMessage());
        try { openHttp(); }
        catch (Exception failure) { failedHttp(failure); }
    }
    private void openHttp() throws Exception {
        if (closed) return;
        String proposed = newSession();
        String suffix = query(proposed) + "&owner=" + cameraOwner + "&sequence=" + (++leaseSequence)
                + (session == null ? "" : "&previous=" + session);
        session = proposed; sessionKind = "usb";
        api.request("usb/start" + suffix, new JSONObject());
        if (closed) {
            try { api.request("usb/stop"+query(proposed), new JSONObject()); } catch (Exception ignored) {}
            return;
        }
        session = proposed; sessionKind = "usb";
        policy.fallbackReady(); publish();
    }
    private void failedHttp(Exception error) {
        if (terminal(error)) return;
        httpFailures++;
        retryHttpAt = SystemClock.elapsedRealtime() + Math.min(15_000L, 1000L << Math.min(4, httpFailures-1));
        policy.negotiating(); publish(); link.reconnecting(error.getMessage());
        int code = error instanceof Api.HttpException ? ((Api.HttpException)error).code : 0;
        if (httpFailures >= 2 && code == 0) api.locate();
    }
    private synchronized JSONObject metadata(VideoFrame frame, String current, boolean upright) throws JSONException {
        JSONObject value = new JSONObject().put("session", current).put("frame_id", ++frameId)
                .put("capture_ms", System.currentTimeMillis()).put("capture_mono_ns", frame.getTimestampNs())
                .put("rotation", frame.getRotation()).put("pixels_upright", upright);
        if (headingTime != 0 && SystemClock.elapsedRealtimeNanos()-headingTime < 250_000_000L) value.put("heading", heading);
        return location.into(value);
    }
    @Override public void onFrame(VideoFrame frame) {
        if (closed) return;
        TransportPolicy.Source transport = policy.source();
        String current = session;
        if (current == null) return;
        if (transport == TransportPolicy.Source.WEBRTC) {
            try {
                JSONObject data = metadata(frame, current, true);
                VideoFrame upright = upright(frame, aligner.translateTimestamp(frame.getTimestampNs()));
                try {
                    metadataEncoder.remember(upright.getTimestampNs(), data.toString().getBytes(StandardCharsets.UTF_8));
                    if (!closed && policy.source() == transport && current.equals(session))
                        rtcSource.getCapturerObserver().onFrameCaptured(upright);
                } finally { upright.release(); }
            } catch (Exception error) { post(() -> failedRtc(error)); }
            return;
        }
        long now = SystemClock.elapsedRealtime();
        if (transport != TransportPolicy.Source.HTTP || now < retryHttpAt || now-lastFrame < 66 || !busy.compareAndSet(false, true)) return;
        lastFrame = now;
        final JSONObject data;
        try { data = metadata(frame, current, false); }
        catch (Exception error) { busy.set(false); return; }
        frame.retain();
        try {
            sender.execute(() -> {
                try {
                    if (closed || policy.source() != TransportPolicy.Source.HTTP || !current.equals(session)) return;
                    byte[] jpeg = jpeg(frame);
                    StringBuilder suffix = new StringBuilder(query(current));
                    Iterator<String> keys = data.keys();
                    while (keys.hasNext()) {
                        String key = keys.next();
                        if (!key.equals("session") && !key.equals("pixels_upright")) suffix.append("&").append(key).append("=").append(data.opt(key));
                    }
                    JSONObject ack = api.send("usb/frame" + suffix, jpeg, "image/jpeg");
                    boolean recovered = httpFailures > 0 || lastStatus == 0;
                    httpFailures = 0;
                    policy.fallbackReceived(); publish();
                    long acceptedAt = SystemClock.elapsedRealtime();
                    if (recovered || acceptedAt-lastStatus >= 3000) {
                        lastStatus = acceptedAt;
                        link.connected(ack.getInt("received"), ack.getInt("saved"));
                    }
                } catch (Exception error) { failedHttp(error); }
                finally { frame.release(); busy.set(false); }
            });
        } catch (RejectedExecutionException ignored) { frame.release(); busy.set(false); }
    }
    private static VideoFrame upright(VideoFrame frame, long timestampNs) {
        int rotation = frame.getRotation();
        if (rotation == 0) {
            frame.getBuffer().retain();
            return new VideoFrame(frame.getBuffer(), 0, timestampNs);
        }
        VideoFrame.I420Buffer input = frame.getBuffer().toI420();
        int width = input.getWidth(), height = input.getHeight();
        JavaI420Buffer output = JavaI420Buffer.allocate(rotation == 180 ? width : height, rotation == 180 ? height : width);
        try {
            YuvHelper.I420Rotate(input.getDataY(), input.getStrideY(), input.getDataU(), input.getStrideU(),
                    input.getDataV(), input.getStrideV(), output.getDataY(), output.getStrideY(),
                    output.getDataU(), output.getStrideU(), output.getDataV(), output.getStrideV(), width, height, rotation);
            return new VideoFrame(output, 0, timestampNs);
        } catch (RuntimeException error) { output.release(); throw error; }
        finally { input.release(); }
    }
    private static byte[] jpeg(VideoFrame frame) {
        VideoFrame.I420Buffer yuv = frame.getBuffer().toI420();
        try {
            int width = yuv.getWidth(), height = yuv.getHeight();
            byte[] nv21 = new byte[width * height * 3 / 2];
            ByteBuffer y = yuv.getDataY(), u = yuv.getDataU(), v = yuv.getDataV();
            for (int row = 0; row < height; row++) {
                y.position(row * yuv.getStrideY());
                y.get(nv21, row * width, width);
            }
            int offset = width * height;
            for (int row = 0; row < height / 2; row++) {
                for (int col = 0; col < width / 2; col++) {
                    nv21[offset++] = v.get(row * yuv.getStrideV() + col);
                    nv21[offset++] = u.get(row * yuv.getStrideU() + col);
                }
            }
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            YuvImage image = new YuvImage(nv21, ImageFormat.NV21, width, height, null);
            if (!image.compressToJpeg(new Rect(0, 0, width, height), 75, out))
                throw new IllegalStateException("JPEG encoding failed");
            return out.toByteArray();
        } finally { yuv.release(); }
    }


    @Override public void close() {
        closed = true;
        policy.disconnected(); publish();
        sensors.unregisterListener(this);
        sender.execute(() -> {
            String current = session, kind = sessionKind;
            closeRtc();
            policy.disconnected(); publish();
            rtcSource.getCapturerObserver().onCapturerStopped();
            rtcTrack.dispose(); rtcSource.dispose();
            if (current != null) try { api.request(kind + "/stop" + query(current), new JSONObject()); } catch (Exception ignored) {}
        });
        sender.shutdown();
        try { if (!sender.awaitTermination(60, TimeUnit.SECONDS)) throw new IllegalStateException("Camera shutdown timed out"); }
        catch (InterruptedException error) { Thread.currentThread().interrupt(); }
    }
}
