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
import org.json.JSONObject;
import org.webrtc.VideoFrame;
import org.webrtc.VideoSink;
import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Sends sampled camera frames to the server and heals the connection by itself:
 * the camera session is (re)opened lazily, a session the server ended (HTTP 409) is reopened, and after
 * network errors uploads pause with growing back-off while {@link Api#locate} looks for the laptop again
 * (another address, or its new IP on Wi-Fi). The camera keeps running the whole time.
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
    private final ExecutorService sender = Executors.newSingleThreadExecutor();
    private final AtomicBoolean busy = new AtomicBoolean();
    private long lastFrame, lastStatus, retryAt;
    private int failures;
    private volatile String session;
    private boolean closed;
    private final SensorManager sensors;
    private double heading;
    private long headingTime;

    @Override public synchronized void onSensorChanged(SensorEvent e) {
        float[] matrix = new float[9];
        SensorManager.getRotationMatrixFromVector(matrix, e.values);
        // Project the rear camera axis (-Z) onto the horizontal east/north plane.
        double east = -matrix[2], north = -matrix[5];
        headingTime = 0;
        if (Math.hypot(east, north) > 0.5) {
            heading = Math.toDegrees(Math.atan2(east, north));
            headingTime = e.timestamp;
        }
    }
    @Override public void onAccuracyChanged(Sensor sensor, int accuracy) {}

    CameraPreview(Context context, Api api, String device, Link link, LocationTracker location, boolean rearCamera) {
        this.api = api;
        this.device = device;
        this.link = link;
        this.location = location;
        sensors = (SensorManager) context.getSystemService(Context.SENSOR_SERVICE);
        Sensor rotation = sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR);
        if (rotation == null) rotation = sensors.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR);
        if (rearCamera && rotation != null) sensors.registerListener(this, rotation, SensorManager.SENSOR_DELAY_GAME);
        sender.execute(this::openSession);
    }

    /** Runs on the sender thread. */
    private void openSession() {
        try {
            session = api.request("usb/start?device=" + device, new JSONObject()).getString("session");
            failures = 0;
        } catch (Exception ex) {
            failed(ex);
        }
    }

    @Override public synchronized void onFrame(VideoFrame frame) {
        long now = SystemClock.elapsedRealtime();
        if (closed || now < retryAt || now - lastFrame < 250 || !busy.compareAndSet(false, true)) return;
        lastFrame = now;
        String pose = (headingTime != 0 && SystemClock.elapsedRealtimeNanos()-headingTime < 250_000_000L
                ? "&heading=" + heading : "") + location.query();
        frame.retain();
        sender.execute(() -> {
            try {
                byte[] data;
                int rotation = frame.getRotation();
                try { data = jpeg(frame); }
                finally { frame.release(); }
                if (session == null) openSession();
                String current = session;
                if (current == null) return;
                JSONObject ack = api.send("usb/frame?device=" + device + "&session=" + current + "&rotation=" + rotation + pose,
                        data, "image/jpeg");
                boolean recovered = failures > 0;
                failures = 0;
                if (recovered || now - lastStatus >= 3000) {
                    link.connected(ack.getInt("received"), ack.getInt("saved"));
                    lastStatus = now;
                }
            } catch (Exception ex) {
                failed(ex);
            } finally { busy.set(false); }
        });
    }

    /** Sender thread: decide how to recover from one failed request. */
    private void failed(Exception ex) {
        int code = ex instanceof Api.HttpException ? ((Api.HttpException) ex).code : 0;
        if (code == 401 || code == 403) {
            session = null;
            synchronized (this) { closed = true; }
            link.revoked(((Api.HttpException) ex).detail);
            return;
        }
        if (code == 409) { session = null; return; } // server ended the camera session: reopen on the next frame
        failures++;
        long wait = Math.min(15_000L, 1000L << Math.min(4, failures - 1));
        synchronized (this) { retryAt = SystemClock.elapsedRealtime() + wait; }
        link.reconnecting(ex.getLocalizedMessage());
        if (failures >= 2 && code == 0 && api.locate()) {
            session = null;
            synchronized (this) { retryAt = 0; }
        }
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

    @Override public synchronized void close() {
        closed = true;
        sensors.unregisterListener(this);
        String current = session;
        sender.execute(() -> {
            if (current == null) return;
            try { api.request("usb/stop?device=" + device + "&session=" + current, new JSONObject()); } catch (Exception ignored) {}
        });
        sender.shutdown();
    }
}
