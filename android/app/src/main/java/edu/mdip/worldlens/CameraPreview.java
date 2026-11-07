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
import java.util.function.Consumer;

/** Send sampled preview frames on the same authenticated connection as the API. */
final class CameraPreview implements VideoSink, SensorEventListener, AutoCloseable {
    private final Api api;
    private final String route;
    private final String stopRoute;
    private final Consumer<String> status;
    private final ExecutorService sender = Executors.newSingleThreadExecutor();
    private final AtomicBoolean busy = new AtomicBoolean();
    private long lastFrame;
    private long lastStatus;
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


    CameraPreview(Context context, Api api, String device, Consumer<String> status, boolean rearCamera) throws Exception {
        this.api = api;
        this.status = status;
        String session = api.request("usb/start?device=" + device, new JSONObject()).getString("session");
        String query = "?device=" + device + "&session=" + session;
        route = "usb/frame" + query + "&rotation=";
        stopRoute = "usb/stop" + query;
        sensors = (SensorManager) context.getSystemService(Context.SENSOR_SERVICE);
        Sensor rotation = sensors.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR);
        if (rotation == null) rotation = sensors.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR);
        if (rearCamera && rotation != null) sensors.registerListener(this, rotation, SensorManager.SENSOR_DELAY_GAME);
    }

    @Override public synchronized void onFrame(VideoFrame frame) {
        long now = SystemClock.elapsedRealtime();
        if (closed || now - lastFrame < 250 || !busy.compareAndSet(false, true)) return;
        lastFrame = now;
        String pose = headingTime != 0 && SystemClock.elapsedRealtimeNanos()-headingTime < 250_000_000L
                ? "&heading=" + heading : "";
        frame.retain();
        sender.execute(() -> {
            try {
                byte[] data;
                int rotation = frame.getRotation();
                try { data = jpeg(frame); }
                finally { frame.release(); }
                JSONObject ack = api.send(route + rotation + pose, data, "image/jpeg");
                if (now - lastStatus >= 3000) {
                    status.accept("Camera live · " + ack.getInt("received") + " received · "
                            + ack.getInt("saved") + " saved");
                    lastStatus = now;
                }
            } catch (Exception ex) {
                status.accept("Camera upload failed: " + ex.getLocalizedMessage());
            } finally { busy.set(false); }
        });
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
        sender.execute(() -> {
            try { api.request(stopRoute, new JSONObject()); } catch (Exception ignored) {}
        });
        sender.shutdown();
    }
}
