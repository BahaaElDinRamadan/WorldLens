package edu.mdip.worldlens;

import android.content.Context;
import org.webrtc.*;
import java.util.function.Consumer;

final class CameraStream implements AutoCloseable {
    private final Context context;
    private final Consumer<String> status;
    private VideoCapturer camera;
    private VideoSource source;
    private VideoTrack track;
    private CameraPreview preview;
    private PeerConnectionFactory factory;
    private EglBase egl;
    private SurfaceTextureHelper helper;
    private FrameMetadataEncoder metadataEncoder;
    private boolean closed;

    CameraStream(Context context, Consumer<String> status) {
        this.context = context;
        this.status = status;
    }

    void start(Api api, String device, CameraPreview.Link link, LocationTracker location) throws Exception {
        PeerConnectionFactory.initialize(PeerConnectionFactory.InitializationOptions.builder(context).createInitializationOptions());
        egl = EglBase.create();
        metadataEncoder = new FrameMetadataEncoder(new DefaultVideoEncoderFactory(egl.getEglBaseContext(), true, true));
        factory = PeerConnectionFactory.builder()
                .setVideoEncoderFactory(metadataEncoder)
                .setVideoDecoderFactory(new DefaultVideoDecoderFactory(egl.getEglBaseContext())).createPeerConnectionFactory();
        Camera2Enumerator cameras = new Camera2Enumerator(context);
        String[] names = cameras.getDeviceNames();
        if (names.length == 0) throw new IllegalStateException("No camera found");
        String selected = names[0];
        for (String name : names) if (cameras.isBackFacing(name)) { selected = name; break; }
        camera = cameras.createCapturer(selected, null);
        helper = SurfaceTextureHelper.create("Camera capture", egl.getEglBaseContext());
        source = factory.createVideoSource(false, false);
        camera.initialize(helper, context, source.getCapturerObserver());
        camera.startCapture(640, 480, 15);
        track = factory.createVideoTrack("camera", source);
        preview = new CameraPreview(context, api, device, link, location, cameras.isBackFacing(selected), factory, metadataEncoder, status);
        track.addSink(preview);
    }

    /** For the optional on-screen preview (a SurfaceViewRenderer). */
    EglBase.Context eglContext() { return egl == null ? null : egl.getEglBaseContext(); }
    synchronized void attach(VideoSink sink) { if (track != null) track.addSink(sink); }
    synchronized void detach(VideoSink sink) { if (track != null) track.removeSink(sink); }

    public synchronized void close() {
        if (closed) return;
        closed = true;
        if (preview != null) { track.removeSink(preview); preview.close(); }
        if (camera != null) {
            try { camera.stopCapture(); } catch (InterruptedException ex) { Thread.currentThread().interrupt(); }
            camera.dispose();
        }
        if (track != null) track.dispose();
        if (source != null) source.dispose();
        if (helper != null) helper.dispose();
        if (factory != null) factory.dispose();
        if (egl != null) egl.release();
    }
}
