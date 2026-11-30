package edu.mdip.worldlens;

import java.io.ByteArrayOutputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.Arrays;
import java.util.concurrent.ConcurrentHashMap;
import org.webrtc.*;

/** H.264 SEI keeps capture metadata in the same RTP access unit as its image.
 * No data-channel arrival-time matching, synthetic pixels, or unbounded queue.
 */
final class FrameMetadataEncoder implements VideoEncoderFactory {
    static final byte[] UUID = "WorldLensFrame01".getBytes(StandardCharsets.US_ASCII);
    private final VideoEncoderFactory delegate;
    private final ConcurrentHashMap<Long, byte[]> frames = new ConcurrentHashMap<>();
    private long misses;
    FrameMetadataEncoder(VideoEncoderFactory delegate) { this.delegate = delegate; }
    void remember(long timestampNs, byte[] metadata) {
        if (frames.size() >= 48) frames.clear(); // encoded/dropped captures cannot accumulate
        frames.put(timestampNs / 1_000_000L, metadata);
    }
    void clear() { frames.clear(); }
    public VideoCodecInfo[] getSupportedCodecs() {
        return Arrays.stream(delegate.getSupportedCodecs()).filter(c -> c.name.equalsIgnoreCase("H264")).toArray(VideoCodecInfo[]::new);
    }
    public VideoCodecInfo[] getImplementations() { return getSupportedCodecs(); }
    public VideoEncoder createEncoder(VideoCodecInfo codec) {
        VideoEncoder encoder = delegate.createEncoder(codec);
        return encoder == null ? null : new Encoder(encoder);
    }
    static byte[] sei(byte[] metadata) {
        byte[] payload = new byte[UUID.length + metadata.length];
        System.arraycopy(UUID, 0, payload, 0, UUID.length);
        System.arraycopy(metadata, 0, payload, UUID.length, metadata.length);
        ByteArrayOutputStream rbsp = new ByteArrayOutputStream();
        rbsp.write(5); // user_data_unregistered
        int size = payload.length;
        while (size >= 255) { rbsp.write(255); size -= 255; }
        rbsp.write(size);
        rbsp.write(payload, 0, payload.length);
        rbsp.write(128); // rbsp_trailing_bits
        ByteArrayOutputStream nal = new ByteArrayOutputStream();
        nal.write(0); nal.write(0); nal.write(0); nal.write(1); nal.write(6);
        int zeros = 0;
        for (byte item : rbsp.toByteArray()) {
            int value = item & 255;
            if (zeros >= 2 && value <= 3) { nal.write(3); zeros = 0; }
            nal.write(value);
            zeros = value == 0 ? zeros + 1 : 0;
        }
        return nal.toByteArray();
    }
    private final class Encoder implements VideoEncoder {
        private final VideoEncoder encoder;
        Encoder(VideoEncoder encoder) { this.encoder = encoder; }
        public boolean isHardwareEncoder() { return encoder.isHardwareEncoder(); }
        public VideoCodecStatus initEncode(Settings settings, Callback callback) {
            return encoder.initEncode(settings, (image, info) -> {
                byte[] metadata = frames.remove(image.captureTimeNs / 1_000_000L);
                if (metadata == null) {
                    // Without metadata the server rejects WebRTC after 8 s; make the cause visible in logcat.
                    if (++misses % 30 == 1) Logging.w("WorldLensRtc", "encoded frame without metadata: captureTimeNs="
                            + image.captureTimeNs + " pending=" + frames.keySet() + " misses=" + misses);
                    callback.onEncodedFrame(image, info); return;
                }
                byte[] header = sei(metadata);
                ByteBuffer original = image.buffer.duplicate();
                ByteBuffer combined = ByteBuffer.allocateDirect(header.length + original.remaining());
                combined.put(header).put(original).flip();
                EncodedImage tagged = EncodedImage.builder().setBuffer(combined, null)
                        .setEncodedWidth(image.encodedWidth).setEncodedHeight(image.encodedHeight)
                        .setCaptureTimeNs(image.captureTimeNs).setFrameType(image.frameType)
                        .setRotation(image.rotation).setQp(image.qp).createEncodedImage();
                try { callback.onEncodedFrame(tagged, info); }
                finally { tagged.release(); }
            });
        }
        public VideoCodecStatus release() { clear(); return encoder.release(); }
        public VideoCodecStatus encode(VideoFrame frame, EncodeInfo info) { return encoder.encode(frame, info); }
        public VideoCodecStatus setRateAllocation(BitrateAllocation rates, int fps) { return encoder.setRateAllocation(rates, fps); }
        public VideoCodecStatus setRates(RateControlParameters rates) { return encoder.setRates(rates); }
        public ScalingSettings getScalingSettings() { return encoder.getScalingSettings(); }
        public ResolutionBitrateLimits[] getResolutionBitrateLimits() { return encoder.getResolutionBitrateLimits(); }
        public EncoderInfo getEncoderInfo() { return encoder.getEncoderInfo(); }
        public String getImplementationName() { return encoder.getImplementationName(); }
    }
}
