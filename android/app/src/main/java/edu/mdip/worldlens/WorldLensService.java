package edu.mdip.worldlens;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;

/**
 * Foreground service that keeps World Lens running while the screen is off or another app is open.
 * The camera, microphone and speech stay in MainActivity; this service only tells Android the app is
 * actively in use (with a visible notification), so the system does not stop its camera or microphone,
 * and holds a partial wake lock so the CPU keeps uploading frames.
 */
public class WorldLensService extends Service {
    static final String CHANNEL = "worldlens_active";
    static final String ACTION_STOP = "edu.mdip.worldlens.STOP";
    private PowerManager.WakeLock wake;

    static void start(Context context, boolean location) {
        Intent intent = new Intent(context, WorldLensService.class).putExtra("location", location);
        context.startForegroundService(intent);
    }

    static void stop(Context context) { context.stopService(new Intent(context, WorldLensService.class)); }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        NotificationManager manager = getSystemService(NotificationManager.class);
        manager.createNotificationChannel(new NotificationChannel(CHANNEL, "World Lens active", NotificationManager.IMPORTANCE_LOW));
        PendingIntent open = PendingIntent.getActivity(this, 0, new Intent(this, MainActivity.class)
                .setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE);
        PendingIntent stop = PendingIntent.getActivity(this, 1, new Intent(this, MainActivity.class).setAction(ACTION_STOP)
                .setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE);
        Notification notification = new Notification.Builder(this, CHANNEL)
                .setSmallIcon(android.R.drawable.ic_menu_camera)
                .setContentTitle("World Lens is on")
                .setContentText("Camera and microphone are in use. Tap to open.")
                .setContentIntent(open)
                .setOngoing(true)
                .addAction(new Notification.Action.Builder(null, "Stop", stop).build())
                .build();
        boolean location = intent != null && intent.getBooleanExtra("location", false);
        if (Build.VERSION.SDK_INT >= 30) {
            int types = ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA | ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE;
            if (location) types |= ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION;
            try {
                startForeground(1, notification, types);
            } catch (RuntimeException e) {
                // e.g. microphone refused: keep at least the camera running in the background.
                startForeground(1, notification, ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA);
            }
        } else {
            startForeground(1, notification);
        }
        if (wake == null) {
            wake = ((PowerManager) getSystemService(POWER_SERVICE)).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "WorldLens:recording");
            wake.setReferenceCounted(false);
            wake.acquire(6 * 60 * 60 * 1000L); // safety limit; released when recording stops
        }
        return START_NOT_STICKY;
    }

    @Override public void onDestroy() {
        if (wake != null && wake.isHeld()) wake.release();
        wake = null;
        super.onDestroy();
    }

    @Override public IBinder onBind(Intent intent) { return null; }
}
