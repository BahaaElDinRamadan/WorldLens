package edu.mdip.worldlens;

import android.Manifest;
import android.content.Context;
import android.content.pm.PackageManager;
import android.location.Location;
import android.location.LocationListener;
import android.location.LocationManager;
import android.os.Bundle;
import android.os.Looper;
import android.os.SystemClock;
import org.json.JSONObject;

/** Latest GPS/network position while recording. Optional: without permission it simply reports nothing. */
final class LocationTracker implements LocationListener {
    private final LocationManager manager;
    private Location location;
    private boolean running;

    LocationTracker(Context context) {
        manager = (LocationManager) context.getApplicationContext().getSystemService(Context.LOCATION_SERVICE);
    }

    static boolean permitted(Context context) {
        return context.checkSelfPermission(Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
                || context.checkSelfPermission(Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED;
    }

    synchronized void start(Context context) {
        if (running || manager == null || !permitted(context)) return;
        running = true;
        for (String provider : new String[]{LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER}) {
            try {
                if (!manager.isProviderEnabled(provider)) continue;
                Location last = manager.getLastKnownLocation(provider);
                if (last != null) onLocationChanged(last);
                manager.requestLocationUpdates(provider, 5000, 0, this, Looper.getMainLooper());
            } catch (SecurityException | IllegalArgumentException ignored) {
                // Permission withdrawn or provider missing: carry on without location.
            }
        }
    }

    synchronized void stop() {
        if (manager != null) manager.removeUpdates(this);
        running = false;
    }

    /** Keep the best recent fix: a newer one, or a more accurate one from about the same moment. */
    @Override public synchronized void onLocationChanged(Location fix) {
        if (location == null) { location = fix; return; }
        long newer = fix.getElapsedRealtimeNanos() - location.getElapsedRealtimeNanos();
        if (newer < 0) return;  // e.g. an old cached fix from another provider
        boolean moreAccurate = fix.hasAccuracy() && (!location.hasAccuracy() || fix.getAccuracy() <= location.getAccuracy());
        if (newer > 10_000_000_000L || moreAccurate) location = fix;
    }
    @Override public void onStatusChanged(String provider, int state, Bundle extras) {}
    @Override public void onProviderEnabled(String provider) {}
    @Override public void onProviderDisabled(String provider) {}

    private synchronized Location fresh() {
        if (location == null) return null;
        long ageMs = (SystemClock.elapsedRealtimeNanos() - location.getElapsedRealtimeNanos()) / 1_000_000L;
        return ageMs < 0 || ageMs > 10 * 60_000L ? null : location;
    }

    private long ageMs(Location fix) { return (SystemClock.elapsedRealtimeNanos() - fix.getElapsedRealtimeNanos()) / 1_000_000L; }

    /** Query suffix; Double.toString is locale-independent (always a '.' decimal). */
    String query() {
        Location fix = fresh();
        if (fix == null) return "";
        return "&lat=" + fix.getLatitude() + "&lon=" + fix.getLongitude()
                + (fix.hasAccuracy() ? "&acc=" + fix.getAccuracy() : "") + "&fix_age=" + (ageMs(fix) / 1000.0);
    }

    /** Adds lat/lon/acc/fix_age to a JSON body when a recent fix exists. */
    JSONObject into(JSONObject body) throws org.json.JSONException {
        Location fix = fresh();
        if (fix == null) return body;
        body.put("lat", fix.getLatitude()).put("lon", fix.getLongitude()).put("fix_age", ageMs(fix) / 1000.0);
        if (fix.hasAccuracy()) body.put("acc", fix.getAccuracy());
        return body;
    }
}
