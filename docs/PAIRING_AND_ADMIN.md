# Users, pairing and the admin dashboard

## Roles

| Who | Signs in with | Can see / do |
|---|---|---|
| **Admin** (dashboard) | The access code (`APP_TOKEN` in `.env`, or `data/.access-code`) | Every phone: live camera, location, battery, history, questions; pair, rename and remove phones; send spoken messages; acknowledge SOS. Dataset import. |
| **Phone** (Android app) | Its own device token, received once when pairing | Only its own camera session, questions, history and alerts. Anything else returns HTTP 403. |

Phones never see the access code. The server stores only a SHA-256 of each device token (`paired_devices` table), so tokens survive a server restart. Removing a phone on the dashboard rejects it immediately (HTTP 401). The phone then asks to be paired again.

## Start the server

```powershell
.\.venv\Scripts\python.exe run.py          # HTTPS on all networks (USB, Wi-Fi, tethering)
.\.venv\Scripts\python.exe run.py --local  # old mode: plain HTTP on 127.0.0.1 only (adb reverse)
```

`run.py` starts the project's MySQL (`data/mysql.ini`) when it isn't running. It uses `certs/cert.pem` and `certs/key.pem`, or creates a private certificate if they are missing. It also announces the server on the local network (mDNS `_worldlens._tcp`). Open **https://localhost:8000/dashboard** on the laptop. If you used `scripts/setup_tls.py` (mkcert), the browser trusts the certificate. With the auto-created certificate, accept the browser warning once.

On Windows, allow Python through the firewall on **private** networks the first time, or phones can't connect over Wi-Fi.

## Pair a phone (once)

1. Dashboard → **Users** → **Pair a phone** → optionally type a name → **Create pairing code**.
2. In the app, tap **Scan pairing code** and point the camera at the QR code. Or tap **Enter the code by hand** and type the server address and the 8-character code.
3. The code works once and expires after 10 minutes.

The QR code contains the server's addresses and the SHA-256 fingerprint of its certificate. The app trusts exactly that certificate (pinning), so it works on any laptop IP address without installing a CA on the phone. A code typed by hand trusts the certificate seen during pairing.

## Staying connected (unplugged, screen off)

- The app tries the address that last worked, then the other paired addresses, then looks for the laptop's mDNS announcement. This lets it follow the laptop to a new Wi-Fi IP. Every candidate must present the pinned certificate.
- Camera uploads back off (1 → 15 s) while the server is unreachable and resume by themselves. If the server ended the camera session (HTTP 409), the app opens a new one.
- A heartbeat every 5 s sends battery, charging, network type and location (if allowed), and collects admin messages.
- While recording, a foreground service (notification with a **Stop** button) keeps the camera, microphone and speech running with the screen off.
- The header shows **Connected** / **Reconnecting…**. Losing the connection for more than 8 s is spoken once, and so is getting it back.

## Safety features

- **SOS**: tap the red SOS button twice, or say "help me", "SOS", "au secours" or "النجدة". The dashboard shows a red banner with the location and a link to the camera. **Acknowledge** tells the phone "Your helper has seen your SOS". Say "cancel SOS" to withdraw it.
- **Messages**: type a message on a user card. The phone speaks it in the chosen language.
- **Location** is kept in memory only (never in MySQL) and expires with the retention window (`KEEP_MINUTES`).

## API summary

| Route | Who |
|---|---|
| `GET /api/ping` | anyone (identifies a World Lens server) |
| `POST /api/pair` | anyone with a valid one-time code (rate-limited) |
| `POST /api/login` | admin access code → session cookie |
| `POST /api/devices/{id}/heartbeat`, `/sos`, `DELETE /sos` | that phone or admin |
| `usb/*`, `ask`, `frames`, `questions`, `preview`, `assistance`, `history` | that phone or admin |
| `/api/admin/pairings`, `/api/admin/users` (`GET`, `PATCH`, `DELETE`), `/message`, `/sos/ack`, `/api/import` | admin only |

Tests: `tests/test_accounts.py` covers pairing, isolation between phones, admin-only routes, revocation, messages and SOS.
