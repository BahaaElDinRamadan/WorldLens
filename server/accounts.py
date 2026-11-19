"""Who is calling: the admin (dashboard) or one paired phone.

* The admin signs in on the dashboard with the access code (APP_TOKEN or data/.access-code) and gets a
  short-lived, in-memory session cookie, exactly as before.
* A phone never sees that code. The admin creates a one-time pairing code (shown as a QR code); the phone
  redeems it once and receives its own long-lived device token. Only a SHA-256 of the token is stored in
  MySQL, so tokens survive server restarts, and the admin can revoke a phone at any time.
* A device token is bound to one device id, and every route checks that a phone only touches its own data.
"""
from dataclasses import dataclass
import hashlib
import json
import logging
import os
import secrets
import socket
import ssl
import time

log = logging.getLogger('worldlens.accounts')

PAIRING_TTL_SECONDS = 600
PAIRING_ALPHABET = '23456789ABCDEFGHJKLMNPQRSTUVWXYZ'  # no 0/O/1/I: easy to read aloud and type
TOKEN_CACHE_SECONDS = 30
MDNS_TYPE = '_worldlens._tcp.local.'


@dataclass(frozen=True)
class Principal:
    role: str              # 'admin' or 'device'
    device: str | None = None

    @property
    def admin(self):
        return self.role == 'admin'


def hash_token(token):
    return hashlib.sha256(token.encode()).hexdigest()


def normalize_code(code):
    return ''.join(ch for ch in code.upper() if ch.isalnum())


class Accounts:
    def __init__(self, db):
        self.db = db
        self.pairings = {}   # code -> {'expires': ts, 'name': str}
        self._cache = {}     # token hash -> (device or None, checked_at)
        self._touched = {}   # device -> last time last_seen was written

    # Pairing ---------------------------------------------------------------------------------------
    def new_pairing(self, name=''):
        now = time.time()
        self.pairings = {c: p for c, p in self.pairings.items() if p['expires'] > now}
        code = ''.join(secrets.choice(PAIRING_ALPHABET) for _ in range(8))
        self.pairings[code] = {'expires': now + PAIRING_TTL_SECONDS, 'name': name.strip()[:80]}
        return code, self.pairings[code]['expires']

    def redeem(self, code, device, name, platform):
        """Single use: a code is consumed even if the database write then fails."""
        pairing = self.pairings.pop(normalize_code(code), None)
        if not pairing or pairing['expires'] < time.time():
            return None
        token = secrets.token_urlsafe(32)
        final_name = pairing['name'] or name.strip()[:80] or device
        self.db.save_device(device, final_name, hash_token(token), platform[:32] or 'unknown')
        self._forget(device)
        log.info('Paired device %s as "%s"', device, final_name)
        return token, final_name

    # Token lookup ----------------------------------------------------------------------------------
    def device_for(self, token):
        """Device id for a token, or None. Cached briefly; revocation clears the cache at once."""
        key = hash_token(token)
        now = time.time()
        cached = self._cache.get(key)
        if cached and now - cached[1] < TOKEN_CACHE_SECONDS:
            return cached[0]
        device = self.db.device_by_token(key)
        self._cache[key] = (device, now)
        if len(self._cache) > 1000:
            self._cache = {k: v for k, v in self._cache.items() if now - v[1] < TOKEN_CACHE_SECONDS}
        return device

    def touch(self, device):
        now = time.time()
        if now - self._touched.get(device, 0) >= 60:
            self._touched[device] = now
            self.db.touch_device(device, now)

    def revoke(self, device):
        removed = self.db.remove_device(device)
        self._forget(device)
        return removed

    def _forget(self, device):
        self._cache = {k: v for k, v in self._cache.items() if v[0] != device}


# Where phones can reach this server ----------------------------------------------------------------
def certificate_fingerprint(cert_path):
    """SHA-256 of the server certificate (DER). The app pins this, so it needs no CA and no hostname match."""
    if not cert_path or not os.path.exists(cert_path):
        return ''
    with open(cert_path, encoding='ascii') as handle:
        pem = handle.read()
    start = pem.index('-----BEGIN CERTIFICATE-----')
    end = pem.index('-----END CERTIFICATE-----') + len('-----END CERTIFICATE-----')
    return hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem[start:end])).hexdigest()


def local_ipv4():
    """Private IPv4 addresses of this laptop (Wi-Fi, Ethernet, USB tethering), most useful first."""
    found = []
    try:
        import ifaddr
        for adapter in ifaddr.get_adapters():
            for ip in adapter.ips:
                if isinstance(ip.ip, str) and not ip.ip.startswith(('127.', '169.254.')):
                    found.append(ip.ip)
    except Exception:
        try:
            found = [info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
        except OSError:
            found = []
    private = [ip for ip in dict.fromkeys(found) if ip.startswith(('10.', '192.168.', '172.'))]
    return private or list(dict.fromkeys(found))


def server_addresses(port, https):
    scheme = 'https' if https else 'http'
    # 127.0.0.1 works over USB (adb reverse); LAN addresses work over Wi-Fi or tethering.
    hosts = (local_ipv4() if https else []) + ['127.0.0.1']
    return [f'{scheme}://{host}:{port}' for host in hosts]


def pairing_payload(code, port, cert_path):
    fingerprint = certificate_fingerprint(cert_path)
    return json.dumps({'app': 'worldlens', 'v': 1, 'code': code, 'fp': fingerprint,
                       'urls': server_addresses(port, bool(fingerprint))}, separators=(',', ':'))


def qr_svg(text):
    import io
    import segno
    out = io.BytesIO()
    segno.make(text, error='m').save(out, kind='svg', scale=6, border=2, dark='#0b2730', light='#ffffff')
    return out.getvalue()


class Advertiser:
    """Announces the server on the local network (mDNS / DNS-SD), so a phone finds it after the laptop's
    IP address changes. The certificate fingerprint is included; the phone still verifies it on connect."""

    def __init__(self, port, cert_path):
        self.port, self.cert_path, self.zeroconf, self.info = port, cert_path, None, None

    async def start(self):
        try:
            from zeroconf import ServiceInfo
            from zeroconf.asyncio import AsyncZeroconf
            addresses = [socket.inet_aton(ip) for ip in local_ipv4()]
            if not addresses:
                return
            host = socket.gethostname().split('.')[0][:40] or 'laptop'
            self.info = ServiceInfo(MDNS_TYPE, f'WorldLens {host}.{MDNS_TYPE}', addresses=addresses, port=self.port,
                                    properties={'fp': certificate_fingerprint(self.cert_path), 'path': '/api/ping'},
                                    server=f'worldlens-{host.lower()}.local.')
            self.zeroconf = AsyncZeroconf()
            await self.zeroconf.async_register_service(self.info, allow_name_change=True)
            log.info('Announced on the local network as %s', self.info.name)
        except Exception:
            log.warning('Local network announcement (mDNS) unavailable; phones use the addresses from pairing.', exc_info=True)

    async def stop(self):
        if self.zeroconf:
            try:
                if self.info:
                    await self.zeroconf.async_unregister_service(self.info)
                await self.zeroconf.async_close()
            except Exception:
                pass
