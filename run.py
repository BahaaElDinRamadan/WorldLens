"""Start World Lens. Run from VS Code or a terminal; paths are resolved relative to this project.

Default: HTTPS on every network interface (USB, Wi-Fi, tethering), so a paired phone keeps working when it is
unplugged. Phones pin the certificate fingerprint they receive when pairing, so any laptop IP address works.
`--local` keeps the old behaviour: plain HTTP on 127.0.0.1 only (USB with `adb reverse`, or this laptop).
"""
import argparse
import configparser
import datetime
import ipaddress
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import uvicorn

ROOT = Path(__file__).resolve().parent


class QuietClientReset(logging.Filter):
    """Windows' asyncio logs "ConnectionResetError: [WinError 10054]" whenever a client (a phone leaving Wi-Fi,
    a closed browser tab, the app stopping) drops a TCP connection without closing it. It is not a server
    fault. Only that exact error is downgraded to DEBUG; every other asyncio error is still reported."""

    def filter(self, record):
        error = record.exc_info[1] if record.exc_info else None
        if isinstance(error, ConnectionResetError) and getattr(error, 'winerror', None) == 10054:
            logging.getLogger('worldlens.connection').debug('Client reset the connection (WinError 10054)')
            return False
        return True


def port_open(host, port, timeout=1.0):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def ensure_mysql():
    """Start this project's own MySQL instance (data/mysql.ini) if it is configured and not running yet."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    host, port = os.getenv('MYSQL_HOST', '127.0.0.1'), int(os.getenv('MYSQL_PORT', '3306'))
    if port_open(host, port):
        return
    ini = ROOT / 'data/mysql.ini'
    if host not in ('127.0.0.1', 'localhost') or not ini.exists():
        print(f'WORLD LENS: MySQL is not reachable on {host}:{port}. Start it, then run this again.', flush=True)
        return
    parser = configparser.ConfigParser(strict=False, allow_no_value=True, interpolation=None)  # my.ini has bare flags like skip-log-bin
    parser.read(ini)
    if parser.get('mysqld', 'port', fallback='').strip('"') != str(port):
        print(f'WORLD LENS: MySQL is not reachable on port {port}, and data/mysql.ini uses another port.', flush=True)
        return
    binary = Path(parser.get('mysqld', 'basedir', fallback='').strip('"')) / 'bin' / ('mysqld.exe' if os.name == 'nt' else 'mysqld')
    if not binary.exists():
        print(f'WORLD LENS: MySQL server binary not found at {binary}.', flush=True)
        return
    print('WORLD LENS: starting the project MySQL server…', flush=True)
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'DETACHED_PROCESS', 0)
    subprocess.Popen([str(binary), f'--defaults-file={ini}'], creationflags=flags,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, close_fds=True)
    for _ in range(40):
        if port_open(host, port):
            return
        time.sleep(0.5)
    print('WORLD LENS: MySQL did not start; see data/mysql-error.log.', flush=True)


def self_signed(cert, key):
    """A private certificate for this laptop. Phones pin its fingerprint; browsers will show a warning
    unless you use scripts/setup_tls.py (mkcert) instead."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    private = ec.generate_private_key(ec.SECP256R1())
    names = [x509.DNSName('localhost'), x509.IPAddress(ipaddress.ip_address('127.0.0.1'))]
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'World Lens local server')])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
                   .public_key(private.public_key()).serial_number(x509.random_serial_number())
                   .not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=825))
                   .add_extension(x509.SubjectAlternativeName(names), critical=False)
                   .sign(private, hashes.SHA256()))
    cert.parent.mkdir(parents=True, exist_ok=True)
    key.write_bytes(private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
    cert.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--host', help='default: 0.0.0.0 (all networks) with HTTPS; 127.0.0.1 with --local')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--cert', help='default: certs/cert.pem (created automatically if missing)')
    p.add_argument('--key', help='default: certs/key.pem')
    p.add_argument('--local', action='store_true', help='plain HTTP on 127.0.0.1 only (USB with adb reverse)')
    args = p.parse_args()
    if bool(args.cert) != bool(args.key):
        p.error('Provide both --cert and --key.')

    if args.local:
        host, cert, key = args.host or '127.0.0.1', None, None
        if host not in ('127.0.0.1', 'localhost', '::1'):
            p.error('--local serves plain HTTP and only on this computer.')
    else:
        host = args.host or '0.0.0.0'
        cert, key = Path(args.cert or ROOT / 'certs/cert.pem'), Path(args.key or ROOT / 'certs/key.pem')
        if not args.cert and not (cert.exists() and key.exists()):
            print('WORLD LENS: creating a private HTTPS certificate in certs/ …', flush=True)
            self_signed(cert, key)
        if not (cert.exists() and key.exists()):
            p.error(f'Certificate or key not found: {cert}, {key}')

    ensure_mysql()
    os.environ['WORLDLENS_PORT'] = str(args.port)
    os.environ['WORLDLENS_CERT'] = str(cert) if cert else ''
    os.environ['WORLDLENS_MDNS'] = '1' if cert and host in ('0.0.0.0', '::') else '0'
    scheme = 'https' if cert else 'http'
    print(f'WORLD LENS: dashboard {scheme}://localhost:{args.port}/dashboard  (admin code: data/.access-code or APP_TOKEN)', flush=True)
    if cert and host in ('0.0.0.0', '::'):
        print('WORLD LENS: phones pair from the dashboard (Users → Pair a phone) and then work over USB, Wi-Fi or tethering.', flush=True)
        if os.name == 'nt':
            print('WORLD LENS: if a phone cannot connect over Wi-Fi, allow Python through Windows Firewall on private networks.', flush=True)

    logging.getLogger('asyncio').addFilter(QuietClientReset())
    try:
        uvicorn.run('server.main:create_app', factory=True, host=host, port=args.port,
                    ssl_certfile=str(cert) if cert else None, ssl_keyfile=str(key) if key else None, log_level='info')
    except KeyboardInterrupt:
        pass  # Ctrl+C: uvicorn has already run the app shutdown (closes the depth worker)


if __name__ == '__main__':
    sys.exit(main())
