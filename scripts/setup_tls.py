"""Validate or issue a LAN certificate and copy only its public CA into debug APKs."""
import argparse
from datetime import datetime, timezone
import ipaddress
from pathlib import Path
import shutil
import ssl
import subprocess
from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes

ROOT = Path(__file__).resolve().parents[1]


def validate(address, ca_path):
    ca = x509.load_pem_x509_certificate(ca_path.read_bytes())
    cert = x509.load_pem_x509_certificate((ROOT/'certs/cert.pem').read_bytes())
    cert.verify_directly_issued_by(ca)
    now = datetime.now(timezone.utc)
    if not cert.not_valid_before_utc <= now <= cert.not_valid_after_utc:
        raise ValueError('Server certificate expired or not yet valid')
    names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    if ipaddress.ip_address(address) not in names.get_values_for_type(x509.IPAddress):
        raise ValueError('Current laptop IP missing from certificate SAN')
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(ROOT/'certs/cert.pem', ROOT/'certs/key.pem')
    return cert


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--address', default='192.168.1.8', type=ipaddress.ip_address)
    parser.add_argument('--check', action='store_true', help='Validate only; do not issue or copy files')
    args = parser.parse_args()
    if not args.address.is_private or args.address.is_unspecified or args.address.is_loopback:
        parser.error('Use the laptop private LAN address')
    mkcert = shutil.which('mkcert')
    if not mkcert:
        parser.error('Install mkcert, run mkcert -install, and rerun this command')
    result = subprocess.run([mkcert, '-CAROOT'], check=True, capture_output=True, text=True)
    ca_path = Path(result.stdout.strip())/'rootCA.pem'
    try:
        cert = validate(str(args.address), ca_path)
    except (OSError, ValueError, InvalidSignature, ssl.SSLError):
        if args.check:
            raise
        (ROOT/'certs').mkdir(exist_ok=True)
        subprocess.run([mkcert, '-cert-file', str(ROOT/'certs/cert.pem'), '-key-file', str(ROOT/'certs/key.pem'),
                        str(args.address), 'localhost', '127.0.0.1'], check=True)
        cert = validate(str(args.address), ca_path)
    if not args.check:
        # Public CA only. Never copy rootCA-key.pem, server keys or disable verification.
        target = ROOT/'android/app/src/debug/res/raw/worldlens_local_ca.pem'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(ca_path.read_bytes())
        (ROOT/'certs/phone-rootCA.crt').write_bytes(ca_path.read_bytes())
    print('Hostname, issuer signature, expiry and server key verified for', str(args.address))
    print('Certificate SHA-256:', cert.fingerprint(hashes.SHA256()).hex())
    print('Debug APK trusts this public CA after rebuilding/reinstalling. Browsers require installing certs/phone-rootCA.crt as a user CA.')
    print('Start: .venv/Scripts/python.exe run.py --host 0.0.0.0 --cert certs/cert.pem --key certs/key.pem')

if __name__ == '__main__':
    main()
