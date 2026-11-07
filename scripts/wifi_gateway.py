"""Expose the existing loopback backend over TLS on one private LAN address."""
import argparse
import asyncio
from contextlib import suppress
from datetime import datetime, timedelta, timezone
import ipaddress
from pathlib import Path
import ssl

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

ROOT = Path(__file__).resolve().parents[1]
CERTS = ROOT / 'certs' / 'wifi'
PEM = serialization.Encoding.PEM


def new_certificate(subject, issuer, public_key, days):
    now = datetime.now(timezone.utc)
    return (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer)
            .public_key(public_key).serial_number(x509.random_serial_number())
            .not_valid_before(now-timedelta(minutes=5)).not_valid_after(now+timedelta(days=days)))


def save_key(path, key):
    path.write_bytes(key.private_bytes(PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))


def prepare(address):
    CERTS.mkdir(parents=True, exist_ok=True)
    ca_file, key_file = CERTS/'ca.pem', CERTS/'ca-key.pem'
    if not ca_file.exists() and not key_file.exists():
        key = ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,'World Lens tester CA')])
        ca = new_certificate(name,name,key.public_key(),1825).add_extension(
            x509.BasicConstraints(ca=True,path_length=0),critical=True).sign(key,hashes.SHA256())
        save_key(key_file,key)
        ca_file.write_bytes(ca.public_bytes(PEM))
    ca = x509.load_pem_x509_certificate(ca_file.read_bytes())
    key = serialization.load_pem_private_key(key_file.read_bytes(),password=None)
    leaf = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME,'World Lens LAN')])
    cert = (new_certificate(name,ca.subject,leaf.public_key(),90)
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(address)]),critical=False)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]),critical=False)
            .sign(key,hashes.SHA256()))
    save_key(CERTS/'server-key.pem',leaf)
    (CERTS/'server.pem').write_bytes(cert.public_bytes(PEM))
    resource = ROOT/'android/app/src/debug/res/raw/worldlens_test_ca.pem'
    resource.parent.mkdir(parents=True,exist_ok=True)
    resource.write_bytes(ca.public_bytes(PEM))


async def relay(client, outbound):
    backend = None
    async def copy(reader, writer):
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    tasks = []
    try:
        upstream, backend = await asyncio.open_connection('127.0.0.1',8000)
        tasks = [asyncio.create_task(copy(client,backend)), asyncio.create_task(copy(upstream,outbound))]
        await asyncio.wait(tasks,return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in tasks: task.cancel()
        await asyncio.gather(*tasks,return_exceptions=True)
        if backend: backend.close()
        outbound.close()


async def serve(address):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(CERTS/'server.pem',CERTS/'server-key.pem')
    server = await asyncio.start_server(relay,str(address),8443,ssl=context)
    async with server: await server.serve_forever()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('address',type=ipaddress.IPv4Address)
    parser.add_argument('--prepare',action='store_true')
    args = parser.parse_args()
    if not args.address.is_private or args.address.is_unspecified or args.address.is_loopback:
        parser.error('Use the private IP of the laptop on the testers’ LAN.')
    if args.prepare: prepare(args.address)
    else: asyncio.run(serve(args.address))
