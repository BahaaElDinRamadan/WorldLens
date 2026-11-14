"""Probe certificate trust and hostname matching on this laptop's actual LAN interface."""
import hashlib
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
from pathlib import Path
import socket
import ssl
import threading

ROOT = Path(__file__).resolve().parents[1]


def main():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'WorldLens TLS probe')
        def log_message(self, *args):
            pass
    server=HTTPServer(('192.168.1.8',0),Handler)
    context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version=ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(ROOT/'certs/cert.pem',ROOT/'certs/key.pem')
    server.socket=context.wrap_socket(server.socket,server_side=True)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    report={'physical_phone_tested':False,'transport_probe_only':True,'host':'192.168.1.8'}
    def probe(client_context,hostname):
        with socket.create_connection(server.server_address,timeout=3) as raw:
            with client_context.wrap_socket(raw,server_hostname=hostname) as secure:
                return hashlib.sha256(secure.getpeercert(binary_form=True)).hexdigest()
    try:
        explicit=ssl.create_default_context(cafile=str(ROOT/'android/app/src/debug/res/raw/worldlens_local_ca.pem'))
        report['verified_sha256']=probe(explicit,'192.168.1.8')
        report['apk_public_ca_trust_verified']=True
        try:
            probe(explicit,'192.168.1.9')
            raise AssertionError('Wrong hostname unexpectedly verified')
        except ssl.SSLCertVerificationError:
            report['wrong_hostname_rejected']=True
        try:
            probe(ssl.create_default_context(),'192.168.1.8')
            report['windows_system_trust_verified']=True
        except ssl.SSLCertVerificationError:
            report['windows_system_trust_verified']=False
        output=ROOT/'.test-runtime/ai-integration/tls.json'
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)

if __name__ == '__main__':
    main()
