"""Run from VS Code or a terminal. Paths are resolved relative to this project."""
import argparse
from pathlib import Path
import uvicorn

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--host',default='127.0.0.1')
    p.add_argument('--port',type=int,default=8000)
    p.add_argument('--cert')
    p.add_argument('--key')
    args = p.parse_args()
    if bool(args.cert) != bool(args.key):
        p.error('Provide both --cert and --key.')
    if args.host not in ('127.0.0.1','localhost','::1') and not args.cert:
        p.error('Phone/LAN access requires HTTPS. See README: Phone setup.')
    uvicorn.run('server.main:create_app',factory=True,host=args.host,port=args.port,
                ssl_certfile=args.cert,ssl_keyfile=args.key,log_level='info')
