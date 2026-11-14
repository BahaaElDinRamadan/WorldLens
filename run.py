"""Run from VS Code or a terminal. Paths are resolved relative to this project."""
import argparse
import logging
from pathlib import Path
import uvicorn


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
    logging.getLogger('asyncio').addFilter(QuietClientReset())
    try:
        uvicorn.run('server.main:create_app',factory=True,host=args.host,port=args.port,
                    ssl_certfile=args.cert,ssl_keyfile=args.key,log_level='info')
    except KeyboardInterrupt:
        pass  # Ctrl+C: uvicorn has already run the app shutdown (closes the depth worker)
