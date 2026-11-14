"""Run pytest on a fresh loopback-only MySQL instance, preserving the user's server."""
import argparse
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import time
import pymysql

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mysqld', type=Path, default=Path('C:/Program Files/MySQL/MySQL Server 8.0/bin/mysqld.exe'))
    args, tests = parser.parse_known_args()
    if not args.mysqld.is_file():
        parser.error('Supply --mysqld with an installed MySQL server binary')
    runtime = ROOT/'.test-runtime'/('mysql-ai-'+secrets.token_hex(4))
    runtime.mkdir(parents=True)
    # New directory only; never reuse, initialize, reset or delete a user's data directory.
    data = runtime/'db'
    command = [str(args.mysqld), '--no-defaults', '--datadir='+str(data)]
    subprocess.run(command+['--initialize-insecure'], check=True, capture_output=True, timeout=90)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    out = (runtime/'server.log').open('wb')
    process = subprocess.Popen(command+['--bind-address=127.0.0.1','--port='+str(port), '--mysqlx=OFF',
        '--skip-log-bin','--innodb-buffer-pool-size=64M','--log-error='+str(runtime/'mysql-error.log')],
        stdout=out,stderr=out,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    connection = None
    try:
        deadline = time.monotonic()+45
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError('Isolated MySQL exited; inspect '+str(runtime/'mysql-error.log'))
            try:
                connection = pymysql.connect(host='127.0.0.1',port=port,user='root',password='',connect_timeout=1)
                break
            except pymysql.MySQLError:
                time.sleep(.2)
        if connection is None:
            raise TimeoutError('Isolated MySQL did not start')
        password = secrets.token_urlsafe(24)
        with connection.cursor() as cursor:
            cursor.execute('CREATE DATABASE worldlens CHARACTER SET utf8mb4')
            cursor.execute('CREATE DATABASE worldlens_test CHARACTER SET utf8mb4')
            cursor.execute("CREATE USER 'worldlens'@'localhost' IDENTIFIED BY %s",(password,))
            cursor.execute("GRANT CREATE, SELECT, INSERT, UPDATE, DELETE ON worldlens_test.* TO 'worldlens'@'localhost'")
            # Remove the initialization-only passwordless root before tests.
            cursor.execute("ALTER USER 'root'@'localhost' IDENTIFIED BY %s",(secrets.token_urlsafe(32),))
        environment = dict(os.environ, MYSQL_HOST='127.0.0.1',MYSQL_PORT=str(port),MYSQL_USER='worldlens',
            MYSQL_PASSWORD=password,MYSQL_DATABASE='worldlens',MYSQL_TEST_DATABASE='worldlens_test',
            MYSQL_TEST_USER='worldlens',MYSQL_TEST_PASSWORD=password,ENABLE_DEPTH='false')
        print('Isolated MySQL ready; production database untouched.',flush=True)
        result = subprocess.run([sys.executable,'-m','pytest',*(tests or ['-q'])],cwd=ROOT,env=environment)
        return result.returncode
    finally:
        if connection:
            try:
                with connection.cursor() as cursor:
                    cursor.execute('SHUTDOWN')
            except pymysql.MySQLError:
                pass
            connection.close()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate()
            process.wait(timeout=5)
        out.close()
        print('Isolated MySQL stopped. Ignored test artifacts:',runtime.relative_to(ROOT),flush=True)

if __name__ == '__main__':
    raise SystemExit(main())
