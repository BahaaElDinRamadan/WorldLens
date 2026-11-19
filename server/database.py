import json
import time
from contextlib import contextmanager
from pathlib import Path

import pymysql


class Database:
    def __init__(self, settings):
        self.options = dict(host=settings.mysql_host, port=settings.mysql_port,
                            user=settings.mysql_user, password=settings.mysql_password,
                            database=settings.mysql_database, charset='utf8mb4',
                            cursorclass=pymysql.cursors.DictCursor, connect_timeout=5)
        with self.connect() as cursor:
            cursor.execute('''CREATE TABLE IF NOT EXISTS frames(
                id VARCHAR(64) PRIMARY KEY, device VARCHAR(64) NOT NULL, ts DOUBLE NOT NULL,
                path TEXT NOT NULL, ocr TEXT NOT NULL, objects JSON NOT NULL,
                quality DOUBLE NOT NULL, brightness DOUBLE NOT NULL, enhanced BOOLEAN NOT NULL,
                text TEXT NOT NULL, embedding JSON, source VARCHAR(32) NOT NULL,
                INDEX frames_device_time(device,ts), INDEX frames_time(ts,id)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin''')
            cursor.execute('''CREATE TABLE IF NOT EXISTS questions(
                id BIGINT PRIMARY KEY AUTO_INCREMENT, device VARCHAR(64) NOT NULL,
                ts DOUBLE NOT NULL, question TEXT NOT NULL, lang VARCHAR(8) NOT NULL,
                mode VARCHAR(16) NOT NULL, answer TEXT NOT NULL, frame_ids JSON NOT NULL,
                engine VARCHAR(255) NOT NULL, latency_ms DOUBLE NOT NULL, uncertain BOOLEAN NOT NULL,
                INDEX questions_device_time(device,ts), INDEX questions_time(ts)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin''')
            # One row per paired phone. Only a SHA-256 of the device token is stored, never the token.
            cursor.execute('''CREATE TABLE IF NOT EXISTS paired_devices(
                device VARCHAR(64) PRIMARY KEY, name VARCHAR(80) NOT NULL,
                token_hash CHAR(64) NOT NULL, platform VARCHAR(32) NOT NULL,
                created DOUBLE NOT NULL, last_seen DOUBLE NOT NULL,
                UNIQUE KEY paired_devices_token(token_hash)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin''')

    @contextmanager
    def connect(self):
        with pymysql.connect(**self.options) as connection:
            with connection.cursor() as cursor:
                yield cursor
            connection.commit()

    def insert_frame(self, frame):
        keys = ['id','device','ts','path','ocr','objects','quality','brightness','enhanced','text','embedding','source']
        values = [json.dumps(frame[k], ensure_ascii=False) if k in ('objects','embedding') else frame[k] for k in keys]
        with self.connect() as con:
            con.execute(f"INSERT INTO frames({','.join(keys)}) VALUES({','.join('%s' for _ in keys)})", values)

    def enrich_ocr(self, frame_id, ocr, text, embedding):
        with self.connect() as con:
            con.execute('UPDATE frames SET ocr=%s,text=%s,embedding=%s WHERE id=%s',
                        (ocr,text,json.dumps(embedding),frame_id))

    @staticmethod
    def decode(row):
        d = dict(row)
        for key in ('objects','embedding','frame_ids'):
            if key in d:
                d[key] = json.loads(d[key])
        return d

    def frames(self, device, since=0, until=None, limit=500, *, camera_only=False):
        sql = 'SELECT * FROM frames WHERE device=%s AND ts BETWEEN %s AND %s'
        params = [device, since, time.time() if until is None else until]
        if camera_only:
            sql += " AND source='camera'"
        sql += ' ORDER BY ts DESC,id DESC'
        if limit is not None:
            sql += ' LIMIT %s'
            params.append(limit)
        with self.connect() as cursor:
            cursor.execute(sql, params)
            return [self.decode(row) for row in cursor.fetchall()]

    def last_detection(self, device, label, since, until):
        with self.connect() as cursor:
            cursor.execute("""SELECT * FROM frames WHERE device=%s AND ts BETWEEN %s AND %s
                AND source='camera' AND JSON_CONTAINS(objects,JSON_OBJECT('label',%s))
                ORDER BY ts DESC,id DESC LIMIT 1""", (device, since, until, label))
            row = cursor.fetchone()
            return self.decode(row) if row else None

    def frame(self, frame_id):
        with self.connect() as con:
            con.execute('SELECT * FROM frames WHERE id=%s', (frame_id,))
            row = con.fetchone()
            return self.decode(row) if row else None

    def devices(self):
        with self.connect() as con:
            con.execute('SELECT device,COUNT(*) AS frames,MAX(ts) AS last_frame FROM frames GROUP BY device')
            return con.fetchall()

    def log_question(self, device, question, lang, mode, result):
        with self.connect() as con:
            con.execute('INSERT INTO questions(device,ts,question,lang,mode,answer,frame_ids,engine,latency_ms,uncertain) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)',
                (device,time.time(),question,lang,mode,result['text'],json.dumps(result['frame_ids']),result['engine'],result['latency_ms'],result['uncertain']))

    def questions(self, device, limit=50):
        with self.connect() as con:
            con.execute('SELECT * FROM questions WHERE device=%s ORDER BY ts DESC LIMIT %s', (device,limit))
            return [self.decode(r) for r in con.fetchall()]

    def purge(self, minutes, max_frames):
        cutoff = time.time() - minutes * 60
        with self.connect() as con:
            con.execute('SELECT id,path FROM frames ORDER BY ts DESC,id DESC LIMIT 18446744073709551615 OFFSET %s FOR UPDATE', (max_frames,))
            old = {r['id']: r for r in con.fetchall()}
            con.execute('SELECT id,path FROM frames WHERE ts<%s FOR UPDATE', (cutoff,))
            old.update((r['id'], r) for r in con.fetchall())
            old = list(old.values())
            con.executemany('DELETE FROM frames WHERE id=%s', [(r['id'],) for r in old])
            con.execute('DELETE FROM questions WHERE ts<%s', (cutoff,))
        for row in old:
            Path(row['path']).unlink(missing_ok=True)
        return len(old)

    # Paired devices -----------------------------------------------------------------
    def save_device(self, device, name, token_hash, platform):
        now = time.time()
        with self.connect() as con:
            con.execute('''INSERT INTO paired_devices(device,name,token_hash,platform,created,last_seen)
                VALUES(%s,%s,%s,%s,%s,%s) ON DUPLICATE KEY UPDATE
                name=VALUES(name), token_hash=VALUES(token_hash), platform=VALUES(platform), last_seen=VALUES(last_seen)''',
                (device, name, token_hash, platform, now, now))

    def device_by_token(self, token_hash):
        with self.connect() as con:
            con.execute('SELECT device FROM paired_devices WHERE token_hash=%s', (token_hash,))
            row = con.fetchone()
            return row['device'] if row else None

    def paired_devices(self):
        with self.connect() as con:
            con.execute('SELECT device,name,platform,created,last_seen FROM paired_devices ORDER BY name,device')
            return con.fetchall()

    def rename_device(self, device, name):
        with self.connect() as con:
            con.execute('UPDATE paired_devices SET name=%s WHERE device=%s', (name, device))
            return con.rowcount > 0

    def touch_device(self, device, ts):
        with self.connect() as con:
            con.execute('UPDATE paired_devices SET last_seen=%s WHERE device=%s', (ts, device))

    def remove_device(self, device):
        with self.connect() as con:
            con.execute('DELETE FROM paired_devices WHERE device=%s', (device,))
            return con.rowcount > 0

    def last_question(self, device):
        with self.connect() as con:
            con.execute('SELECT ts,question,answer,lang FROM questions WHERE device=%s ORDER BY ts DESC LIMIT 1', (device,))
            return con.fetchone()

    def clear_device(self, device):
        with self.connect() as con:
            con.execute('SELECT path FROM frames WHERE device=%s FOR UPDATE',(device,))
            paths = con.fetchall()
            con.execute('DELETE FROM frames WHERE device=%s',(device,))
            con.execute('DELETE FROM questions WHERE device=%s',(device,))
        for row in paths:
            Path(row['path']).unlink(missing_ok=True)
