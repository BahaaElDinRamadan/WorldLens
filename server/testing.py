"""Disposable MySQL schemas for integration tests and the browser test server."""
from contextlib import contextmanager
import uuid

import pymysql


@contextmanager
def isolated_database(settings):
    schema = 'wltest_' + uuid.uuid4().hex
    original = settings.mysql_database
    with pymysql.connect(host=settings.mysql_host, port=settings.mysql_port,
                         user=settings.mysql_user, password=settings.mysql_password) as conn:
        with conn.cursor() as cursor:
            cursor.execute(f'CREATE DATABASE `{schema}` CHARACTER SET utf8mb4')
            settings.mysql_database = schema
            try:
                yield
            finally:
                settings.mysql_database = original
                cursor.execute(f'DROP DATABASE `{schema}`')
