"""Use a pre-provisioned, isolated MySQL database for integration tests."""
from contextlib import contextmanager
import os
import re

import pymysql


_TEST_SCHEMA_PATTERN = re.compile(r'^worldlens_test(?:_[a-z0-9_]+)?$')
_APP_TABLES = frozenset({'frames', 'questions', 'paired_devices'})
_LOCK_NAME = 'worldlens_test_schema'


@contextmanager
def isolated_database(settings):
    schema = os.getenv('MYSQL_TEST_DATABASE', 'worldlens_test').strip()
    if not _TEST_SCHEMA_PATTERN.fullmatch(schema):
        raise RuntimeError(
            'MYSQL_TEST_DATABASE must name a dedicated worldlens_test database; '
            'tests will never fall back to MYSQL_DATABASE.'
        )
    if schema == settings.mysql_database:
        raise RuntimeError('MYSQL_TEST_DATABASE must differ from the application database.')

    original = settings.mysql_database
    original_user, original_password = settings.mysql_user, settings.mysql_password
    test_user = os.getenv('MYSQL_TEST_USER', settings.mysql_user)
    test_password = os.getenv('MYSQL_TEST_PASSWORD', settings.mysql_password)
    try:
        conn = pymysql.connect(
            host=settings.mysql_host,
            port=settings.mysql_port,
            user=test_user,
            password=test_password,
            database=schema,
            charset='utf8mb4',
            connect_timeout=5,
        )
    except pymysql.MySQLError as exc:
        raise RuntimeError(
            f'Cannot connect to isolated test database {schema!r}. Pre-create it and '
            'grant the test account CREATE, SELECT, INSERT, UPDATE, and DELETE on '
            'that database only. Production data is not used as a fallback.'
        ) from exc

    try:
        with conn.cursor() as cursor:
            cursor.execute('SELECT DATABASE(), GET_LOCK(%s, 30)', (_LOCK_NAME,))
            selected_schema, acquired = cursor.fetchone()
            if selected_schema != schema or acquired != 1:
                raise RuntimeError('Could not verify or exclusively lock the test database.')

            cursor.execute('SHOW TABLES')
            existing = {row[0] for row in cursor.fetchall()}
            unexpected = existing - _APP_TABLES
            if unexpected:
                raise RuntimeError(
                    'Refusing to use a test database containing unexpected tables: '
                    + ', '.join(sorted(unexpected))
                )
            for table in existing:
                cursor.execute(f'DELETE FROM `{table}`')
        conn.commit()
        # The app under test must use the least-privilege test account, not the production one.
        settings.mysql_database = schema
        settings.mysql_user = test_user
        settings.mysql_password = test_password
        try:
            yield
        finally:
            with conn.cursor() as cursor:
                cursor.execute('SHOW TABLES')
                existing = {row[0] for row in cursor.fetchall()}
                unexpected = existing - _APP_TABLES
                if unexpected:
                    raise RuntimeError(
                        'Refusing to clean unexpected test database tables: '
                        + ', '.join(sorted(unexpected))
                    )
                for table in existing:
                    cursor.execute(f'DELETE FROM `{table}`')
            conn.commit()
    finally:
        settings.mysql_database = original
        settings.mysql_user, settings.mysql_password = original_user, original_password
        try:
            with conn.cursor() as cursor:
                cursor.execute('SELECT RELEASE_LOCK(%s)', (_LOCK_NAME,))
            conn.commit()
        finally:
            conn.close()
