import pytest

from server.config import Settings
from server.testing import isolated_database


def test_isolated_database_refuses_production_schema(monkeypatch, tmp_path):
    settings = Settings(mysql_database='worldlens', data_dir=tmp_path)
    monkeypatch.setenv('MYSQL_TEST_DATABASE', 'worldlens')
    with pytest.raises(RuntimeError, match='must name a dedicated'):
        with isolated_database(settings):
            pytest.fail('A production database must never be opened by the test fixture')


def test_isolated_database_targets_only_the_preprovisioned_test_schema(
    monkeypatch, tmp_path
):
    import server.testing as testing

    calls = []

    class Cursor:
        def __init__(self):
            self.result = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, query, params=None):
            calls.append((query, params))
            if query.startswith('SELECT DATABASE()'):
                self.result = ('worldlens_test', 1)
            elif query == 'SHOW TABLES':
                self.result = []

        def fetchone(self):
            return self.result

        def fetchall(self):
            return self.result

    class Connection:
        def cursor(self):
            return Cursor()

        def commit(self):
            pass

        def close(self):
            pass

    connect_args = {}
    monkeypatch.setenv('MYSQL_TEST_DATABASE', 'worldlens_test')
    monkeypatch.setattr(
        testing.pymysql,
        'connect',
        lambda **kwargs: connect_args.update(kwargs) or Connection(),
    )
    settings = Settings(mysql_database='worldlens', data_dir=tmp_path)

    with isolated_database(settings):
        assert settings.mysql_database == 'worldlens_test'

    assert connect_args['database'] == 'worldlens_test'
    assert settings.mysql_database == 'worldlens'
    assert any('GET_LOCK' in query for query, _ in calls)
    assert any('RELEASE_LOCK' in query for query, _ in calls)


def test_isolated_database_refuses_unknown_tables(monkeypatch, tmp_path):
    import server.testing as testing

    class Cursor:
        def __init__(self):
            self.result = None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, query, params=None):
            if query.startswith('SELECT DATABASE()'):
                self.result = ('worldlens_test', 1)
            elif query == 'SHOW TABLES':
                self.result = [('student_data',)]

        def fetchone(self):
            return self.result

        def fetchall(self):
            return self.result

    class Connection:
        def cursor(self):
            return Cursor()

        def commit(self):
            pass

        def close(self):
            pass

    monkeypatch.setenv('MYSQL_TEST_DATABASE', 'worldlens_test')
    monkeypatch.setattr(testing.pymysql, 'connect', lambda **kwargs: Connection())
    settings = Settings(mysql_database='worldlens', data_dir=tmp_path)
    with pytest.raises(RuntimeError, match='unexpected tables'):
        with isolated_database(settings):
            pytest.fail('The fixture must refuse an unrecognized schema')
    assert settings.mysql_database == 'worldlens'
