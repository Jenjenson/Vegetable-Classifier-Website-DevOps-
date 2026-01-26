import sys
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import application.routes as routes
from application import create_app


@pytest.fixture()
def client(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    upload_dir = data_dir / "uploads"
    db_path = data_dir / "app.db"
    monkeypatch.setattr(routes, "DATA_DIR", data_dir)
    monkeypatch.setattr(routes, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(routes, "DB_PATH", db_path)

    app = create_app()
    app.config.update(TESTING=True)

    def fake_post(*args, **kwargs):
        class FakeResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {"predictions": [[0.0, 1.0] + [0.0] * 9]}

        return FakeResponse()

    monkeypatch.setattr("application.routes.requests.post", fake_post)
    return app.test_client()
