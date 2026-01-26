import io

import pytest
import uuid
from PIL import Image


def make_png_bytes() -> io.BytesIO:
    img = Image.new("L", (10, 10), color=128)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


@pytest.mark.api
@pytest.mark.validation
def test_api_predict_missing_file(client):
    resp = client.post("/api/predict", data={"model_name": "vgglite"})
    assert resp.status_code == 400


@pytest.mark.api
@pytest.mark.validation
def test_api_predict_invalid_model(client):
    data = {"model_name": "invalid"}
    resp = client.post("/api/predict", data=data)
    assert resp.status_code == 400


@pytest.mark.api
@pytest.mark.validation
@pytest.mark.parametrize("model_name", ["vgglite", "vgg101"])
def test_api_predict_confidence_range(client, model_name):
    buf = make_png_bytes()
    data = {
        "model_name": model_name,
        "image": (buf, "test.png"),
    }
    resp = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert 0.0 <= payload["confidence"] <= 1.0


@pytest.mark.api
@pytest.mark.consistency
@pytest.mark.parametrize("model_name", ["vgglite", "vgg101"])
def test_api_predict_consistency(client, model_name):
    buf1 = make_png_bytes()
    data1 = {"model_name": model_name, "image": (buf1, "test.png")}

    buf2 = make_png_bytes()
    data2 = {"model_name": model_name, "image": (buf2, "test.png")}

    resp1 = client.post("/api/predict", data=data1, content_type="multipart/form-data")
    resp2 = client.post("/api/predict", data=data2, content_type="multipart/form-data")
    assert resp1.status_code == 200
    assert resp2.status_code == 200
    assert resp1.get_json()["predicted_label"] == resp2.get_json()["predicted_label"]


@pytest.mark.api
def test_api_history_returns_list(client):
    resp = client.get("/api/history")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert isinstance(payload, list)


@pytest.mark.api
@pytest.mark.validation
def test_api_predict_expected_label_sets_correct(client):
    buf = make_png_bytes()
    data = {
        "model_name": "vgglite",
        "expected_label": "Bitter_Gourd",
        "image": (buf, "test.png"),
    }
    resp = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["expected_label"] == "Bitter_Gourd"
    assert payload["correct"] == 1


@pytest.mark.auth
def test_predict_requires_login(client):
    resp = client.get("/predict")
    assert resp.status_code == 302
    assert "/login" in resp.headers.get("Location", "")


@pytest.mark.auth
def test_history_requires_login(client):
    resp = client.get("/history")
    assert resp.status_code == 302
    assert "/login" in resp.headers.get("Location", "")


@pytest.mark.auth
@pytest.mark.parametrize(
    "username,password,expected_status,expected_location,expected_message",
    [
        ("admin", "admin123", 302, "/predict", None),
        ("admin", "wrong", 200, None, b"Invalid credentials"),
    ],
)
def test_login_cases(client, username, password, expected_status, expected_location, expected_message):
    resp = client.post("/login", data={"username": username, "password": password})
    assert resp.status_code == expected_status
    if expected_location:
        assert expected_location in resp.headers.get("Location", "")
    if expected_message:
        assert expected_message in resp.data


@pytest.mark.auth
@pytest.mark.validation
def test_signup_requires_fields(client):
    resp = client.post("/signup", data={"username": "", "password": "", "confirm": ""})
    assert resp.status_code == 200
    assert b"Username and password are required." in resp.data


@pytest.mark.auth
@pytest.mark.validation
def test_signup_password_mismatch(client):
    resp = client.post(
        "/signup",
        data={"username": "user1", "password": "pass1", "confirm": "pass2"},
    )
    assert resp.status_code == 200
    assert b"Passwords do not match." in resp.data


@pytest.mark.auth
@pytest.mark.validation
def test_signup_duplicate_username(client):
    username = f"dupuser_{uuid.uuid4().hex}"
    resp1 = client.post(
        "/signup",
        data={"username": username, "password": "pass", "confirm": "pass"},
    )
    assert resp1.status_code == 302
    resp2 = client.post(
        "/signup",
        data={"username": username, "password": "pass", "confirm": "pass"},
    )
    assert resp2.status_code == 200
    assert b"Username already exists." in resp2.data


@pytest.mark.validation
def test_predict_post_requires_image(client):
    with client.session_transaction() as sess:
        sess["user"] = "admin"
    resp = client.post("/predict", data={"model_name": "vgglite"})
    assert resp.status_code == 200
    assert b"Please upload an image." in resp.data


@pytest.mark.api
@pytest.mark.filter
def test_api_history_model_filter(client):
    buf1 = make_png_bytes()
    resp1 = client.post(
        "/api/predict",
        data={"model_name": "vgglite", "image": (buf1, "a.png")},
        content_type="multipart/form-data",
    )
    assert resp1.status_code == 200

    buf2 = make_png_bytes()
    resp2 = client.post(
        "/api/predict",
        data={"model_name": "vgg101", "image": (buf2, "b.png")},
        content_type="multipart/form-data",
    )
    assert resp2.status_code == 200

    resp = client.get("/api/history?model=vgglite")
    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload
    assert all(row["model_name"] == "vgglite" for row in payload)


@pytest.mark.auth
def test_logout_clears_session(client):
    with client.session_transaction() as sess:
        sess["user"] = "admin"
    resp = client.get("/logout")
    assert resp.status_code == 302
    assert "/login" in resp.headers.get("Location", "")
    with client.session_transaction() as sess:
        assert sess.get("user") is None


@pytest.mark.api
@pytest.mark.validation
@pytest.mark.filter
def test_api_history_correct_filter(client):
    buf_yes = make_png_bytes()
    resp_yes = client.post(
        "/api/predict",
        data={"model_name": "vgglite", "expected_label": "Bitter_Gourd", "image": (buf_yes, "yes.png")},
        content_type="multipart/form-data",
    )
    assert resp_yes.status_code == 200

    buf_no = make_png_bytes()
    resp_no = client.post(
        "/api/predict",
        data={"model_name": "vgglite", "expected_label": "Bean", "image": (buf_no, "no.png")},
        content_type="multipart/form-data",
    )
    assert resp_no.status_code == 200

    resp_correct = client.get("/api/history?correct=1")
    assert resp_correct.status_code == 200
    payload_correct = resp_correct.get_json()
    assert payload_correct
    assert all(row["correct"] == 1 for row in payload_correct)

    resp_incorrect = client.get("/api/history?correct=0")
    assert resp_incorrect.status_code == 200
    payload_incorrect = resp_incorrect.get_json()
    assert payload_incorrect
    assert all(row["correct"] == 0 for row in payload_incorrect)


@pytest.mark.auth
def test_history_delete_removes_row(client):
    buf = make_png_bytes()
    resp = client.post(
        "/api/predict",
        data={"model_name": "vgglite", "image": (buf, "delete.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200

    history = client.get("/api/history").get_json()
    assert history
    row_id = history[0]["id"]

    with client.session_transaction() as sess:
        sess["user"] = "admin"
    del_resp = client.post(f"/history/delete/{row_id}")
    assert del_resp.status_code == 302

    history_after = client.get("/api/history").get_json()
    assert all(row["id"] != row_id for row in history_after)


@pytest.mark.api
@pytest.mark.filter
def test_api_history_search_filter(client):
    buf = make_png_bytes()
    resp = client.post(
        "/api/predict",
        data={"model_name": "vgglite", "image": (buf, "searchmatch.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200

    resp_search = client.get("/api/history?q=searchmatch")
    assert resp_search.status_code == 200
    payload = resp_search.get_json()
    assert payload
    assert any("searchmatch" in row["image_name"] for row in payload)


@pytest.mark.auth
def test_signup_success_allows_login(client):
    resp = client.post(
        "/signup",
        data={"username": "newuser", "password": "pass123", "confirm": "pass123"},
    )
    assert resp.status_code == 302

    login_resp = client.post(
        "/login",
        data={"username": "newuser", "password": "pass123"},
    )
    assert login_resp.status_code == 302
    assert "/predict" in login_resp.headers.get("Location", "")
