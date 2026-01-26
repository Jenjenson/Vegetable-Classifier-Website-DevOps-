import base64
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import requests
from flask import (
    Flask,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import asc, desc, or_
from PIL import Image
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "app.db"
db = SQLAlchemy()

TF_BASE_URL = os.getenv(
    "TF_BASE_URL",
    "https://ca2-daaa2b02-2401380-gohjenson.onrender.com/v1/models",
)
APP_USER = os.getenv("APP_USER", "admin")
APP_PASS = os.getenv("APP_PASS", "admin123")
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret")

CLASS_NAMES = [
    "Bean",
    "Bitter_Gourd",
    "Brinjal",
    "Cabbage",
    "Capsicum",
    "Cauliflower and Broccoli",
    "Cucumber and Bottle_Gourd",
    "Potato",
    "Pumpkin",
    "Radish and Carrot",
    "Tomato",
]

MODEL_CONFIG: Dict[str, Tuple[int, int]] = {
    "vgglite": (23, 23),
    "vgg101": (101, 101),
}


def create_app() -> Flask:
    app = Flask(__name__)
    app.secret_key = SECRET_KEY
    app.config["TF_BASE_URL"] = TF_BASE_URL
    app.config["SQLALCHEMY_DATABASE_URI"] = f"sqlite:///{DB_PATH}"
    app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

    DATA_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    db.init_app(app)
    with app.app_context():
        init_db()

    @app.context_processor
    def inject_user():
        return {"logged_in_user": session.get("user")}

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            username = request.form.get("username", "")
            password = request.form.get("password", "")
            if verify_user(username, password):
                session["user"] = username
                return redirect(url_for("predict"))
            return render_template("login.html", error="Invalid credentials")
        return render_template("login.html")

    @app.route("/signup", methods=["GET", "POST"])
    def signup():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            confirm = request.form.get("confirm", "")

            if not username or not password:
                return render_template("signup.html", error="Username and password are required.")
            if password != confirm:
                return render_template("signup.html", error="Passwords do not match.")
            if user_exists(username):
                return render_template("signup.html", error="Username already exists.")

            create_user(username, password)
            return redirect(url_for("login"))

        return render_template("signup.html")

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login"))

    @app.route("/")
    def home():
        total_predictions = History.query.count()
        user_count = User.query.count()
        last_row = History.query.order_by(History.created_at.desc()).first()
        last_prediction_time = last_row.created_at if last_row else "No runs yet"
        return render_template(
            "index.html",
            total_predictions=total_predictions,
            user_count=user_count,
            last_prediction_time=last_prediction_time,
        )

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        if not is_logged_in():
            return redirect(url_for("login"))

        result = None
        if request.method == "POST":
            model_name = request.form.get("model_name", "vgglite")
            expected_label = request.form.get("expected_label", "").strip() or None
            file = request.files.get("image")
            if not file or file.filename == "":
                return render_template(
                    "predict.html",
                    class_names=CLASS_NAMES,
                    models=list(MODEL_CONFIG.keys()),
                    error="Please upload an image.",
                )

            filename = secure_filename(file.filename)
            saved_path = UPLOAD_DIR / f"{datetime.utcnow().timestamp()}_{filename}"
            file.save(saved_path)

            try:
                pred = predict_image(saved_path, model_name)
            except ValueError as exc:
                return render_template(
                    "predict.html",
                    class_names=CLASS_NAMES,
                    models=list(MODEL_CONFIG.keys()),
                    error=str(exc),
                )
            except Exception as exc:
                return render_template(
                    "predict.html",
                    class_names=CLASS_NAMES,
                    models=list(MODEL_CONFIG.keys()),
                    error=f"Prediction failed: {exc}",
                )

            correct = None
            if expected_label:
                correct = int(pred["label"] == expected_label)

            save_history(
                image_name=filename,
                model_name=model_name,
                predicted_label=pred["label"],
                confidence=pred["confidence"],
                expected_label=expected_label,
                correct=correct,
                image_path=str(saved_path),
            )

            result = pred
            result["expected_label"] = expected_label
            result["correct"] = correct
            result["image_preview"] = image_to_base64(saved_path)

        return render_template(
            "predict.html",
            class_names=CLASS_NAMES,
            models=list(MODEL_CONFIG.keys()),
            result=result,
        )

    @app.route("/history")
    def history():
        if not is_logged_in():
            return redirect(url_for("login"))

        q = request.args.get("q", "").strip()
        model_filter = request.args.get("model", "").strip()
        correct_filter = request.args.get("correct", "").strip()
        sort_by = request.args.get("sort", "created_at").strip()
        direction = request.args.get("direction", "").strip()
        if not direction:
            direction = request.args.get("order", "desc").strip()
        rows = fetch_history(
            q=q,
            model=model_filter,
            correct=correct_filter,
            sort=sort_by,
            order=direction,
        )

        return render_template(
            "history.html",
            rows=rows,
            q=q,
            model_filter=model_filter,
            correct_filter=correct_filter,
            sort_by=sort_by,
            direction=direction,
            models=list(MODEL_CONFIG.keys()),
        )

    @app.route("/history/delete/<int:row_id>", methods=["POST"])
    def delete_history(row_id: int):
        if not is_logged_in():
            return redirect(url_for("login"))

        row = db.session.get(History, row_id)
        if not row:
            return redirect(url_for("history"))
        db.session.delete(row)
        db.session.commit()

        return redirect(url_for("history"))

    @app.route("/api/predict", methods=["POST"])
    def api_predict():
        model_name = request.form.get("model_name", "vgglite")
        expected_label = request.form.get("expected_label", "").strip() or None
        file = request.files.get("image")
        if not file or file.filename == "":
            return jsonify({"error": "image is required"}), 400
        if model_name not in MODEL_CONFIG:
            return jsonify({"error": "invalid model"}), 400

        filename = secure_filename(file.filename)
        saved_path = UPLOAD_DIR / f"{datetime.utcnow().timestamp()}_{filename}"
        file.save(saved_path)

        pred = predict_image(saved_path, model_name)
        correct = None
        if expected_label:
            correct = int(pred["label"] == expected_label)

        save_history(
            image_name=filename,
            model_name=model_name,
            predicted_label=pred["label"],
            confidence=pred["confidence"],
            expected_label=expected_label,
            correct=correct,
            image_path=str(saved_path),
        )

        return jsonify(
            {
                "image": filename,
                "model": model_name,
                "predicted_label": pred["label"],
                "confidence": pred["confidence"],
                "expected_label": expected_label,
                "correct": correct,
            }
        )

    @app.route("/api/history", methods=["GET"])
    def api_history():
        q = request.args.get("q", "").strip()
        model_filter = request.args.get("model", "").strip()
        correct_filter = request.args.get("correct", "").strip()
        rows = fetch_history(q=q, model=model_filter, correct=correct_filter)
        return jsonify(rows)

    return app


def is_logged_in() -> bool:
    return bool(session.get("user"))


def init_db() -> None:
    db.create_all()


def save_history(
    image_name: str,
    model_name: str,
    predicted_label: str,
    confidence: float,
    expected_label: str,
    correct: int,
    image_path: str,
) -> None:
    row = History(
        created_at=datetime.utcnow().isoformat(),
        image_name=image_name,
        model_name=model_name,
        predicted_label=predicted_label,
        confidence=float(confidence),
        expected_label=expected_label,
        correct=correct,
        image_path=image_path,
    )
    db.session.add(row)
    db.session.commit()


def fetch_history(
    q: str = "",
    model: str = "",
    correct: str = "",
    sort: str = "created_at",
    order: str = "desc",
):
    query = History.query
    if q:
        like = f"%{q}%"
        query = query.filter(
            or_(
                History.image_name.like(like),
                History.predicted_label.like(like),
            )
        )
    if model:
        query = query.filter(History.model_name == model)
    if correct in ("0", "1"):
        query = query.filter(History.correct == int(correct))

    sort_map = {
        "created_at": History.created_at,
        "image_name": History.image_name,
        "model_name": History.model_name,
        "predicted_label": History.predicted_label,
        "confidence": History.confidence,
        "expected_label": History.expected_label,
        "correct": History.correct,
    }
    sort_col = sort_map.get(sort, History.created_at)
    order_fn = desc if order == "desc" else asc
    rows = query.order_by(order_fn(sort_col)).all()
    return [r.to_dict() for r in rows]


def user_exists(username: str) -> bool:
    return User.query.filter_by(username=username).first() is not None


def create_user(username: str, password: str) -> None:
    hashed = generate_password_hash(password)
    user = User(username=username, password=hashed, created_at=datetime.utcnow().isoformat())
    db.session.add(user)
    db.session.commit()


def verify_user(username: str, password: str) -> bool:
    if username == APP_USER and password == APP_PASS:
        return True
    user = User.query.filter_by(username=username).first()
    if not user:
        return False
    return check_password_hash(user.password, password)


class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(128), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.String(64), nullable=False)


class History(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    created_at = db.Column(db.String(64), nullable=False)
    image_name = db.Column(db.String(255), nullable=False)
    model_name = db.Column(db.String(64), nullable=False)
    predicted_label = db.Column(db.String(128), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    expected_label = db.Column(db.String(128), nullable=True)
    correct = db.Column(db.Integer, nullable=True)
    image_path = db.Column(db.String(512), nullable=True)

    def to_dict(self):
        return {
            "id": self.id,
            "created_at": self.created_at,
            "image_name": self.image_name,
            "model_name": self.model_name,
            "predicted_label": self.predicted_label,
            "confidence": self.confidence,
            "expected_label": self.expected_label,
            "correct": self.correct,
            "image_path": self.image_path,
        }


def load_image_grayscale(path: Path, size: Tuple[int, int]) -> np.ndarray:
    img = Image.open(path).convert("L")
    img = img.resize(size)
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = np.expand_dims(arr, axis=(0, -1))
    return arr


def predict_image(path: Path, model_name: str) -> Dict[str, float]:
    if model_name not in MODEL_CONFIG:
        raise ValueError("Invalid model name.")
    size = MODEL_CONFIG[model_name]

    x = load_image_grayscale(path, size)
    response = requests.post(
        f"{TF_BASE_URL}/{model_name}:predict",
        json={"instances": x.tolist()},
        timeout=30,
    )
    response.raise_for_status()
    preds = np.array(response.json()["predictions"][0])
    idx = int(np.argmax(preds))
    return {"label": CLASS_NAMES[idx], "confidence": float(preds[idx])}


def image_to_base64(path: Path) -> str:
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"
