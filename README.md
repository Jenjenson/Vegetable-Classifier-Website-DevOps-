# CA2 DAAA2B02 P2401380 Goh Jenson

Model serving and web app setup for CA2 (two CNN models served with TensorFlow Serving + Flask web UI).

## Requirements
- Docker Desktop
- Python environment with TensorFlow, NumPy, PIL, requests

## Web App (Flask)
Run locally:
```powershell
$env:TF_BASE_URL="https://ca2-daaa2b02-2401380-gohjenson.onrender.com/v1/models"
python -m application
```
Then open `http://localhost:5000` (landing page) and login (default `admin / admin123`).

Virtual environment (optional, PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

or (Using Bash)
```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
```

Deactivate:
```powershell
deactivate
```

Environment variables:
- `TF_BASE_URL` (model server base URL)
- `APP_USER`, `APP_PASS` (login)
- `SECRET_KEY` (session secret)

Folder layout:
```
application/
  __init__.py
  __main__.py
  routes.py
  templates/
  static/
tests/
Wireframes/
notebooks/
Dockerfile
Dockerfile.serving
models.config
pytest.ini
```

Tests:
```powershell
pytest -q
pytest -m api
pytest -vv -m api
```

## Export SavedModel (required for TF Serving)
Run `notebooks/load_model.ipynb` top to bottom. This exports:
- `notebooks/models/vgglite/1/`
- `notebooks/models/vgg101/1/`

## Start TensorFlow Serving (local)
Run in PowerShell from the repo root:
```powershell
docker rm -f veg-serving
docker run -d --name veg-serving -p 8501:8501 -v "${PWD}/notebooks/models:/models" -v "${PWD}/models.config:/models.config" tensorflow/serving --model_config_file=/models.config
```

## Check status
Open in browser:
- `http://localhost:8501/v1/models/vgglite`
- `http://localhost:8501/v1/models/vgg101`

## Inference notebook (like digit_inference)
Open `notebooks/inference.ipynb`:
1) Set `tf_base_url` to local or your Render URL.
2) Update `image_path` to a test image.
3) Run the cells to POST to TF Serving.

## Troubleshooting
- If you see `... /models/vgglite not found`, the SavedModel folders were not exported.
  Re-run the export cell in `notebooks/load_model.ipynb`.
- If you mounted the wrong folder, use `${PWD}/notebooks/models` (not `${PWD}/models`).
