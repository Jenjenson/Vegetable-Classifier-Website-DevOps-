# CA2 DAAA2B02 P2401380 Goh Jenson

Model serving setup for CA2 Part A (two CNN models served with TensorFlow Serving).

## Requirements
- Docker Desktop
- Python environment with TensorFlow, NumPy, PIL, requests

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
