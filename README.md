<div align="center">

# 🫁 Pneumonia Detection API

**A compact CNN (TinyVGG) trained in PyTorch that classifies chest X-rays as NORMAL or PNEUMONIA, served through a Flask REST API.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)
![REST API](https://img.shields.io/badge/REST-API-0A7EA4)

</div>

---

> ⚠️ **Educational project.** This model is not a medical device and must not be used for diagnosis.

## Overview

The project takes a convolutional neural network from training to an HTTP endpoint that other applications can call:

1. **Model**: a TinyVGG-style CNN with two convolutional blocks (Conv → ReLU → Conv → ReLU → MaxPool) and a linear classifier, defined in `model.py`.
2. **Weights**: the trained model is saved as `tinyvgg.pth`.
3. **Serving**: `app.py` loads the model on the GPU if one is available, otherwise on the CPU, and serves predictions over a REST API.

## Features

- 🖼️ Accepts X-ray images either as **file uploads** or as **base64 JSON**, so it's easy to call from web and mobile apps.
- 📊 Returns the predicted class, the confidence and the **probability for every class**.
- ⚙️ Reads the model's configuration from the checkpoint when it is stored there.
- 🩺 A **health check** endpoint for monitoring and deployment.

## API

| Method | Endpoint | Body | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | – | Service and model status |
| `POST` | `/predict` | `multipart/form-data`, field `image` | Classify an uploaded image |
| `POST` | `/predict_base64` | `{"image": "<base64>"}` | Classify a base64-encoded image |

```bash
curl -F "image=@chest_xray.jpeg" http://localhost:5000/predict
```

```json
{
  "predicted_class": "PNEUMONIA",
  "class_index": 1,
  "confidence": 0.93,
  "all_probabilities": { "NORMAL": 0.07, "PNEUMONIA": 0.93 }
}
```

## Getting started

```bash
git clone https://github.com/parsaestakhry/PNDS-AI-API.git
cd PNDS-AI-API
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py        # serves on http://localhost:5000
```

## How it works

| Step | Detail |
| --- | --- |
| Pre-processing | Resize to 64 × 64, convert to a tensor (same as in training) |
| Architecture | TinyVGG: 2 × (Conv 3×3 → ReLU → Conv 3×3 → ReLU → MaxPool 2×2) → Flatten → Linear |
| Output | Softmax over `NORMAL` and `PNEUMONIA` |

## Project structure

```
PNDS-AI-API/
├── app.py            # Flask API: /health, /predict, /predict_base64
├── model.py          # TinyVGG model definition
├── tinyvgg.pth       # Trained weights
└── requirements.txt
```

## Author

**Parsa Estakhri**: M.Sc. Embedded Systems Engineering, University of Freiburg
[GitHub](https://github.com/parsaestakhry) · [LinkedIn](https://www.linkedin.com/in/parsa-estakhri)
