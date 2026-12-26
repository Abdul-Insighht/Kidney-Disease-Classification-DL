# Kidney Disease Classification — End-to-End Deep Learning & MLOps Pipeline

Production-structured **Kidney CT Scan Classification** system built with **TensorFlow (VGG16 transfer learning)**, **DVC** reproducible 5-stage pipelines (`dvc.yaml`, `dvc.lock`), **MLflow** experiment tracking, **FastAPI** (`app.py`) + custom web frontend (`frontend/`), **Streamlit** (`stm.py`), and **Docker**.

## Overview
Bridges the gap between experimental medical imaging notebooks and reproducible production deployment. Every stage—from CT dataset ingestion to base-model preparation, callback setup, training, and evaluation—is tracked as a deterministic DVC DAG and served via FastAPI.

## Pipeline Architecture (`dvc.yaml`)
```mermaid
flowchart LR
  A["1. Data Ingestion (1_data_ingestion_pipeline.py)"] --> B["2. Prepare VGG16 Base Model (2_prepare_basemodel.py)"]
  B --> C["3. Callbacks & TensorBoard (3_callbacks.py)"]
  C --> D["4. Model Training (4_model_training.py -> model.h5)"]
  D --> E["5. Evaluation & MLflow Logging (5_model_evaluation.py)"]
  E --> F["FastAPI Server (app.py + frontend/) / Docker"]
```

## Key Features
- **5-Stage Reproducible DVC Pipeline (`dvc.yaml`, `dvc.lock`)**: Tracks code, `yamlfile/config.yaml`, `yamlfile/param.yaml`, and intermediate artifacts (`vgg16.h5`, `update_base_mode.h5`, `model.h5`).
- **Modular Config & Entity Architecture (`project/`)**: Clean separation across `components/`, `configeration/`, `entity/`, `pipeline/`, and `utils/`.
- **Web Inference & Containerization**: `app.py` serves `ImagePredictor("artifacts/training/model.h5")` over FastAPI alongside `frontend/index.html` and `Dockerfile`.

## Results
Training and evaluation metrics are logged dynamically to **MLflow** and **TensorBoard** (`artifacts/prepare_callbacks/tensorboard_log_dir`) during `dvc repro` execution; static evaluation numbers are not committed to the repository.

## Project Structure
```
Kidney-Disease-Classification-DL/
├── dvc.yaml / dvc.lock           # 5-stage reproducible ML pipeline DAG
├── yamlfile/                     # config.yaml & param.yaml (IMAGE_SIZE, LEARNING_RATE, EPOCHS)
├── project/
│   ├── components/               # Data ingestion, base model, callbacks, training, evaluation
│   ├── pipeline/                 # 5-stage pipeline scripts + prediction.py
│   ├── entity/ & configeration/  # Typed frozen dataclass configs
├── app.py                        # FastAPI inference server + static frontend
├── stm.py                        # Streamlit UI alternative
├── frontend/                     # HTML/CSS/JS upload interface
├── main.py                       # TrainingPipeline runner
├── Dockerfile                    # Containerized deployment
└── requirements.txt
```

## Tech Stack
Python · TensorFlow 2.20 (VGG16) · DVC · MLflow · FastAPI · Uvicorn · Streamlit · Docker · PyYAML

## Installation & Usage
```bash
git clone https://github.com/Abdul-Insighht/Kidney-Disease-Classification-DL.git
cd Kidney-Disease-Classification-DL
pip install -r requirements.txt

# Run the reproducible DVC pipeline
dvc repro

# Or run training directly and launch FastAPI inference server
python main.py
python app.py
```

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)

## License
Licensed under the **MIT License** ([`LICENSE`](./LICENSE)).
