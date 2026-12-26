# Kidney Disease Classification — End-to-End Deep Learning & MLOps Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-VGG16-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![DVC](https://img.shields.io/badge/MLOps-DVC%20%2B%20MLflow-945DD6)](https://dvc.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)


Production-structured **Kidney CT Scan Classification** system built with **TensorFlow (VGG16 transfer learning)**, **DVC** reproducible 5-stage pipelines, **MLflow** experiment tracking, **FastAPI**, **Streamlit**, and **Docker**.

## Overview
Bridges experimental medical imaging models and reproducible production deployment. Every stage—from CT dataset ingestion and VGG16 base-model preparation to callback setup, training, and evaluation—is orchestrated as a deterministic DVC DAG and served through a web inference API.

## System Pipeline
```mermaid
flowchart LR
  A["1. Data Ingestion"] --> B["2. VGG16 Base Model Preparation"]
  B --> C["3. TensorBoard & Checkpoint Callbacks"]
  C --> D["4. Model Training"]
  D --> E["5. Evaluation & MLflow Logging"]
  E --> F["FastAPI Web Inference / Docker"]
```

## Key Features
- **5-Stage Reproducible DVC Pipeline**: Tracks code, configuration parameters, and intermediate model artifacts deterministically.
- **Modular Config & Entity Architecture**: Separates data ingestion, base model preparation, callbacks, training, and evaluation into typed configuration entities.
- **Multi-Interface Serving**: Provides both a FastAPI inference server with an HTML/CSS/JS upload frontend and an alternative Streamlit interface, packaged for Docker deployment.

## Results
Training and evaluation metrics are logged dynamically to **MLflow** and **TensorBoard** during pipeline execution; static evaluation numbers are not committed to the repository.

## Project Structure
```
Kidney-Disease-Classification-DL/
├── dvc.yaml / dvc.lock           # 5-stage reproducible ML pipeline DAG
├── yamlfile/                     # config.yaml & param.yaml (IMAGE_SIZE, LEARNING_RATE, EPOCHS)
├── project/
│   ├── components/               # Data ingestion, base model, callbacks, training, evaluation
│   ├── pipeline/                 # 5-stage pipeline scripts + prediction
│   └── entity/ & configeration/  # Typed frozen dataclass configs
├── app.py                        # FastAPI inference server
├── stm.py                        # Streamlit UI alternative
├── frontend/                     # Web upload interface
├── main.py                       # Training pipeline runner
├── Dockerfile                    # Containerized deployment
└── requirements.txt
```

## Tech Stack
Python · TensorFlow 2.20 (VGG16) · DVC · MLflow · FastAPI · Uvicorn · Streamlit · Docker

## Installation & Usage
```bash
git clone https://github.com/Abdul-Insighht/Kidney-Disease-Classification-DL.git
cd Kidney-Disease-Classification-DL
pip install -r requirements.txt

# Run the reproducible DVC pipeline
dvc repro

# Or train and launch the FastAPI server
python main.py
python app.py
```

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)

## License
Licensed under the **MIT License** ([`LICENSE`](./LICENSE)).
