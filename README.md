# Kidney Disease Classification — End-to-End Deep Learning & MLOps

Production-structured medical imaging pipeline for kidney disease classification built with **TensorFlow**, **DVC** data/pipeline versioning, **MLflow** experiment tracking, **FastAPI**, and **Docker**.

## Uniqueness & Engineering Highlights
- **Reproducible MLOps Pipeline**: Uses `dvc.yaml` and `dvc.lock` to version datasets, preprocessing, training, and evaluation stages deterministically.
- **Experiment Tracking & Serving**: Logs metrics and artifacts via `MLflow`, and exposes inference through `FastAPI` (`app.py`) and a containerized `Dockerfile` alongside `stm.py`.

## Quick Start
```bash
git clone https://github.com/Abdul-Insighht/Kidney-Disease-Classification-DL.git
cd Kidney-Disease-Classification-DL
pip install -r requirements.txt
dvc repro
python app.py
```

## Author
**Hafiz Abdul Rehman** — [GitHub](https://github.com/Abdul-Insighht) · [LinkedIn](https://www.linkedin.com/in/hafiz-abdul-rehman-9990ab329/)
