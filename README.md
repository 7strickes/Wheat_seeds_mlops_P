# Wheat-Seeds Classification — End-to-End MLOps Pipeline

An end-to-end Deep Learning & MLOps project built on the **Wheat-Seeds** dataset (UCI / Kaggle: `jmcaro/wheat-seedsuci`), featuring data preparation, exploratory visualization, TensorFlow/Keras modeling, MLflow experiment tracking, and cloud deployment via Streamlit.

## Project Structure

```text
├── app.py                      # Streamlit web app for live model inference
├── requirements.txt            # Python dependencies
├── data/                       # Dataset directory (auto-downloads if missing)
├── models/                     # Saved Keras model, StandardScaler, and metrics
├── notebooks/
│   └── wheat_seeds_mlops.ipynb # Full interactive Jupyter Notebook
├── reports/figures/            # EDA, training curves, and confusion matrix plots
└── src/
    └── train.py                # End-to-end training + MLflow tracking script
```

## Quick Start (Local)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the training pipeline and log to MLflow:**
   ```bash
   python src/train.py
   ```
   *(Optional)* Place `seeds.csv` downloaded from Kaggle in `data/seeds.csv` before running; otherwise `src/train.py` automatically fetches the official UCI Wheat-Seeds dataset.

3. **View MLflow experiment tracking:**
   ```bash
   mlflow ui
   ```
   Open `http://127.0.0.1:5000` in your browser.

4. **Run the web app locally:**
   ```bash
   streamlit run app.py
   ```

## Cloud Deployment (Streamlit Community Cloud)

1. Run `python src/train.py` locally so `models/wheat_seeds_model.keras`, `models/scaler.pkl`, `models/metrics.json`, and `reports/figures/*.png` are generated.
2. Push the entire repository (including `models/` and `reports/figures/`) to GitHub.
3. Go to [share.streamlit.io](https://share.streamlit.io), connect your GitHub repository, set the main file path to `app.py`, and click **Deploy**.
4. Share the generated public URL for live predictions.

## GitHub repository link:
[GitHub repository](https://github.com/7strickes/Wheat_seeds_mlops_P.git)

## Deployed model URl:
[Live Wheat-Seeds App](https://wheatseedsmlopsp-ce9y9dhfnidwwgxxupthar.streamlit.app/)
