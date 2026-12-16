"""
End-to-End MLOps Training Pipeline for Wheat-Seeds Classification
Dataset: Wheat-Seeds (UCI / Kaggle: jmcaro/wheat-seedsuci)
Framework: TensorFlow / Keras, MLflow
"""

import json
import urllib.request
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.tensorflow
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "seeds.csv"
MODELS_DIR = ROOT_DIR / "models"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    "Area",
    "Perimeter",
    "Compactness",
    "Length_of_kernel",
    "Width_of_kernel",
    "Asymmetry_coefficient",
    "Length_of_kernel_groove",
]
CLASS_NAMES = {0: "Kama", 1: "Rosa", 2: "Canadian"}


def load_data() -> pd.DataFrame:
    """Load Wheat-Seeds dataset from local CSV or fallback to UCI repository."""
    if DATA_PATH.exists():
        print(f"Loading dataset from {DATA_PATH}...")
        df = pd.read_csv(DATA_PATH)
        if df.shape[1] == 8:
            df.columns = FEATURE_COLUMNS + ["Type"]
        return df

    print("Local data/seeds.csv not found. Downloading from UCI ML Repository...")
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    uci_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00236/seeds_dataset.txt"
    raw_txt = DATA_PATH.parent / "seeds_dataset.txt"
    urllib.request.urlretrieve(uci_url, raw_txt)
    df = pd.read_csv(raw_txt, sep=r"\s+", header=None, names=FEATURE_COLUMNS + ["Type"])
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved dataset to {DATA_PATH}")
    return df


def generate_eda_plots(df: pd.DataFrame) -> None:
    """Generate and save Exploratory Data Analysis (EDA) visualizations."""
    sns.set_theme(style="whitegrid")

    # 1. Class distribution
    plt.figure(figsize=(6, 4))
    plot_df = df.copy()
    plot_df["Variety"] = (plot_df["Type"] - 1).map(CLASS_NAMES)
    ax = sns.countplot(data=plot_df, x="Variety", palette="viridis")
    ax.set_title("Wheat-Seeds Class Distribution")
    ax.set_xlabel("Wheat Variety")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # 2. Correlation heatmap
    plt.figure(figsize=(8, 6))
    corr = df[FEATURE_COLUMNS].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    # 3. Feature boxplots by class
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    axes = axes.flatten()
    for idx, col in enumerate(FEATURE_COLUMNS):
        sns.boxplot(data=plot_df, x="Variety", y=col, ax=axes[idx], palette="Set2")
        axes[idx].set_title(col.replace("_", " "))
        axes[idx].set_xlabel("")
    axes[-1].axis("off")
    plt.suptitle("Feature Distributions by Wheat Variety", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_boxplots.png", dpi=150)
    plt.close()


def build_model(input_dim: int, hidden_units: int, dropout_rate: float, learning_rate: float) -> keras.Model:
    """Build and compile a TensorFlow/Keras MLP classifier."""
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(hidden_units, activation="relu"),
            layers.Dropout(dropout_rate),
            layers.Dense(hidden_units // 2, activation="relu"),
            layers.Dropout(dropout_rate / 2),
            layers.Dense(3, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_training_plots(history: keras.callbacks.History, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """Save training curves and confusion matrix."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(history.history["accuracy"], label="Train Accuracy")
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
    ax1.set_title("Model Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(history.history["loss"], label="Train Loss")
    ax2.plot(history.history["val_loss"], label="Val Loss")
    ax2.set_title("Model Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "training_history.png", dpi=150)
    plt.close()

    cm = confusion_matrix(y_true, y_pred)
    labels = [CLASS_NAMES[i] for i in range(3)]
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Test Set Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close()


def main() -> None:
    epochs = 80
    batch_size = 16
    learning_rate = 0.005
    hidden_units = 32
    dropout_rate = 0.2
    test_size = 0.2

    df = load_data()
    print(f"Dataset shape: {df.shape}")
    print("Missing values:\n", df.isnull().sum())

    generate_eda_plots(df)

    X = df[FEATURE_COLUMNS].values
    y = df["Type"].values - 1

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

    mlflow.set_experiment("Wheat_Seeds_Classification")

    with mlflow.start_run(run_name="keras_mlp_baseline"):
        mlflow.log_params(
            {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "hidden_units": hidden_units,
                "dropout_rate": dropout_rate,
                "test_size": test_size,
                "optimizer": "Adam",
            }
        )

        model = build_model(
            input_dim=X_train_scaled.shape[1],
            hidden_units=hidden_units,
            dropout_rate=dropout_rate,
            learning_rate=learning_rate,
        )

        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        )

        history = model.fit(
            X_train_scaled,
            y_train,
            validation_split=0.2,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=1,
        )

        test_loss, test_acc = model.evaluate(X_test_scaled, y_test, verbose=0)
        y_pred_probs = model.predict(X_test_scaled, verbose=0)
        y_pred = np.argmax(y_pred_probs, axis=1)

        print(f"\nTest Accuracy: {test_acc:.4f} | Test Loss: {test_loss:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=[CLASS_NAMES[i] for i in range(3)]))

        save_training_plots(history, y_test, y_pred)

        mlflow.log_metrics(
            {
                "final_train_accuracy": float(history.history["accuracy"][-1]),
                "final_val_accuracy": float(history.history["val_accuracy"][-1]),
                "test_accuracy": float(test_acc),
                "test_loss": float(test_loss),
                "accuracy_score": float(accuracy_score(y_test, y_pred)),
            }
        )

        for fig_file in FIGURES_DIR.glob("*.png"):
            mlflow.log_artifact(str(fig_file), artifact_path="figures")

        model_path = MODELS_DIR / "wheat_seeds_model.keras"
        model.save(model_path)
        mlflow.tensorflow.log_model(model, artifact_path="model")

        with open(MODELS_DIR / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "test_accuracy": round(float(test_acc), 4),
                    "test_loss": round(float(test_loss), 4),
                    "epochs_trained": len(history.history["loss"]),
                },
                f,
                indent=2,
            )

        print(f"\nSaved model to {model_path}")
        print("MLflow run logged successfully. Run `mlflow ui` to inspect.")


if __name__ == "__main__":
    main()
