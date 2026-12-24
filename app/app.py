
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(
    0, str(PROJECT_ROOT / "cnn_integration" / "src")
)

from predict import load_model, predict_heartbeat


CLASS_NAMES = ["N", "S", "V", "F", "Q"]

st.set_page_config(
    page_title="ECG Arrhythmia Detection",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Heart Arrhythmia Detection")
st.subheader("ECG Signal Analysis Using 1D CNN")

st.info(
    "Academic research prototype. "
    "This application is not intended for clinical diagnosis."
)


@st.cache_data
def load_validation_data():
    data_path = (
        PROJECT_ROOT
        / "data"
        / "validation"
        / "waveform_validation.npz"
    )

    data = np.load(data_path)

    return data["X"], data["y"]


@st.cache_resource
def get_model():
    return load_model()

@st.cache_data
def calculate_validation_metrics():

    X, y = load_validation_data()
    model, device = get_model()

    model.eval()

    predictions = []

    with torch.no_grad():

        for start in range(0, len(X), 512):

            end = min(start + 512, len(X))

            waveform = torch.tensor(
                X[start:end, :252],
                dtype=torch.float32
            ).unsqueeze(1).to(device)

            rr_features = torch.tensor(
                X[start:end, 252:254],
                dtype=torch.float32
            ).to(device)

            outputs = model(waveform, rr_features)

            predicted_indices = torch.argmax(
                outputs, dim=1
            ).cpu().numpy()

            predictions.extend(
                [CLASS_NAMES[i] for i in predicted_indices]
            )

    actual = [str(label) for label in y]

    accuracy = accuracy_score(actual, predictions)

    macro_f1 = f1_score(
        actual,
        predictions,
        labels=CLASS_NAMES,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        actual,
        predictions,
        labels=CLASS_NAMES,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    matrix = confusion_matrix(
        actual,
        predictions,
        labels=CLASS_NAMES
    )

    return accuracy, macro_f1, report, matrix

try:
    X, y = load_validation_data()
    model, device = get_model()

    st.success("CNN model and validation dataset loaded.")
    
    st.header("Model Performance Dashboard")

    accuracy, macro_f1, report, matrix = (
        calculate_validation_metrics()
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Validation Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    col2.metric(
        "Validation Macro F1",
        f"{macro_f1:.4f}"
    )

    st.subheader("Classification Report")

    report_df = pd.DataFrame(report).T

    st.dataframe(
        report_df.loc[CLASS_NAMES, ["precision", "recall", "f1-score", "support"]],
        width="stretch"
    )

    st.subheader("Confusion Matrix")

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )

    st.write("Rows = Actual classes | Columns = Predicted classes")

    st.dataframe(
        matrix_df,
        width="stretch"
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_yticks(range(len(CLASS_NAMES)))

    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title("CNN Confusion Matrix")

    for i in range(len(CLASS_NAMES)):
        for j in range(len(CLASS_NAMES)):
            ax.text(
                j, i, matrix[i, j],
                ha="center",
                va="center"
            )

    fig.colorbar(image, ax=ax)
    st.pyplot(fig)
    plt.close(fig)


    st.write("### Select a heartbeat")

    sample_index = st.number_input(
        "Heartbeat index",
        min_value=0,
        max_value=len(X) - 1,
        value=0,
        step=1
    )

    waveform = X[sample_index, :252]
    rr_features = X[sample_index, 252:254]
    actual_class = str(y[sample_index])

    st.write("### ECG waveform")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(waveform)
    ax.set_title("ECG Heartbeat Signal")
    ax.set_xlabel("Sample Number")
    ax.set_ylabel("Amplitude")
    ax.grid(True)

    st.pyplot(fig)
    plt.close(fig)

    st.header("Dataset Analysis")

    # Load training labels
    train_path = (
        PROJECT_ROOT
            / "data"
            / "train"
            / "waveform_train.npz"
    )

    train_data = np.load(train_path)
    train_labels = train_data["y"]

    # Count samples in each class
    distribution_df = pd.DataFrame({
        "Training": pd.Series(train_labels).value_counts(),
        "Validation": pd.Series(y).value_counts()
    })

    distribution_df = (
        distribution_df
        .reindex(CLASS_NAMES)
        .fillna(0)
        .astype(int)
    )

    st.subheader("Heartbeat Class Distribution")

    st.bar_chart(distribution_df)

    st.write("### Class Distribution Details")

    st.dataframe(
        distribution_df,
        width="stretch"
    )  
    st.subheader("Class Distribution Percentage")

    percentage_df = (
        distribution_df
        .div(distribution_df.sum(axis=0), axis=1)
        * 100
    )

    st.dataframe(
        percentage_df.round(2),
        width="stretch"
    ) 

    st.divider()

    st.header("About the Project")

    st.write("""
    ### Heart Arrhythmia Detection from ECG Signals Using 1D CNN

    This project uses a One-Dimensional Convolutional Neural
    Network (1D CNN) to classify ECG heartbeat signals into
    five AAMI categories.

    **Dataset:** MIT-BIH Arrhythmia Database

    **Sampling Frequency:** 360 Hz

    **Heartbeat Input:**
    - 252 ECG waveform samples
    - 2 RR interval features

    **Classification Categories:**
    - N: Normal
    - S: Supraventricular ectopic
    - V: Ventricular ectopic
    - F: Fusion
    - Q: Unknown or paced

    **Model:** Custom 1D CNN with an RR feature branch

    **Framework:** PyTorch

    **Interface:** Streamlit
    """)

    st.info(
        "This application is an academic research prototype "
        "and is not intended for clinical diagnosis."
    )



    if st.button("Predict Arrhythmia", type="primary"):

        result = predict_heartbeat(
            model,
            device,
            waveform,
            rr_features
        )

        predicted_class = result["predicted_class"]
        confidence = result["confidence"]

        st.write("### Prediction Results")

        col1, col2, col3 = st.columns(3)

        col1.metric("Actual Class", actual_class)
        col2.metric("Predicted Class", predicted_class)
        col3.metric(
            "Model Confidence",
            f"{confidence * 100:.2f}%"
        )

        if predicted_class == actual_class:
            st.success("Prediction matches the actual label.")
        else:
            st.warning("Prediction does not match the actual label.")

        st.write("### Class Probabilities")

        probability_df = pd.DataFrame({
            "Class": CLASS_NAMES,
            "Probability": result["probabilities"]
        })

        st.bar_chart(
            probability_df.set_index("Class")
        )

        st.dataframe(
            probability_df,
            hide_index=True,
            width="stretch"
        )

except Exception as e:
    st.error(f"Application error: {e}")
