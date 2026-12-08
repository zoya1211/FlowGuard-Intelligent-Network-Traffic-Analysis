
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

from scipy.spatial.distance import cdist

st.set_page_config(
    page_title="FlowGuard",
    page_icon="🛡️",
    layout="wide"
)
from pathlib import Path

BASE_PATH = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_PATH / "dashboard"
MODEL_PATH = BASE_PATH / "models"


# -------------------------------
# LOAD MODELS AND DBSCAN ASSETS
# -------------------------------

@st.cache_resource
def load_model():
    return joblib.load(f"{MODEL_PATH}/kmeans_pipeline.pkl")


@st.cache_resource
def load_dbscan_assets():
    return {
        "core": joblib.load(f"{MODEL_PATH}/dbscan_core_assets.pkl"),
        "input_columns": joblib.load(f"{MODEL_PATH}/dbscan_input_columns.pkl"),
        "encoded_columns": joblib.load(f"{MODEL_PATH}/dbscan_encoded_columns.pkl"),
        "log_features": joblib.load(f"{MODEL_PATH}/dbscan_log_features.pkl"),
        "scaler": joblib.load(f"{MODEL_PATH}/dbscan_scaler.pkl"),
        "fill_values": joblib.load(f"{MODEL_PATH}/dbscan_fill_values.pkl")
    }


def load_csv(filename):
    return pd.read_csv(
        os.path.join(DATA_PATH, filename),
        index_col=0
    )


with open(f"{DATA_PATH}/project_stats.json") as f:
    stats = json.load(f)


# -------------------------------
# DBSCAN PREPROCESSING
# -------------------------------

def preprocess_dbscan(input_df, assets):

    required_columns = assets["input_columns"]

    missing_columns = [
        col for col in required_columns
        if col not in input_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = input_df[required_columns].copy()

    # Convert columns to numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Replace infinite values
    df = df.replace([np.inf, -np.inf], np.nan)

    # Log transformation
    for col in assets["log_features"]:
        if col in df.columns:
            if (df[col].dropna() < 0).any():
                raise ValueError(
                    f"Negative values found in {col}; "
                    "cannot apply log1p."
                )

            df[col] = np.log1p(df[col])

    # One-hot encode Protocol
    df = pd.get_dummies(
        df,
        columns=["Protocol"],
        prefix="Protocol",
        dtype=int
    )

    # Match the original training feature structure
    df = df.reindex(
        columns=assets["encoded_columns"],
        fill_value=0
    )

    # Replace missing values with saved training medians
    df = df.fillna(assets["fill_values"])

    # Scale using the saved scaler
    scaled_data = assets["scaler"].transform(df)

    return scaled_data


# -------------------------------
# DBSCAN APPROXIMATE DETECTION
# -------------------------------

def detect_anomalies(scaled_data, assets):

    core_components = assets["core"]["core_components"]
    core_labels = assets["core"]["core_labels"]
    eps = assets["core"]["eps"]

    predictions = []
    distances = []

    # Process in batches to control memory usage
    batch_size = 500

    for start in range(0, len(scaled_data), batch_size):

        batch = scaled_data[start:start + batch_size]

        distance_matrix = cdist(
            batch,
            core_components,
            metric="euclidean"
        )

        nearest_indices = np.argmin(distance_matrix, axis=1)

        nearest_distances = distance_matrix[
            np.arange(len(batch)),
            nearest_indices
        ]

        nearest_labels = core_labels[nearest_indices]

        batch_predictions = np.where(
            nearest_distances <= eps,
            nearest_labels,
            -1
        )

        predictions.extend(batch_predictions)
        distances.extend(nearest_distances)

    return np.array(predictions), np.array(distances)


# -------------------------------
# NAVIGATION
# -------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Traffic Prediction",
        "Anomaly Detection",
        "Model Evaluation",
        "About FlowGuard"
    ]
)

st.title("🛡️ FlowGuard")

st.subheader(
    "Intelligent Network Traffic Profiling & Anomaly Detection"
)

st.write(
    "FlowGuard analyzes network traffic using machine learning, "
    "groups similar traffic flows and highlights unusual patterns "
    "that may require further investigation."
)


# =====================================================
# PAGE 1: DASHBOARD OVERVIEW
# =====================================================

if page == "Dashboard Overview":

    st.header("Network Traffic Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Dataset Records",
        f"{stats['total_records']:,}"
    )

    c2.metric(
        "Traffic Categories",
        stats["traffic_categories"]
    )

    c3.metric("K-Means Clusters", "4")

    c4, c5, c6 = st.columns(3)

    c4.metric("Training Records", "40,000")
    c5.metric("Testing Records", "10,000")

    c6.metric(
        "PCA Explained Variance",
        f"{stats['pca_variance']}%"
    )

    st.divider()

    st.subheader("Benign vs Non-Benign Traffic")
    st.bar_chart(load_csv("traffic_type.csv"))

    st.subheader("Traffic Distribution Across Days")
    st.bar_chart(load_csv("day_traffic.csv"))

    st.subheader("Top 10 Network Traffic Labels")
    st.bar_chart(load_csv("top_labels.csv"))

    st.subheader("K-Means Cluster Distribution")
    st.bar_chart(load_csv("cluster_counts.csv"))

    st.info(
        f"DBSCAN identified {stats['dbscan_noise']} potential "
        f"anomalies in a {stats['dbscan_sample']}-record sample. "
        "These are not confirmed attacks."
    )


# =====================================================
# PAGE 2: TRAFFIC PREDICTION
# =====================================================

elif page == "Traffic Prediction":

    st.header("Network Traffic Cluster Prediction")

    st.write(
        "Upload a CSV containing the original 23 network traffic "
        "features. Exclude Label, Day and Attempted Category."
    )

    uploaded_file = st.file_uploader(
        "Upload Network Traffic CSV",
        type=["csv"],
        key="kmeans_upload"
    )

    if uploaded_file is not None:

        input_df = pd.read_csv(uploaded_file)

        st.write("Uploaded Data Preview")
        st.dataframe(input_df.head())

        if st.button("Predict Traffic Clusters"):

            try:
                model = load_model()

                predictions = model.predict(input_df)

                result_df = input_df.copy()

                result_df["Predicted_Cluster"] = predictions

                st.success("Predictions completed!")

                st.dataframe(result_df)

                st.subheader("Predicted Cluster Distribution")

                st.bar_chart(
                    result_df["Predicted_Cluster"]
                    .value_counts()
                    .sort_index()
                )

                st.download_button(
                    "Download Prediction Results",
                    result_df.to_csv(index=False),
                    "flowguard_predictions.csv",
                    "text/csv"
                )

            except Exception as e:
                st.error(f"Prediction failed: {e}")


# =====================================================
# PAGE 3: ANOMALY DETECTION
# =====================================================

elif page == "Anomaly Detection":

    st.header("DBSCAN Network Anomaly Detection")

    st.write(
        "Upload network traffic data to identify records "
        "that do not fall within the saved DBSCAN core-sample "
        "neighborhoods."
    )

    st.warning(
        "This page uses a nearest-core-sample approximation "
        "for new records. An anomaly is a potential unusual "
        "traffic pattern, not a confirmed cyberattack."
    )

    uploaded_file = st.file_uploader(
        "Upload Network Traffic CSV",
        type=["csv"],
        key="dbscan_upload"
    )

    if uploaded_file is not None:

        input_df = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data Preview")
        st.dataframe(input_df.head())

        st.write("Total uploaded records:", len(input_df))

        if st.button("Detect Potential Anomalies"):

            try:

                with st.spinner(
                    "Processing network traffic and detecting anomalies..."
                ):

                    assets = load_dbscan_assets()

                    scaled_data = preprocess_dbscan(
                        input_df,
                        assets
                    )

                    predictions, distances = detect_anomalies(
                        scaled_data,
                        assets
                    )

                    result_df = input_df.copy()

                    result_df["DBSCAN_Cluster"] = predictions

                    result_df["Nearest_Core_Distance"] = distances

                    result_df["Traffic_Status"] = np.where(
                        predictions == -1,
                        "Potential Anomaly",
                        "Non-Anomalous"
                    )

                # Results
                anomaly_count = int(
                    (predictions == -1).sum()
                )

                normal_count = int(
                    (predictions != -1).sum()
                )

                anomaly_percentage = (
                    anomaly_count / len(predictions) * 100
                    if len(predictions) > 0 else 0
                )

                st.success("Anomaly detection completed!")

                st.divider()

                st.subheader("Detection Summary")

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Total Records",
                    f"{len(result_df):,}"
                )

                c2.metric(
                    "Potential Anomalies",
                    f"{anomaly_count:,}"
                )

                c3.metric(
                    "Non-Anomalous Records",
                    f"{normal_count:,}"
                )

                st.metric(
                    "Potential Anomaly Percentage",
                    f"{anomaly_percentage:.2f}%"
                )

                st.subheader("Traffic Status Distribution")

                status_counts = (
                    result_df["Traffic_Status"]
                    .value_counts()
                )

                st.bar_chart(status_counts)

                st.subheader("Detection Results")

                st.dataframe(
                    result_df,
                    use_container_width=True
                )

                st.download_button(
                    "Download Anomaly Detection Results",
                    result_df.to_csv(index=False),
                    "flowguard_anomaly_results.csv",
                    "text/csv"
                )

                st.info(
                    "DBSCAN cluster -1 indicates a potential anomaly. "
                    "Other cluster numbers indicate the nearest "
                    "core sample's cluster. Results should be "
                    "investigated before drawing security conclusions."
                )

            except Exception as e:

                st.error(
                    f"Anomaly detection failed: {e}"
                )


# =====================================================
# PAGE 4: MODEL EVALUATION
# =====================================================

elif page == "Model Evaluation":

    st.header("Model Evaluation")

    evaluation = pd.DataFrame({
        "Algorithm": ["K-Means", "Hierarchical"],

        "Silhouette Score": [
            stats["kmeans_silhouette"],
            stats["hier_silhouette"]
        ],

        "Davies-Bouldin Index": [
            stats["kmeans_db"],
            stats["hier_db"]
        ],

        "Calinski-Harabasz Index": [
            stats["kmeans_ch"],
            stats["hier_ch"]
        ]
    })

    st.dataframe(
        evaluation,
        use_container_width=True
    )

    st.subheader("DBSCAN Anomaly Detection")

    st.metric(
        "Potential Anomalies",
        f"{stats['dbscan_noise']} / {stats['dbscan_sample']}"
    )

    st.write(
        "DBSCAN noise points are potential anomalies, "
        "not confirmed security incidents."
    )

    st.metric(
        "PCA Variance Explained",
        f"{stats['pca_variance']}%"
    )


# =====================================================
# PAGE 5: ABOUT FLOWGUARD
# =====================================================

else:

    st.header("About FlowGuard")

    st.write("""
    **Dataset:** CICIDS-2017

    **Algorithms and techniques:**

    - K-Means Clustering
    - Hierarchical Clustering
    - DBSCAN Anomaly Detection
    - Principal Component Analysis
    - t-SNE Visualization
    - Cosine Similarity Retrieval

    **Technology Stack:**

    - Python
    - Pandas and NumPy
    - Scikit-learn
    - Streamlit

    FlowGuard is an educational network traffic analytics project.
    Its anomaly indicators require further investigation.
    """)


st.divider()

st.caption(
    "FlowGuard | Cybersecurity and Network Traffic Analytics"
)
