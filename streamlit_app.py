import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


st.set_page_config(
    page_title="Isolation Forest Portfolio Demo",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --bg: #f5f1e8;
        --card: #fffdf8;
        --ink: #1f2933;
        --muted: #52606d;
        --accent: #0f766e;
        --accent-soft: #d9f3ee;
        --accent-warm: #c2410c;
        --border: #d8d1c2;
    }
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(15,118,110,0.12), transparent 28%),
            radial-gradient(circle at top right, rgba(194,65,12,0.10), transparent 24%),
            linear-gradient(180deg, #f7f2e8 0%, #f4efe5 100%);
        color: var(--ink);
    }
    .hero {
        background: rgba(255, 253, 248, 0.88);
        border: 1px solid var(--border);
        border-radius: 22px;
        padding: 1.6rem 1.8rem;
        box-shadow: 0 18px 60px rgba(31, 41, 51, 0.08);
        margin-bottom: 1rem;
    }
    .hero h1 {
        margin: 0;
        font-size: 2.3rem;
        line-height: 1.05;
        color: #12212d;
    }
    .hero p {
        margin: 0.7rem 0 0 0;
        color: var(--muted);
        font-size: 1rem;
        max-width: 56rem;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
        margin-top: 1rem;
    }
    .pill {
        border: 1px solid var(--border);
        background: var(--accent-soft);
        color: #114b46;
        border-radius: 999px;
        padding: 0.35rem 0.8rem;
        font-size: 0.88rem;
        font-weight: 600;
    }
    .section-card {
        background: rgba(255, 253, 248, 0.92);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 1rem 1.15rem;
        margin-top: 0.8rem;
    }
    .section-card h3 {
        margin-top: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero">
      <h1>Isolation Forest for Fraud and Anomaly Detection</h1>
      <p>
        Interactive portfolio demo for the final project. Explore how Isolation Forest behaves on
        clean synthetic data or your own uploaded CSV, then inspect the model's anomaly scores and predictions.
      </p>
      <div class="pill-row">
        <span class="pill">Unsupervised anomaly detection</span>
        <span class="pill">Synthetic + uploaded data</span>
        <span class="pill">Downloadable predictions</span>
      </div>
    </section>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def read_uploaded_csv(uploaded_file):
    return pd.read_csv(uploaded_file)


def make_synthetic_data(n_normal: int, n_anom: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    normal = rng.normal(loc=(0.0, 0.0), scale=(1.0, 0.8), size=(n_normal, 2))
    anomalies = rng.uniform(low=(-6.0, -6.0), high=(6.0, 6.0), size=(n_anom, 2))
    X = np.vstack([normal, anomalies])
    y_true = np.array([0] * n_normal + [1] * n_anom)
    return pd.DataFrame(X, columns=["x1", "x2"]), y_true


st.sidebar.header("1. Data")
mode = st.sidebar.radio("Input mode", ["Synthetic", "Upload CSV"], index=0)

if mode == "Synthetic":
    n_normal = st.sidebar.slider("Normal points", 200, 5000, 1200, 100)
    n_anom = st.sidebar.slider("Anomaly points", 10, 600, 60, 10)
    seed = st.sidebar.number_input("Random seed", min_value=0, value=42, step=1)
    df, y_true = make_synthetic_data(n_normal, n_anom, seed)
else:
    uploaded = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV file from the sidebar to start the demo.")
        st.stop()
    raw_df = read_uploaded_csv(uploaded)
    numeric_cols = raw_df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        st.error("The uploaded file needs at least two numeric columns.")
        st.stop()
    chosen = st.sidebar.multiselect(
        "Numeric features",
        numeric_cols,
        default=numeric_cols[: min(4, len(numeric_cols))],
    )
    if len(chosen) < 2:
        st.warning("Select at least two numeric columns to continue.")
        st.stop()
    df = raw_df[chosen].dropna().copy()
    y_true = None

st.sidebar.header("2. Model")
contamination = st.sidebar.selectbox(
    "contamination",
    ["auto", 0.001, 0.005, 0.01, 0.02, 0.05, 0.1],
    index=5,
)
n_estimators = st.sidebar.slider("n_estimators", 50, 1000, 400, 50)
max_samples = st.sidebar.selectbox("max_samples", ["auto", 128, 256, 512, 1024, 4096], index=0)
max_features = st.sidebar.slider("max_features", 0.3, 1.0, 1.0, 0.1)
random_state = st.sidebar.number_input("random_state", min_value=0, value=42, step=1)

X = df.values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = IsolationForest(
    n_estimators=n_estimators,
    contamination=contamination,
    max_samples=max_samples,
    max_features=max_features,
    random_state=random_state,
    n_jobs=-1,
)
model.fit(X_scaled)

pred = model.predict(X_scaled)
decision_score = model.decision_function(X_scaled)
anomaly_score = -model.score_samples(X_scaled)

results = df.copy()
results["iforest_pred"] = np.where(pred == -1, 1, 0)
results["iforest_score"] = anomaly_score
results["decision_score"] = decision_score

flagged = int(results["iforest_pred"].sum())
outlier_rate = results["iforest_pred"].mean()

metric_cols = st.columns(4)
metric_cols[0].metric("Rows scored", f"{len(results):,}")
metric_cols[1].metric("Flagged anomalies", f"{flagged:,}")
metric_cols[2].metric("Predicted outlier rate", f"{outlier_rate:.2%}")
metric_cols[3].metric("Features used", f"{df.shape[1]}")

if y_true is not None:
    agreement = float((results["iforest_pred"].to_numpy() == y_true).mean())
    st.caption(f"Synthetic-label agreement: {agreement:.3f}")
else:
    st.caption("Uploaded-data mode is unsupervised, so anomaly labels are not available for accuracy-style metrics.")

left, right = st.columns((1.35, 1.0))

with left:
    st.markdown('<div class="section-card"><h3>Prediction View</h3></div>', unsafe_allow_html=True)
    base_cols = [c for c in df.columns]
    x_axis = st.selectbox("X-axis", base_cols, index=0)
    y_axis = st.selectbox("Y-axis", base_cols, index=1 if len(base_cols) > 1 else 0)

    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    mask_inlier = results["iforest_pred"] == 0
    mask_outlier = results["iforest_pred"] == 1
    ax.scatter(
        results.loc[mask_inlier, x_axis],
        results.loc[mask_inlier, y_axis],
        s=18,
        alpha=0.58,
        color="#1f7a8c",
        label="Inlier",
    )
    ax.scatter(
        results.loc[mask_outlier, x_axis],
        results.loc[mask_outlier, y_axis],
        s=28,
        alpha=0.88,
        color="#c2410c",
        label="Outlier",
    )
    ax.set_title("Isolation Forest Predictions")
    ax.set_xlabel(x_axis)
    ax.set_ylabel(y_axis)
    ax.legend(frameon=False)
    st.pyplot(fig)

with right:
    st.markdown('<div class="section-card"><h3>Score Distribution</h3></div>', unsafe_allow_html=True)
    fig_hist, ax_hist = plt.subplots(figsize=(6.6, 4.6))
    ax_hist.hist(results.loc[mask_inlier, "iforest_score"], bins=40, alpha=0.72, color="#1f7a8c", label="Inlier")
    ax_hist.hist(results.loc[mask_outlier, "iforest_score"], bins=40, alpha=0.72, color="#c2410c", label="Outlier")
    ax_hist.set_title("Anomaly Score Histogram")
    ax_hist.set_xlabel("Higher score = more abnormal")
    ax_hist.set_ylabel("Count")
    ax_hist.legend(frameon=False)
    st.pyplot(fig_hist)

    top_n = min(10, len(results))
    top_anomalies = results.sort_values("iforest_score", ascending=False).head(top_n)
    st.markdown("**Top scored rows**")
    st.dataframe(top_anomalies, use_container_width=True)

st.markdown('<div class="section-card"><h3>Scored Data</h3></div>', unsafe_allow_html=True)
st.dataframe(results.head(25), use_container_width=True)

st.download_button(
    "Download predictions CSV",
    results.to_csv(index=False).encode("utf-8"),
    "iforest_predictions.csv",
    "text/csv",
)
