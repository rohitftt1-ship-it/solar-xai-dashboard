import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# পেজ কনফিগারেশন
st.set_page_config(
    page_title="Solar Fault Analysis & XAI",
    page_icon="☀️",
    layout="wide"
)

# Kaggle API দিয়ে লেটেস্ট আউটপুট সিঙ্ক করা
DATA_DIR = "./kaggle_data"
KERNEL_SLUG = "rohitkarim/solar-prediction-fault-analysis-with-xai-seu"

FEATURES = [
    'AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION',
    'THERMAL_GAP', 'IRRADIATION_ROLL30', 'TEMP_DELTA_15M',
    'HOUR_SIN', 'HOUR_COS'
]
TARGET = 'AC_POWER'

@st.cache_data(ttl=3600, show_spinner="Syncing latest data from Kaggle...")
def sync_kaggle_outputs():
    os.makedirs(DATA_DIR, exist_ok=True)
    if "KAGGLE_USERNAME" in st.secrets and "KAGGLE_KEY" in st.secrets:
        os.environ["KAGGLE_USERNAME"] = st.secrets["KAGGLE_USERNAME"]
        os.environ["KAGGLE_KEY"] = st.secrets["KAGGLE_KEY"]
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        api.kernels_output(KERNEL_SLUG, path=DATA_DIR)
        return True
    return False

synced = sync_kaggle_outputs()

if not os.path.exists(os.path.join(DATA_DIR, "plant1_processed.csv")):
    st.error("⚠️ Kaggle ডেটা পাওয়া যায়নি! দয়া করে নিশ্চিত করো যে তুমি:\n"
             "1. Kaggle নোটবুকের শেষে Export Code বসিয়ে Save & Run All দিয়েছ।\n"
             "2. Streamlit Cloud-এর Settings → Secrets-এ KAGGLE_USERNAME এবং KAGGLE_KEY বসিয়েছ।")
    st.stop()

def train_model(model_name, X_train, y_train):
    if model_name == "Linear Regression":
        model = LinearRegression()
    elif model_name == "XGBoost":
        model = XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
        )
    else:
        model = RandomForestRegressor(
            n_estimators=200, max_depth=12, min_samples_leaf=3,
            random_state=42, n_jobs=-1
        )
    model.fit(X_train, y_train)
    return model

# অ্যাসেট লোড ও লাইভ মডেল ট্রেইন (ভার্সন এরর এড়ানোর জন্য)
@st.cache_resource(show_spinner="Preparing ML models...")
def load_assets():
    with open(os.path.join(DATA_DIR, "best_models.json"), "r") as f:
        best_models = json.load(f)
    results_df = pd.read_csv(os.path.join(DATA_DIR, "model_results.csv"))
    rel_path = os.path.join(DATA_DIR, "model_reliability.csv")
    reliability_df = pd.read_csv(rel_path) if os.path.exists(rel_path) else None

    assets = {}
    for plant in ["Plant 1", "Plant 2"]:
        key = plant.lower().replace(" ", "")
        df = pd.read_csv(os.path.join(DATA_DIR, f"{key}_processed.csv"))
        df["DATE_TIME"] = pd.to_datetime(df["DATE_TIME"])
        inv_df = pd.read_csv(os.path.join(DATA_DIR, f"{key}_inverters.csv"))
        inv_df["DATE_TIME"] = pd.to_datetime(inv_df["DATE_TIME"])

        # নোটবুকের মতোই Chronological split ও Healthy baseline filtering
        days = df["DATE_TIME"].dt.normalize()
        cutoff = np.sort(days.unique())[int(days.nunique() * 0.8)]
        is_train = days < cutoff
        X_tr, y_tr = df.loc[is_train, FEATURES], df.loc[is_train, TARGET]

        daylight = X_tr["IRRADIATION"] > 0.05
        if daylight.sum() > 0:
            daytime_yield = y_tr[daylight] / X_tr.loc[daylight, "IRRADIATION"]
            min_healthy_yield = 0.5 * daytime_yield.median()
            is_outage = daylight & ((y_tr / X_tr["IRRADIATION"]) < min_healthy_yield)
            X_clean, y_clean = X_tr.loc[~is_outage], y_tr.loc[~is_outage]
        else:
            X_clean, y_clean = X_tr, y_tr

        model_name = best_models.get(plant, "Random Forest")
        model = train_model(model_name, X_clean, y_clean)

        assets[plant] = {"model": model, "df": df, "inv_df": inv_df}
    return assets, best_models, results_df, reliability_df

assets, best_models, results_df, reliability_df = load_assets()

# হেডার
st.title("☀️ Solar Power Generation Prediction & Fault Analysis")
st.markdown("**Using Machine Learning Algorithms with Explainable AI (SHAP)** | Linked live with Kaggle")

# সাইডবার কন্ট্রোল প্যানেল
st.sidebar.header("⚙️ Control Panel")
selected_plant = st.sidebar.selectbox("Select Solar Plant", ["Plant 1", "Plant 2"])
threshold = st.sidebar.slider("Fault Alert Threshold (%)", 10, 50, 20)
inv_threshold = st.sidebar.slider("Inverter Peer Drop Threshold (%)", 10, 50, 20)

if st.sidebar.button("🔄 Refresh from Kaggle"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()

# সিলেক্ট করা প্ল্যান্টের ডেটা
model = assets[selected_plant]["model"]
df = assets[selected_plant]["df"].copy()
inv_df = assets[selected_plant]["inv_df"].copy()

# প্রেডিকশন ও প্ল্যান্ট-লেভেল ফল্ট ক্যালকুলেশন
df["PREDICTED"] = model.predict(df[FEATURES])
min_power = df["PREDICTED"].max() * 0.05
df["DROP_PCT"] = np.where(
    df["PREDICTED"] > min_power,
    ((df["PREDICTED"] - df["AC_POWER"]) / df["PREDICTED"]) * 100,
    0.0
)
df["ALERT"] = (df["PREDICTED"] > min_power) & (df["DROP_PCT"] >= threshold)

# টপ KPI মেট্রিক্স
c1, c2, c3, c4 = st.columns(4)
c1.metric("Best Model", best_models.get(selected_plant, "N/A"))
c2.metric("Total Readings", f"{len(df):,}")
c3.metric("Fault Alerts", int(df["ALERT"].sum()))
c4.metric("Alert Rate", f"{(df['ALERT'].mean() * 100):.2f}%")

st.divider()

# ৬টি ট্যাব
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Power Overview",
    "📈 Model Comparison",
    "🚨 Plant Fault Detection",
    "🔌 Inverter Analysis",
    "🧠 Explainable AI (SHAP)",
    "🔮 Live Simulation"
])

with tab1:
    st.subheader(f"{selected_plant}: Actual vs Predicted AC Power")
    fig = px.line(
        df, x="DATE_TIME", y=["AC_POWER", "PREDICTED"],
        labels={"value": "AC Power (kW)", "DATE_TIME": "Date & Time", "variable": "Legend"},
        color_discrete_map={"AC_POWER": "darkorange", "PREDICTED": "steelblue"}
    )
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Model Performance Comparison (Chronological Split)")
    fig_res = px.bar(
        results_df, x="Plant", y="RMSE", color="Model", barmode="group",
        title="Test RMSE Comparison (Lower is Better)"
    )
    st.plotly_chart(fig_res, use_container_width=True)
    st.dataframe(results_df, use_container_width=True)
    if reliability_df is not None:
        st.subheader("Reliability Check (TimeSeriesSplit vs Shuffled K-Fold R²)")
        st.dataframe(reliability_df, use_container_width=True)

with tab3:
    st.subheader(f"{selected_plant}: Plant-Level Maintenance Alerts (Drop ≥ {threshold}%)")
    alerts_df = df[df["ALERT"]]
    fig_fault = go.Figure()
    fig_fault.add_trace(go.Scatter(
        x=df["DATE_TIME"], y=df["AC_POWER"], mode="lines",
        name="Actual Power", line=dict(color="steelblue", width=1)
    ))
    fig_fault.add_trace(go.Scatter(
        x=alerts_df["DATE_TIME"], y=alerts_df["AC_POWER"], mode="markers",
        name=f"Fault Alert (≥{threshold}% drop)", marker=dict(color="crimson", size=7, line=dict(color="black", width=0.5))
    ))
    fig_fault.update_layout(xaxis_title="Date", yaxis_title="AC Power (kW)")
    st.plotly_chart(fig_fault, use_container_width=True)
    st.write(f"Showing top suspicious readings ({len(alerts_df)} total alerts):")
    st.dataframe(
        alerts_df[["DATE_TIME", "IRRADIATION", "AC_POWER", "PREDICTED", "DROP_PCT"]]
        .sort_values("DROP_PCT", ascending=False).head(30),
        use_container_width=True
    )

with tab4:
    st.subheader(f"{selected_plant}: Inverter-Level Peer Comparison")
    inv_df["PEER_MEDIAN"] = inv_df.groupby("DATE_TIME")["AC_POWER"].transform("median")
    active = inv_df[inv_df["PEER_MEDIAN"] > inv_df["PEER_MEDIAN"].max() * 0.05].copy()
    active["INV_DROP_PCT"] = ((active["PEER_MEDIAN"] - active["AC_POWER"]) / active["PEER_MEDIAN"]) * 100
    active["INV_ALERT"] = active["INV_DROP_PCT"] >= inv_threshold

    inv_summary = active.groupby("SOURCE_KEY").agg(
        Active_Readings=("INV_ALERT", "count"),
        Fault_Alerts=("INV_ALERT", "sum"),
        Alert_Rate_Pct=("INV_ALERT", lambda s: round(s.mean() * 100, 2))
    ).sort_values("Fault_Alerts", ascending=False).reset_index()

    fig_inv = px.bar(
        inv_summary, x="Fault_Alerts", y="SOURCE_KEY", orientation="h",
        color="Alert_Rate_Pct", color_continuous_scale="Reds",
        title=f"Fault Alerts per Inverter (≥{inv_threshold}% below peer median)"
    )
    fig_inv.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_inv, use_container_width=True)
    st.dataframe(inv_summary, use_container_width=True)

with tab5:
    st.subheader(f"Explainable AI (SHAP) — {selected_plant} ({best_models.get(selected_plant, '')})")
    sample_X = df[FEATURES].sample(min(250, len(df)), random_state=42)
    try:
        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(sample_X)
    except Exception:
        explainer = shap.Explainer(model, sample_X)
        shap_vals = explainer(sample_X).values

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Global Feature Importance**")
        fig_bar, ax = plt.subplots(figsize=(6, 4))
        shap.summary_plot(shap_vals, sample_X, plot_type="bar", show=False)
        st.pyplot(fig_bar)
    with col_b:
        st.markdown("**SHAP Beeswarm Plot (Directional Impact)**")
        fig_bee, ax = plt.subplots(figsize=(6, 4))
        shap.summary_plot(shap_vals, sample_X, show=False)
        st.pyplot(fig_bee)

with tab6:
    st.subheader("Simulate Custom Weather Conditions")
    col1, col2, col3, col4 = st.columns(4)
    amb_temp = col1.number_input("Ambient Temp (°C)", value=30.0, step=0.5)
    mod_temp = col2.number_input("Module Temp (°C)", value=45.0, step=0.5)
    irr = col3.number_input("Irradiation", value=0.60, step=0.05)
    hour = col4.slider("Hour of Day", 0, 23, 12)

    if st.button("Predict Healthy Output"):
        thermal_gap = mod_temp - amb_temp
        hour_sin = np.sin(2 * np.pi * hour / 24.0)
        hour_cos = np.cos(2 * np.pi * hour / 24.0)
        inp = pd.DataFrame([[
            amb_temp, mod_temp, irr, thermal_gap, irr, 0.0, hour_sin, hour_cos
        ]], columns=FEATURES)
        pred_kw = model.predict(inp)[0]
        st.success(f"Expected Healthy AC Power ({selected_plant}): **{max(0.0, pred_kw):,.2f} kW**")
