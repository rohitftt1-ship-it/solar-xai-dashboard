import os, json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import shap
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

st.set_page_config(page_title="Solar Fault Dashboard", page_icon="☀️", layout="wide")

st.markdown("""<style>
.stApp {background:
  radial-gradient(circle at 10% 10%, rgba(255,184,77,.45), transparent 40%),
  radial-gradient(circle at 90% 15%, rgba(99,160,255,.40), transparent 40%),
  radial-gradient(circle at 50% 95%, rgba(190,130,255,.30), transparent 45%),
  #f7f8fc; background-attachment: fixed; color:#1f2937;}
header[data-testid="stHeader"] {background:transparent;}
section[data-testid="stSidebar"] {background:rgba(255,255,255,.55); backdrop-filter:blur(18px);}
div[data-testid="stMetric"], div[data-testid="stPlotlyChart"] {background:rgba(255,255,255,.60);
  backdrop-filter:blur(16px); border:1px solid rgba(255,255,255,.8); border-radius:18px;
  padding:14px; box-shadow:0 8px 28px rgba(31,41,55,.08); box-sizing:border-box;}
.hero {padding:28px; border-radius:24px; margin-bottom:18px; color:white;
  background:linear-gradient(120deg,#f59e0b,#ec4899,#6366f1); box-shadow:0 12px 34px rgba(99,102,241,.25);}
.hero h1 {color:white; margin:0; font-size:2rem;}
.hero p {margin:6px 0 0;}
</style>""", unsafe_allow_html=True)

def explain(text):
    st.info(text, icon="💡")

def show(fig):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=30, l=10, r=10, b=10))
    st.plotly_chart(fig, use_container_width=True)

DATA_DIR = "./kaggle_data"
KERNEL_SLUG = "rohitkarim/solar-prediction-fault-analysis-with-xai-seu"
PLANTS = ["Plant 1", "Plant 2"]
FEATURES = ['AMBIENT_TEMPERATURE', 'MODULE_TEMPERATURE', 'IRRADIATION', 'THERMAL_GAP',
            'IRRADIATION_ROLL30', 'TEMP_DELTA_15M', 'HOUR_SIN', 'HOUR_COS']
NAMES = dict(zip(FEATURES, ['Air temperature', 'Panel temperature', 'Sunlight', 'Panel minus air temp.',
                            '30-min average sunlight', 'Panel temp. change', 'Time of day (sin)', 'Time of day (cos)']))

def path(name):
    return os.path.join(DATA_DIR, name)

@st.cache_data(ttl=3600, show_spinner="Getting latest data from Kaggle...")
def sync_kaggle():
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        os.environ["KAGGLE_USERNAME"] = st.secrets["KAGGLE_USERNAME"]
        os.environ["KAGGLE_KEY"] = st.secrets["KAGGLE_KEY"]
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        api.kernels_output(KERNEL_SLUG, path=DATA_DIR, force=True)
    except Exception as e:
        st.warning(f"Kaggle sync failed, using saved files if available: {e}")

def new_model(name):
    if name == "Linear Regression":
        return LinearRegression()
    if name == "XGBoost":
        return XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1)
    return RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3,
                                 random_state=42, n_jobs=-1)

@st.cache_resource(show_spinner="Preparing models...")
def load_assets():
    with open(path("best_models.json")) as f:
        best = json.load(f)
    assets = {}
    for plant in PLANTS:
        key = plant.lower().replace(" ", "")
        df = pd.read_csv(path(f"{key}_processed.csv"), parse_dates=["DATE_TIME"])
        inv = pd.read_csv(path(f"{key}_inverters.csv"), parse_dates=["DATE_TIME"])

        # Same date split and outage cleaning as the notebook
        days = df["DATE_TIME"].dt.normalize()
        cutoff = np.sort(days.unique())[int(days.nunique() * 0.8)]
        train = df[days < cutoff]
        sunny = train["IRRADIATION"] > 0.10
        ratio = train["AC_POWER"] / train["IRRADIATION"]
        train = train[~(sunny & (ratio < 0.25 * ratio[sunny].median()))]
        model = new_model(best[plant]).fit(train[FEATURES], train["AC_POWER"])

        # Use the notebook's predictions when available
        if "PREDICTED" not in df:
            df["PREDICTED"] = model.predict(df[FEATURES])
        assets[plant] = dict(model=model, df=df, test=df[days >= cutoff], train=train, inv=inv)
    return assets, best, pd.read_csv(path("model_results.csv"))

sync_kaggle()
if not os.path.exists(path("plant1_processed.csv")):
    st.error("Kaggle data পাওয়া যায়নি। নোটবুকটি Save & Run All করুন এবং Streamlit Secrets চেক করুন।")
    st.stop()
assets, best, results = load_assets()

st.markdown('<div class="hero"><h1>☀️ Solar Power Fault Dashboard</h1>'
            '<p>Is the solar plant making as much power as the weather allows?</p></div>', unsafe_allow_html=True)
with st.expander("How does it work?"):
    st.markdown("1. A model learns how a healthy plant behaves.\n"
                "2. It estimates the **expected power** from the weather and time.\n"
                "3. If the **actual power** is much lower, the dashboard raises an **alert**.")

st.sidebar.header("Settings")
plant = st.sidebar.radio("Solar plant", PLANTS)
period = st.sidebar.radio("Data period", ["Test days (same as notebook)", "All days"])
threshold = st.sidebar.slider("Alert when power is lower by more than (%)", 10, 50, 20)
if st.sidebar.button("Refresh from Kaggle"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()

a = assets[plant]
df = (a["test"] if period.startswith("Test") else a["df"]).copy()
df = df[df["PREDICTED"] > 0.05 * df["PREDICTED"].max()]   # daylight only
df["DROP_PCT"] = (df["PREDICTED"] - df["AC_POWER"]) / df["PREDICTED"] * 100
df["ALERT"] = df["DROP_PCT"] > threshold
alerts = df[df["ALERT"]]

# Inverters, over the same period
inv = a["inv"][a["inv"]["DATE_TIME"] >= df["DATE_TIME"].dt.normalize().min()].copy()
inv["MEDIAN"] = inv.groupby("DATE_TIME")["AC_POWER"].transform("median")
inv = inv[inv["MEDIAN"] > 0.05 * inv["MEDIAN"].max()]
inv["ALERT"] = (inv["MEDIAN"] - inv["AC_POWER"]) / inv["MEDIAN"] * 100 > threshold
summary = inv.groupby("SOURCE_KEY")["ALERT"].agg(["sum", "mean"]).reset_index()
summary.columns = ["Inverter", "Alerts", "Alert rate (%)"]
summary["Alert rate (%)"] = (summary["Alert rate (%)"] * 100).round(1)
summary = summary.sort_values("Alerts", ascending=False)
worst = summary.iloc[0]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Alerts", len(alerts))
c2.metric("Alert rate", f"{df['ALERT'].mean():.1%}")
c3.metric("Daylight readings", f"{len(df):,}")
c4.metric("Model used", best[plant])
st.caption("Alert = actual power is far below expected. Alert rate = share of daylight readings with an alert.")

if len(alerts):
    st.warning(f"{plant}: {len(alerts)} readings were more than {threshold}% below expected power. Please check.")
else:
    st.success(f"{plant}: no plant-level alert at {threshold}%.")
if worst["Alerts"]:
    st.info(f"Inverter to check first: {worst['Inverter']} ({worst['Alert rate (%)']}% of its readings flagged).")

t1, t2, t3, t4, t5 = st.tabs(["📊 Power & faults", "🔌 Inverters", "🧠 Why this prediction",
                              "📈 Models", "🔮 Try it"])

with t1:
    explain("Blue is the expected power and orange is the actual power. A red X marks a possible problem.")
    day_list = sorted(df["DATE_TIME"].dt.date.unique())
    choice = st.selectbox("Show", ["All selected days"] + day_list)
    view = df if choice == "All selected days" else df[df["DATE_TIME"].dt.date == choice]
    red = view[view["ALERT"]]
    fig = go.Figure()
    for col, label, color in [("PREDICTED", "Expected", "steelblue"), ("AC_POWER", "Actual", "darkorange")]:
        fig.add_scatter(x=view["DATE_TIME"], y=view[col], name=label, mode="markers", marker=dict(color=color, size=5))
    fig.add_scatter(x=red["DATE_TIME"], y=red["AC_POWER"], name="Alert", mode="markers",
                    marker=dict(color="crimson", size=10, symbol="x"))
    fig.update_layout(yaxis_title="Power (kW)")
    show(fig)
    if len(red):
        table = red.sort_values("DROP_PCT", ascending=False)[["DATE_TIME", "AC_POWER", "PREDICTED", "DROP_PCT"]]
        table.columns = ["Time", "Actual (kW)", "Expected (kW)", "Lower by (%)"]
        st.dataframe(table.round(1), use_container_width=True, hide_index=True)

with t2:
    explain("An inverter changes solar DC power into usable AC power. A longer bar means it fell behind the other inverters more often.")
    fig = px.bar(summary, x="Alerts", y="Inverter", orientation="h", color="Alert rate (%)",
                 color_continuous_scale="Reds", height=600)
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    show(fig)
    st.caption("These are suspected faults and need inspection.")

with t3:
    explain("This shows what the model looks at most. A longer bar means that input changes the expected power more. It does not show the cause of a fault.")
    sample = a["test"][FEATURES].sample(min(250, len(a["test"])), random_state=42)
    if best[plant] == "Linear Regression":
        explainer = shap.LinearExplainer(a["model"], a["train"][FEATURES])
    else:
        explainer = shap.TreeExplainer(a["model"])
    values = np.abs(explainer.shap_values(sample)).mean(axis=0)
    imp = pd.DataFrame({"Input": [NAMES[f] for f in FEATURES], "Average effect (kW)": values})
    fig = px.bar(imp.sort_values("Average effect (kW)"), x="Average effect (kW)", y="Input", orientation="h")
    show(fig)

with t4:
    explain("Three models are compared on days they did not learn from. RMSE is the typical size of the error: lower is better.")
    show(px.bar(results, x="Plant", y="RMSE", color="Model", barmode="group"))
    st.dataframe(results.round(3), use_container_width=True, hide_index=True)

with t5:
    explain("Change the weather values to see how much power a healthy plant should make. This is an estimate.")
    c1, c2, c3, c4 = st.columns(4)
    amb = c1.number_input("Air temp (°C)", value=30.0, step=0.5)
    mod = c2.number_input("Panel temp (°C)", value=45.0, step=0.5)
    irr = c3.number_input("Sunlight (irradiation)", 0.0, 1.3, 0.6, 0.05)
    hour = c4.slider("Hour", 0, 23, 12)
    angle = 2 * np.pi * hour / 24
    row = pd.DataFrame([[amb, mod, irr, mod - amb, irr, 0.0, np.sin(angle), np.cos(angle)]], columns=FEATURES)
    st.metric("Expected power", f"{max(0.0, float(a['model'].predict(row)[0])):,.0f} kW")
