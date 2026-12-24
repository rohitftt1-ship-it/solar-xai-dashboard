import os, json, base64
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import shap
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

px.defaults.color_discrete_sequence = ["#7c3aed", "#a78bfa", "#ec4899"]
st.set_page_config(page_title="Solar Fault Dashboard", page_icon="☀️", layout="wide")

st.markdown("""<style>
.stApp {background-image:linear-gradient(160deg,rgba(124,58,237,.09),rgba(124,58,237,0) 45%);}
header[data-testid="stHeader"] {background:transparent;}
.block-container {max-width:1200px;}
h1 {font-weight:800; letter-spacing:-.02em;}
.brand {font-size:1.35rem; font-weight:800;} .brand span {color:#8b5cf6;}
.cards {display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:14px; margin:8px 0 18px;}
.card {background:rgba(139,92,246,.09); border:1px solid rgba(139,92,246,.28); border-radius:16px; padding:16px 18px;}
.card.hi {background:linear-gradient(135deg,#4c1dd1,#7c3aed); color:#fff;}
.card small {display:block; opacity:.75;} .card b {display:block; font-size:1.8rem;}
.card img {width:100%; height:42px; margin-top:6px;}
div[data-testid="stPlotlyChart"] {border:1px solid rgba(139,92,246,.28); border-radius:16px; padding:8px; box-sizing:border-box;}
</style>""", unsafe_allow_html=True)

COLORS = ["#7c3aed", "#a78bfa", "#ec4899"]

def card(title, value, series, highlight=False):
    y = np.asarray(series, dtype=float)
    span = (y.max() - y.min()) or 1
    pts = " ".join(f"{i * 200 / max(len(y) - 1, 1):.1f},{38 - 34 * (v - y.min()) / span:.1f}" for i, v in enumerate(y))
    color = "#ffffff" if highlight else COLORS[0]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 42" preserveAspectRatio="none">'
           f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"/></svg>')
    img = base64.b64encode(svg.encode()).decode()
    return (f'<div class="card{" hi" if highlight else ""}"><small>{title}</small><b>{value}</b>'
            f'<img src="data:image/svg+xml;base64,{img}" alt="daily trend"></div>')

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

st.sidebar.markdown('<div class="brand">☀️ Solar Monitor<span>.</span></div>', unsafe_allow_html=True)
page = st.sidebar.radio("Menu", ["Overview", "Inverters", "Why this prediction", "Models", "Try it"])
if st.sidebar.button("Refresh from Kaggle"):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()

st.title(page)
with st.expander("How does this dashboard work?"):
    st.markdown("1. A model learns how a healthy plant behaves.\n"
                "2. It estimates the **expected power** from the weather and time.\n"
                "3. If the **actual power** is much lower, it raises an **alert**.")
f1, f2, f3 = st.columns(3)
plant = f1.selectbox("Solar plant", PLANTS)
period = f2.radio("Data period", ["Test days (same as notebook)", "All days"], horizontal=True)
threshold = f3.slider("Alert when power is lower by more than (%)", 10, 50, 20)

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

if page == "Overview":
    daily = df.groupby(df["DATE_TIME"].dt.date)[["AC_POWER", "PREDICTED", "ALERT"]].sum()
    actual = daily["AC_POWER"] * 0.25 / 1000      # 15-minute kW readings to MWh
    expected = daily["PREDICTED"] * 0.25 / 1000
    ratio = actual / expected * 100
    st.markdown('<div class="cards">'
                + card("Actual energy", f"{actual.sum():,.0f} MWh", actual)
                + card("Expected energy", f"{expected.sum():,.0f} MWh", expected)
                + card("Alerts", f"{len(alerts)}", daily["ALERT"])
                + card("Actual vs expected", f"{actual.sum() / expected.sum():.1%}", ratio, highlight=True)
                + '</div>', unsafe_allow_html=True)
    if len(alerts):
        st.warning(f"{plant}: {len(alerts)} readings were more than {threshold}% below expected power. Please check.")
    else:
        st.success(f"{plant}: no plant-level alert at {threshold}%.")
    if worst["Alerts"]:
        st.info(f"Inverter to check first: {worst['Inverter']} ({worst['Alert rate (%)']}% of its readings flagged).")
    with st.expander("What to check (possible faults)", expanded=len(alerts) > 0):
        st.table(pd.DataFrame([['Sunlight present but whole plant near zero', 'Grid or transformer problem, all inverters stopped, or logging error', 'Breakers, grid status, inverter logs'], ['One inverter at zero', 'Inverter trip or failure, open fuse or breaker', 'Error code, fuse, connections'], ['One inverter regularly a bit low', 'Disconnected string, loose contact, damaged panel', 'String current, thermal image'], ['Low at the same time each day', 'Shading from trees, buildings or nearby panels', 'Site visit at that time'], ['Slow fall over a long period', 'Dust or panel ageing', 'Compare before and after cleaning, I-V test'], ['Low on hot afternoons', 'Inverter reducing output due to heat', 'Cooling fan and ventilation'], ['Sudden strange readings', 'Sensor or communication error', 'Sensor calibration, missing data']], columns=['Observation', 'Possible fault', 'What to check']).set_index("Observation"))
        st.caption("These are possible causes only. The dashboard cannot identify the cause.")

if page == "Overview":
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Daily energy")
        fig = go.Figure()
        fig.add_scatter(x=daily.index, y=actual, name="Actual", fill="tozeroy", line=dict(color=COLORS[0], shape="spline"))
        fig.add_scatter(x=daily.index, y=expected, name="Expected", line=dict(color=COLORS[1], dash="dash", shape="spline"))
        fig.update_layout(height=320, yaxis_title="MWh", legend=dict(orientation="h", y=1.15))
        show(fig)
    with right:
        st.subheader("Reading status")
        low = int(((df["DROP_PCT"] > 0) & ~df["ALERT"]).sum())
        fig = go.Figure(go.Pie(labels=["On target", "Slightly low", "Alert"],
                               values=[len(df) - low - len(alerts), low, len(alerts)],
                               hole=0.68, sort=False, marker=dict(colors=COLORS)))
        fig.update_layout(height=320, legend=dict(orientation="h"))
        show(fig)
    st.subheader("Reading details")
    explain("Light purple is the expected power and deeper purple is the actual power. A pink X marks a possible problem.")
    day_list = sorted(df["DATE_TIME"].dt.date.unique())
    choice = st.selectbox("Show", ["All selected days"] + day_list)
    view = df if choice == "All selected days" else df[df["DATE_TIME"].dt.date == choice]
    red = view[view["ALERT"]]
    fig = go.Figure()
    for col, label, color in [("PREDICTED", "Expected", COLORS[1]), ("AC_POWER", "Actual", COLORS[0])]:
        fig.add_scatter(x=view["DATE_TIME"], y=view[col], name=label, mode="markers", marker=dict(color=color, size=5))
    fig.add_scatter(x=red["DATE_TIME"], y=red["AC_POWER"], name="Alert", mode="markers",
                    marker=dict(color=COLORS[2], size=10, symbol="x"))
    fig.update_layout(yaxis_title="Power (kW)")
    show(fig)
    if len(red):
        table = red.sort_values("DROP_PCT", ascending=False)[["DATE_TIME", "AC_POWER", "PREDICTED", "DROP_PCT"]]
        table.columns = ["Time", "Actual (kW)", "Expected (kW)", "Lower by (%)"]
        st.dataframe(table.round(1), use_container_width=True, hide_index=True)
        st.download_button("Export alerts (CSV)", table.to_csv(index=False), "alerts.csv")

if page == "Inverters":
    explain("An inverter changes solar DC power into usable AC power. A longer bar means it fell behind the other inverters more often.")
    fig = px.bar(summary, x="Alerts", y="Inverter", orientation="h", color="Alert rate (%)",
                 color_continuous_scale="Purples", height=600)
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    show(fig)
    st.caption("These are suspected faults and need inspection.")

if page == "Why this prediction":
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

if page == "Models":
    explain("Three models are compared on days they did not learn from. RMSE is the typical size of the error: lower is better.")
    show(px.bar(results, x="Plant", y="RMSE", color="Model", barmode="group"))
    st.dataframe(results.round(3), use_container_width=True, hide_index=True)

if page == "Try it":
    explain("Change the weather values to see how much power a healthy plant should make. This is an estimate.")
    c1, c2, c3, c4 = st.columns(4)
    amb = c1.number_input("Air temp (°C)", value=30.0, step=0.5)
    mod = c2.number_input("Panel temp (°C)", value=45.0, step=0.5)
    irr = c3.number_input("Sunlight (irradiation)", 0.0, 1.3, 0.6, 0.05)
    hour = c4.slider("Hour", 0, 23, 12)
    angle = 2 * np.pi * hour / 24
    row = pd.DataFrame([[amb, mod, irr, mod - amb, irr, 0.0, np.sin(angle), np.cos(angle)]], columns=FEATURES)
    st.metric("Expected power", f"{max(0.0, float(a['model'].predict(row)[0])):,.0f} kW")
