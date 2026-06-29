# ╔══════════════════════════════════════════════════════════════════╗
# ║   SMART CITY ANALYTICS — KARNATAKA ALL 31 DISTRICTS             ║
# ║   Run: streamlit run smart_city_app.py                          ║
# ╚══════════════════════════════════════════════════════════════════╝

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, r2_score, mean_absolute_error

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Karnataka Smart City Analytics",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp { background-color: #F5F6FA; }
[data-testid="stSidebar"] { background-color: #0f1923; }
[data-testid="stSidebar"] * { color: #dce8f5 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stMultiSelect label,
[data-testid="stSidebar"] .stDateInput label,
[data-testid="stSidebar"] .stRadio label { color: #8aaac8 !important; }
[data-testid="metric-container"] {
    background: white; border: 1px solid #e2e8f0;
    border-radius: 12px; padding: 16px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
h1 { color: #1a202c !important; font-weight: 700 !important; }
h2, h3 { color: #2d3748 !important; }
.stTabs [aria-selected="true"] { color: #378ADD !important; }
.section-header {
    font-size: 17px; font-weight: 600; color: #1a202c;
    border-left: 4px solid #378ADD; padding-left: 12px;
    margin: 1.2rem 0 0.8rem;
}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# ALL 31 KARNATAKA DISTRICTS
# Each entry: (base_vehicles, base_aqi, base_energy_kwh, region)
# ════════════════════════════════════════════════════════════════════

KARNATAKA_DISTRICTS = {
    "Bengaluru Urban":  (3200, 158, 1500, "South"),
    "Bengaluru Rural":  (1800, 110,  900, "South"),
    "Mysuru":           (2400, 120, 1200, "South"),
    "Tumakuru":         (1600, 100,  800, "South"),
    "Kolar":            (1200,  95,  700, "South"),
    "Chamarajanagar":   ( 800,  65,  500, "South"),
    "Mandya":           (1100,  80,  650, "South"),
    "Hassan":           (1000,  75,  600, "South"),
    "Chikkamagaluru":   ( 900,  70,  580, "South"),
    "Kodagu":           ( 700,  55,  450, "South"),
    "Ramanagara":       (1000,  82,  620, "South"),
    "Chikkaballapura":  (1100,  84,  640, "South"),
    "Shivamogga":       (1400,  92,  750, "Central"),
    "Chitradurga":      (1100,  85,  660, "Central"),
    "Davanagere":       (1600, 105,  850, "Central"),
    "Haveri":           ( 900,  72,  560, "North"),
    "Dharwad":          (1800, 115,  950, "North"),
    "Gadag":            ( 850,  68,  520, "North"),
    "Belagavi":         (2000, 118, 1050, "North"),
    "Bagalkote":        (1100,  88,  680, "North"),
    "Vijayapura":       (1300,  96,  730, "North"),
    "Bidar":            (1200,  90,  700, "North"),
    "Kalaburagi":       (1700, 108,  880, "North"),
    "Yadgir":           ( 800,  65,  500, "North"),
    "Raichur":          (1100,  85,  660, "North"),
    "Koppal":           ( 850,  68,  520, "North"),
    "Ballari":          (1500, 102,  800, "North"),
    "Vijayanagara":     (1200,  90,  710, "North"),
    "Uttara Kannada":   ( 950,  72,  600, "Coastal"),
    "Dakshina Kannada": (1900, 112, 1000, "Coastal"),
    "Udupi":            (1600,  98,  850, "Coastal"),
}

ALL_DISTRICTS = sorted(KARNATAKA_DISTRICTS.keys())

# Group districts by region
REGION_MAP = {}
for dist, vals in KARNATAKA_DISTRICTS.items():
    REGION_MAP.setdefault(vals[3], []).append(dist)
for k in REGION_MAP:
    REGION_MAP[k] = sorted(REGION_MAP[k])

PALETTE = ["#378ADD","#1D9E75","#D85A30","#7F77DD","#BA7517",
           "#E24B4A","#17A2B8","#6C757D","#FD7E14","#20C997"]

TRAFFIC_CURVE = [0.20,0.15,0.12,0.10,0.12,0.25,0.50,0.85,
                 1.40,1.20,0.90,0.85,0.80,0.82,0.85,0.88,
                 0.95,1.50,1.45,1.10,0.90,0.70,0.50,0.30]
ENERGY_CURVE  = [0.45,0.42,0.40,0.40,0.42,0.50,0.70,0.88,
                 1.00,1.05,1.00,0.98,0.95,0.95,0.97,1.00,
                 1.10,1.30,1.35,1.25,1.10,0.90,0.70,0.55]


# ════════════════════════════════════════════════════════════════════
# DATA GENERATION
# ════════════════════════════════════════════════════════════════════

@st.cache_data
def generate_data():
    np.random.seed(42)

    def noisy(val, pct=0.12):
        return val * (1 + np.random.uniform(-pct, pct))

    def congestion(vph):
        if   vph > 2800: return "Severe"
        elif vph > 1800: return "High"
        elif vph > 900:  return "Moderate"
        else:            return "Low"

    def aqi_cat(aqi):
        if   aqi <= 50:  return "Good"
        elif aqi <= 100: return "Moderate"
        elif aqi <= 150: return "Unhealthy-Sensitive"
        elif aqi <= 200: return "Unhealthy"
        else:            return "Very Unhealthy"

    tr, po, en = [], [], []
    start = datetime(2024, 4, 1)

    for day in range(30):
        for hour in range(24):
            ts = start + timedelta(days=day, hours=hour)
            t_mul = TRAFFIC_CURVE[hour]
            e_mul = ENERGY_CURVE[hour]
            if ts.weekday() >= 5:
                t_mul *= 0.75
                e_mul *= 0.85

            for district, (bv, ba, be, region) in KARNATAKA_DISTRICTS.items():
                vph = int(noisy(bv * t_mul))
                spd = max(8, noisy(65 - vph / 60))
                tr.append({
                    "timestamp": ts, "date": ts.date(),
                    "hour": hour, "district": district, "region": region,
                    "vehicle_count": vph,
                    "avg_speed_kmh": round(spd, 1),
                    "congestion_level": congestion(vph),
                    "day_of_week": ts.weekday(),
                    "is_weekend": int(ts.weekday() >= 5),
                })

                aqi = max(10, int(noisy(ba + (vph / 3200) * 50)))
                po.append({
                    "timestamp": ts, "date": ts.date(),
                    "hour": hour, "district": district, "region": region,
                    "AQI": aqi,
                    "PM2_5": round(max(2, noisy(aqi * 0.58)), 1),
                    "PM10":  round(max(4, noisy(aqi * 1.05)), 1),
                    "aqi_category": aqi_cat(aqi),
                    "day_of_week": ts.weekday(),
                    "is_weekend": int(ts.weekday() >= 5),
                })

                en.append({
                    "timestamp": ts, "date": ts.date(),
                    "hour": hour, "district": district, "region": region,
                    "energy_kwh": round(noisy(be * e_mul), 1),
                    "day_of_week": ts.weekday(),
                    "is_weekend": int(ts.weekday() >= 5),
                })

    return pd.DataFrame(tr), pd.DataFrame(po), pd.DataFrame(en)


@st.cache_resource
def train_models(df_t, df_p):
    le_d = LabelEncoder()
    le_c = LabelEncoder()
    df_t = df_t.copy()
    df_t["dist_enc"] = le_d.fit_transform(df_t["district"])
    df_t["cong_enc"] = le_c.fit_transform(df_t["congestion_level"])

    feat = ["hour", "day_of_week", "is_weekend", "dist_enc"]
    Xtr, Xte, ytr, yte = train_test_split(df_t[feat], df_t["cong_enc"],
                                           test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=80, max_depth=10,
                                  random_state=42, n_jobs=-1)
    clf.fit(Xtr, ytr)
    acc = accuracy_score(yte, clf.predict(Xte))

    df_p = df_p.copy()
    df_p["dist_enc"] = LabelEncoder().fit_transform(df_p["district"])
    vph = df_t.groupby(["date","hour","district"])["vehicle_count"].mean().reset_index()
    df_p["date"] = pd.to_datetime(df_p["date"])
    vph["date"]  = pd.to_datetime(vph["date"])
    mg = df_p.merge(vph[["date","hour","district","vehicle_count"]],
                    on=["date","hour","district"], how="left")
    mg["vehicle_count"] = mg["vehicle_count"].fillna(mg["vehicle_count"].median())

    feat2 = ["hour","day_of_week","is_weekend","dist_enc","vehicle_count"]
    Xtr2, Xte2, ytr2, yte2 = train_test_split(mg[feat2].fillna(0), mg["AQI"],
                                                test_size=0.2, random_state=42)
    reg = RandomForestRegressor(n_estimators=80, max_depth=12,
                                 random_state=42, n_jobs=-1)
    reg.fit(Xtr2, ytr2)
    r2  = r2_score(yte2, reg.predict(Xte2))
    mae = mean_absolute_error(yte2, reg.predict(Xte2))
    return clf, reg, le_d, le_c, acc, r2, mae


# ════════════════════════════════════════════════════════════════════
# LOAD DATA
# ════════════════════════════════════════════════════════════════════

with st.spinner("Generating Karnataka city data for all 31 districts..."):
    df_traffic, df_pollution, df_energy = generate_data()
    clf, reg, le_dist, le_cong, clf_acc, reg_r2, reg_mae = train_models(
        df_traffic, df_pollution)

DATE_MIN = df_traffic["date"].min()
DATE_MAX = df_traffic["date"].max()


# ════════════════════════════════════════════════════════════════════
# SIDEBAR — FILTERS
# ════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🏛️ Karnataka")
    st.markdown("### Smart City Analytics")
    st.markdown(f"*{len(ALL_DISTRICTS)} districts · 30 days*")
    st.markdown("---")

    st.markdown("#### 📍 Step 1 — Filter by Region")
    region_choice = st.radio(
        "Region",
        options=["All Karnataka", "South", "North", "Central", "Coastal"],
        index=0,
    )
    if region_choice == "All Karnataka":
        available = ALL_DISTRICTS
    else:
        available = REGION_MAP.get(region_choice, ALL_DISTRICTS)

    st.markdown("#### 🏘️ Step 2 — Select Districts")
    select_all = st.checkbox("✅ Select All Districts", value=True,)
    if select_all:
        selected_districts = available
    else:
        selected_districts = st.multiselect(
            "Pick districts to compare",
            options=available,
            default=available[:6],
            bg=blue,
        )
    if not selected_districts:
        selected_districts = available
    
    st.markdown("#### 🕐 Step 3 — Time Filters")
    date_range = st.date_input(
        "Date Range",
        value=(DATE_MIN, DATE_MAX),
        min_value=DATE_MIN,
        max_value=DATE_MAX,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        d_start, d_end = date_range
    else:
        d_start, d_end = DATE_MIN, DATE_MAX

    hour_range = st.slider("Hour of Day", 0, 23, (0, 23))
    show_weekends = st.checkbox("Include Weekends", value=True)

    st.markdown("---")
    st.success(f"**{len(selected_districts)}** districts selected")


# ── Apply filters ─────────────────────────────────────────────────
def apply_filters(df):
    mask = (
        (df["district"].isin(selected_districts)) &
        (df["date"] >= d_start) &
        (df["date"] <= d_end) &
        (df["hour"] >= hour_range[0]) &
        (df["hour"] <= hour_range[1])
    )
    if not show_weekends:
        mask &= (df["is_weekend"] == 0)
    return df[mask].copy()

ft = apply_filters(df_traffic)
fp = apply_filters(df_pollution)
fe = apply_filters(df_energy)


# ════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ════════════════════════════════════════════════════════════════════

def aqi_color(v):
    if   v <= 50:  return "#1D9E75"
    elif v <= 100: return "#639922"
    elif v <= 150: return "#BA7517"
    elif v <= 200: return "#D85A30"
    else:          return "#E24B4A"

def traffic_color(v):
    if   v > 2800: return "#E24B4A"
    elif v > 1800: return "#D85A30"
    elif v > 900:  return "#BA7517"
    else:          return "#1D9E75"

def chart_style(ax, fig):
    ax.set_facecolor("#fafafa")
    fig.patch.set_facecolor("white")
    ax.spines[["top","right"]].set_visible(False)


# ════════════════════════════════════════════════════════════════════
# PAGE HEADER
# ════════════════════════════════════════════════════════════════════

st.title("🏛️ Karnataka Smart City Analytics")
st.markdown(
    f"**Region:** {region_choice} &nbsp;|&nbsp; "
    f"**Districts selected:** {len(selected_districts)} of {len(ALL_DISTRICTS)} &nbsp;|&nbsp; "
    f"**Period:** {d_start} → {d_end}"
)
st.markdown("---")


# ════════════════════════════════════════════════════════════════════
# SECTION 1 — ALL DISTRICTS OVERVIEW CARDS
# ════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">All Districts — At a Glance</div>',
            unsafe_allow_html=True)
st.caption("Every selected district shown as a card. Color = AQI level. Click a district in the drill-down below to inspect it.")

# Build summary per district
dist_sum = (
    fp.groupby("district").agg(avg_aqi=("AQI","mean")).join(
    ft.groupby("district")["vehicle_count"].mean().rename("avg_vph")).join(
    fe.groupby("district")["energy_kwh"].mean().rename("avg_kwh"))
    .reset_index()
    .sort_values("avg_aqi", ascending=False)
)

# Render cards
cards_html = '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(155px,1fr));gap:8px;margin-bottom:1rem;">'
for _, row in dist_sum.iterrows():
    ac = aqi_color(row["avg_aqi"])
    vc = traffic_color(row["avg_vph"])
    cards_html += f"""
    <div style="background:white;border:2px solid {ac}22;border-top:4px solid {ac};
                border-radius:10px;padding:11px 12px;">
      <div style="font-size:12px;font-weight:600;color:#1a202c;margin-bottom:8px;
                  white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
                  max-width:100%;" title="{row['district']}">{row['district']}</div>
      <div style="display:flex;justify-content:space-between;font-size:11px;
                  color:#666;margin-bottom:3px;">
        <span>AQI</span>
        <span style="font-weight:700;color:{ac};">{int(row['avg_aqi'])}</span>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:11px;
                  color:#666;margin-bottom:3px;">
        <span>Traffic</span>
        <span style="font-weight:700;color:{vc};">{int(row['avg_vph']):,}</span>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:11px;color:#666;">
        <span>Energy</span>
        <span style="font-weight:700;color:#378ADD;">{int(row['avg_kwh'])} kWh</span>
      </div>
    </div>"""
cards_html += "</div>"
st.markdown(cards_html, unsafe_allow_html=True)

# AQI legend
st.markdown("""
<div style="display:flex;gap:14px;font-size:11px;flex-wrap:wrap;margin-bottom:0.5rem;">
  <b>AQI:</b>
  <span style="color:#1D9E75;">&#9679; Good ≤50</span>
  <span style="color:#639922;">&#9679; Moderate ≤100</span>
  <span style="color:#BA7517;">&#9679; Sensitive ≤150</span>
  <span style="color:#D85A30;">&#9679; Unhealthy ≤200</span>
  <span style="color:#E24B4A;">&#9679; Very Unhealthy >200</span>
</div>
""", unsafe_allow_html=True)
st.markdown("---")


# ════════════════════════════════════════════════════════════════════
# SECTION 2 — KPI CARDS
# ════════════════════════════════════════════════════════════════════

k1, k2, k3, k4, k5 = st.columns(5)
avg_vph  = int(ft["vehicle_count"].mean()) if len(ft) else 0
avg_aqi  = int(fp["AQI"].mean())           if len(fp) else 0
avg_kwh  = int(fe["energy_kwh"].mean())    if len(fe) else 0
pct_sev  = round(100 * len(ft[ft["congestion_level"]=="Severe"]) / max(len(ft),1), 1)
worst    = fp.groupby("district")["AQI"].mean().idxmax() if len(fp) else "N/A"
best     = fp.groupby("district")["AQI"].mean().idxmin() if len(fp) else "N/A"

k1.metric("Avg Traffic",       f"{avg_vph:,} veh/hr")
k2.metric("Avg AQI",           f"{avg_aqi}")
k3.metric("Avg Energy",        f"{avg_kwh:,} kWh")
k4.metric("Worst AQI District", worst)
k5.metric("Best AQI District",  best)
st.markdown("---")


# ════════════════════════════════════════════════════════════════════
# SECTION 3 — DRILL DOWN: SINGLE DISTRICT
# ════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-header">District Drill-Down — Detailed View</div>',
            unsafe_allow_html=True)

drill = st.selectbox(
    "🔍 Select any district for detailed analysis",
    options=sorted(ALL_DISTRICTS),   # ALL 31 always available here
    index=ALL_DISTRICTS.index("Bengaluru Urban"),
)

dt = df_traffic[df_traffic["district"] == drill]
dp = df_pollution[dp["district"] == drill] if False else df_pollution[df_pollution["district"] == drill]
de = df_energy[df_energy["district"] == drill]

# Apply time filters to drill-down too
def time_filter(df):
    return df[
        (df["date"] >= d_start) & (df["date"] <= d_end) &
        (df["hour"] >= hour_range[0]) & (df["hour"] <= hour_range[1])
    ]
dt = time_filter(dt)
dp = time_filter(dp)
de = time_filter(de)

region_of = KARNATAKA_DISTRICTS[drill][3]
st.markdown(f"**{drill}** &nbsp;·&nbsp; Region: *{region_of}*")

if len(dt) == 0:
    st.warning("No data for selected filters.")
else:
    # Mini KPIs
    d1, d2, d3, d4, d5 = st.columns(5)
    peak_hr = int(dt.groupby("hour")["vehicle_count"].mean().idxmax())
    d1.metric("Avg Traffic",    f"{int(dt['vehicle_count'].mean()):,} veh/hr")
    d2.metric("Avg AQI",        f"{int(dp['AQI'].mean())}")
    d3.metric("Avg Speed",      f"{dt['avg_speed_kmh'].mean():.1f} km/h")
    d4.metric("Avg Energy",     f"{int(de['energy_kwh'].mean())} kWh")
    d5.metric("Peak Hour",      f"{peak_hr:02d}:00")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"**Hourly traffic — {drill}**")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        h = dt.groupby("hour")["vehicle_count"].mean()
        ax.fill_between(h.index, h.values, alpha=0.15, color="#378ADD")
        ax.plot(h.index, h.values, color="#378ADD", lw=2.5, marker="o", ms=3)
        ax.axvspan(7.5, 10.5,  alpha=0.07, color="red",    label="Morning rush")
        ax.axvspan(16.5, 20.5, alpha=0.07, color="orange", label="Evening rush")
        ax.set_xlabel("Hour"); ax.set_ylabel("Vehicles/hr")
        ax.set_xticks(range(0,24,2)); ax.legend(fontsize=8)
        chart_style(ax, fig)
        st.pyplot(fig); plt.close()

    with col2:
        st.markdown(f"**Hourly AQI — {drill}**")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        h = dp.groupby("hour")["AQI"].mean()
        ax.fill_between(h.index, h.values, alpha=0.15, color="#D85A30")
        ax.plot(h.index, h.values, color="#D85A30", lw=2.5, marker="o", ms=3)
        ax.axhline(100, color="orange", ls="--", lw=1, label="Moderate (100)")
        ax.axhline(150, color="red",    ls="--", lw=1, label="Unhealthy (150)")
        ax.set_xlabel("Hour"); ax.set_ylabel("AQI")
        ax.set_xticks(range(0,24,2)); ax.legend(fontsize=8)
        chart_style(ax, fig)
        st.pyplot(fig); plt.close()

    col3, col4 = st.columns(2)

    with col3:
        st.markdown(f"**30-day AQI trend — {drill}**")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        daily = dp.groupby("date")["AQI"].mean().sort_index()
        roll  = daily.rolling(3, min_periods=1).mean()
        ax.fill_between(range(len(roll)), roll.values, alpha=0.15, color="#7F77DD")
        ax.plot(range(len(roll)), roll.values, color="#7F77DD", lw=2)
        ax.axhline(100, color="orange", ls="--", lw=1)
        ax.axhline(150, color="red",    ls="--", lw=1)
        ax.set_xlabel("Day"); ax.set_ylabel("AQI (3-day avg)")
        chart_style(ax, fig)
        st.pyplot(fig); plt.close()

    with col4:
        st.markdown(f"**Energy by hour — {drill}**")
        fig, ax = plt.subplots(figsize=(7, 3.5))
        h = de.groupby("hour")["energy_kwh"].mean()
        ax.bar(h.index, h.values, color="#1D9E75", alpha=0.8, width=0.7)
        ax.set_xlabel("Hour"); ax.set_ylabel("kWh")
        ax.set_xticks(range(0,24,2))
        chart_style(ax, fig)
        st.pyplot(fig); plt.close()

    # Congestion pie + bar
    st.markdown(f"**Congestion breakdown — {drill}**")
    cong = dt["congestion_level"].value_counts()
    c_colors = {"Low":"#1D9E75","Moderate":"#BA7517","High":"#D85A30","Severe":"#E24B4A"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.2))
    axes[0].bar(cong.index, cong.values,
                color=[c_colors.get(c,"#888") for c in cong.index],
                edgecolor="white", width=0.5)
    axes[0].set_ylabel("Count"); axes[0].set_facecolor("#fafafa")
    axes[0].spines[["top","right"]].set_visible(False)
    axes[1].pie(cong.values, labels=cong.index,
                colors=[c_colors.get(c,"#888") for c in cong.index],
                autopct="%1.1f%%", startangle=90,
                textprops={"fontsize":10})
    fig.patch.set_facecolor("white")
    st.pyplot(fig); plt.close()

st.markdown("---")


# ════════════════════════════════════════════════════════════════════
# SECTION 4 — TABS (State-wide comparison)
# ════════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🚗 Traffic Comparison",
    "💨 Pollution Ranking",
    "⚡ Energy Usage",
    "🤖 ML Predict",
    "📋 Raw Data",
])


# ─── TRAFFIC ──────────────────────────────────────────────────────
with tab1:
    st.subheader("Traffic — All Selected Districts")

    fig, ax = plt.subplots(figsize=(14, max(5, len(selected_districts)*0.4)))
    zone_vph = ft.groupby("district")["vehicle_count"].mean().sort_values()
    ax.barh(zone_vph.index, zone_vph.values,
            color=[traffic_color(v) for v in zone_vph.values],
            edgecolor="white", height=0.65)
    for i, v in enumerate(zone_vph.values):
        ax.text(v+15, i, f"{int(v):,}", va="center", fontsize=9)
    ax.set_xlabel("Avg Vehicles / Hour")
    chart_style(ax, fig); plt.tight_layout()
    st.pyplot(fig); plt.close()

    st.markdown("**Traffic heatmap — District × Hour**")
    pivot = ft.pivot_table(values="vehicle_count",
                           index="district", columns="hour", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(16, max(5, len(pivot)*0.38)))
    sns.heatmap(pivot, cmap="YlOrRd", ax=ax, linewidths=0.2,
                cbar_kws={"label":"Avg veh/hr"})
    ax.set_xlabel("Hour"); ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=9)
    fig.patch.set_facecolor("white"); plt.tight_layout()
    st.pyplot(fig); plt.close()


# ─── POLLUTION ────────────────────────────────────────────────────
with tab2:
    st.subheader("Pollution — All Selected Districts")
    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(7, max(5, len(selected_districts)*0.38)))
        z_aqi = fp.groupby("district")["AQI"].mean().sort_values()
        ax.barh(z_aqi.index, z_aqi.values,
                color=[aqi_color(v) for v in z_aqi.values],
                edgecolor="white", height=0.65)
        ax.axvline(100, color="orange", ls="--", lw=1)
        ax.axvline(150, color="red",    ls="--", lw=1)
        ax.set_xlabel("Avg AQI")
        chart_style(ax, fig); plt.tight_layout()
        st.pyplot(fig); plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(7, max(5, len(selected_districts)*0.38)))
        z_pm = fp.groupby("district")[["PM2_5","PM10"]].mean().sort_values("PM2_5")
        y = np.arange(len(z_pm))
        ax.barh(y-0.2, z_pm["PM2_5"], 0.38, label="PM2.5",
                color="#378ADD", edgecolor="white")
        ax.barh(y+0.2, z_pm["PM10"],  0.38, label="PM10",
                color="#7F77DD", edgecolor="white")
        ax.set_yticks(y); ax.set_yticklabels(z_pm.index, fontsize=9)
        ax.set_xlabel("µg/m³"); ax.legend()
        chart_style(ax, fig); plt.tight_layout()
        st.pyplot(fig); plt.close()

    st.markdown("**AQI Heatmap — District × Hour**")
    pivot_aqi = fp.pivot_table(values="AQI",
                               index="district", columns="hour", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(16, max(5, len(pivot_aqi)*0.38)))
    sns.heatmap(pivot_aqi, cmap="RdYlGn_r", ax=ax, linewidths=0.2,
                cbar_kws={"label":"Avg AQI"})
    ax.set_xlabel("Hour"); ax.set_ylabel("")
    ax.tick_params(axis="y", labelsize=9)
    fig.patch.set_facecolor("white"); plt.tight_layout()
    st.pyplot(fig); plt.close()


# ─── ENERGY ───────────────────────────────────────────────────────
with tab3:
    st.subheader("Energy — All Selected Districts")

    fig, ax = plt.subplots(figsize=(14, max(5, len(selected_districts)*0.4)))
    e_dist = fe.groupby("district")["energy_kwh"].mean().sort_values()
    ax.barh(e_dist.index, e_dist.values,
            color="#1D9E75", alpha=0.85, edgecolor="white", height=0.65)
    for i, v in enumerate(e_dist.values):
        ax.text(v+3, i, f"{int(v):,}", va="center", fontsize=9)
    ax.set_xlabel("Avg kWh per Hour")
    chart_style(ax, fig); plt.tight_layout()
    st.pyplot(fig); plt.close()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Energy by region**")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        e_reg = fe.groupby("region")["energy_kwh"].mean().sort_values(ascending=False)
        ax.bar(e_reg.index, e_reg.values,
               color=PALETTE[:len(e_reg)], edgecolor="white", width=0.5)
        ax.set_ylabel("Avg kWh")
        chart_style(ax, fig); plt.tight_layout()
        st.pyplot(fig); plt.close()

    with col2:
        st.markdown("**Weekday vs Weekend — state average**")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        fe["day_type"] = fe["is_weekend"].map({0:"Weekday",1:"Weekend"})
        for dtype, color in [("Weekday","#378ADD"),("Weekend","#D85A30")]:
            s = fe[fe["day_type"]==dtype].groupby("hour")["energy_kwh"].mean()
            ax.plot(s.index, s.values, label=dtype, color=color, lw=2)
        ax.set_xlabel("Hour"); ax.set_ylabel("Avg kWh")
        ax.set_xticks(range(0,24,2)); ax.legend()
        chart_style(ax, fig); plt.tight_layout()
        st.pyplot(fig); plt.close()


# ─── ML PREDICT ───────────────────────────────────────────────────
with tab4:
    st.subheader("ML Prediction — Any District, Any Time")

    m1, m2, m3 = st.columns(3)
    m1.metric("Congestion Accuracy", f"{clf_acc*100:.1f}%")
    m2.metric("AQI Model R²",        f"{reg_r2:.3f}")
    m3.metric("AQI MAE",             f"{reg_mae:.1f} pts")

    st.markdown("---")
    st.markdown("### 🔮 Make a Prediction")

    c1, c2, c3 = st.columns(3)
    pred_dist = c1.selectbox("District", sorted(ALL_DISTRICTS), key="pred_dist")
    pred_hour = c2.slider("Hour of Day", 0, 23, 9, key="pred_hour")
    pred_dow  = c3.selectbox("Day of Week",
                              ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"],
                              key="pred_dow")
    dow_map = {"Mon":0,"Tue":1,"Wed":2,"Thu":3,"Fri":4,"Sat":5,"Sun":6}
    is_we   = int(dow_map[pred_dow] >= 5)

    try:
        d_enc     = le_dist.transform([pred_dist])[0]
        cong_pred = le_cong.inverse_transform(
            clf.predict([[pred_hour, dow_map[pred_dow], is_we, d_enc]])
        )[0]
        vph_est   = df_traffic[
            (df_traffic["district"]==pred_dist) &
            (df_traffic["hour"]==pred_hour)
        ]["vehicle_count"].median()
        if np.isnan(vph_est): vph_est = 1200
        aqi_pred = max(0, reg.predict(
            [[pred_hour, dow_map[pred_dow], is_we, d_enc, vph_est]]
        )[0])
    except Exception:
        cong_pred, aqi_pred = "N/A", 0

    cc = {"Low":"#1D9E75","Moderate":"#BA7517","High":"#D85A30","Severe":"#E24B4A"}
    ac = aqi_color(aqi_pred)
    est_kwh = int(
        KARNATAKA_DISTRICTS.get(pred_dist, (0,0,1000,0))[2]
        * ENERGY_CURVE[pred_hour]
        * (0.85 if is_we else 1.0)
    )

    r1, r2c, r3c = st.columns(3)
    for col, label, val, color in [
        (r1,  "Predicted Congestion", cong_pred,      cc.get(cong_pred,"#333")),
        (r2c, "Predicted AQI",        int(aqi_pred),  ac),
        (r3c, "Est. Energy (kWh)",    est_kwh,        "#378ADD"),
    ]:
        col.markdown(f"""
        <div style='background:white;border-radius:12px;padding:20px;
                    border:1px solid #e2e8f0;text-align:center;'>
          <p style='color:#888;font-size:12px;margin:0 0 6px;'>{label}</p>
          <p style='font-size:28px;font-weight:700;color:{color};margin:0 0 6px;'>{val}</p>
          <p style='color:#aaa;font-size:11px;margin:0;'>{pred_dist} · {pred_hour:02d}:00 · {pred_dow}</p>
        </div>""", unsafe_allow_html=True)


# ─── RAW DATA ─────────────────────────────────────────────────────
with tab5:
    st.subheader("Raw Data Explorer")
    ds = st.radio("Dataset", ["Traffic","Pollution","Energy"], horizontal=True)
    df_show = {"Traffic":ft, "Pollution":fp, "Energy":fe}[ds]
    st.markdown(f"**{len(df_show):,} rows** across **{df_show['district'].nunique()} districts**")
    st.dataframe(
        df_show.drop(columns=["timestamp"], errors="ignore").head(1000),
        use_container_width=True, height=380,
    )
    st.download_button(
        f"⬇ Download {ds} CSV",
        data=df_show.to_csv(index=False).encode("utf-8"),
        file_name=f"karnataka_{ds.lower()}.csv",
        mime="text/csv",
    )

# ── Footer ─────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#aaa;font-size:12px;'>"
    "Karnataka Smart City Analytics &nbsp;·&nbsp; 31 Districts &nbsp;·&nbsp; "
    "Streamlit + Scikit-learn &nbsp;·&nbsp; Final Year Project"
    "</p>",
    unsafe_allow_html=True,
)
