"""
Customer Segments Explorer
Streamlit version of the "Customer Personality Analysis" notebook.
Run:  streamlit run app.py
"""
import io
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Page + design tokens
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Customer Segments Explorer",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

PINE = "#0F3D3E"      # headings, dark surfaces
LEAF = "#0F6B5C"      # primary accent
MANGO = "#F2A541"     # highlight
BERRY = "#B5395A"     # contrast
SKY = "#3E7CB1"       # contrast
SAND = "#E9EEEA"      # borders / grids
INK = "#14302B"       # text
COLORWAY = [LEAF, MANGO, BERRY, SKY, "#7A5C99", "#5E9E5A", "#D2693C", "#8A8F94"]

CURRENT_YEAR = date.today().year
FEATURES = ["Age", "Income", "Total_Spending", "Total_Children"]
PRODUCTS = {
    "MntWines": "Wine",
    "MntMeatProducts": "Meat",
    "MntGoldProds": "Gold products",
    "MntFishProducts": "Fish",
    "MntSweetProducts": "Sweets",
    "MntFruits": "Fruits",
}
CAMPAIGNS = ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4", "AcceptedCmp5"]

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {{ font-family: 'Plus Jakarta Sans', sans-serif; color: {INK}; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1280px; }}
#MainMenu, footer {{ visibility: hidden; }}

h1, h2, h3 {{ font-family: 'Fraunces', serif !important; color: {PINE}; letter-spacing: -0.01em; }}

/* Hero */
.hero {{
  background: {PINE};
  border-radius: 20px;
  padding: 2.2rem 2.4rem;
  margin-bottom: 1.4rem;
  position: relative;
  overflow: hidden;
}}
.hero h1 {{ color: #F6F8F5 !important; font-size: 2.5rem; margin: 0 0 .5rem 0; line-height: 1.1; }}
.hero p  {{ color: #BFD4CD; font-size: 1.05rem; margin: 0; max-width: 640px; line-height: 1.55; }}
.hero .dots {{ position:absolute; right: 2rem; top: 50%; transform: translateY(-50%); display:flex; gap:10px; }}
.hero .dots span {{ width: 46px; height: 46px; border-radius: 50%; display:block; }}

/* KPI cards */
.kpi {{
  background: #fff; border: 1px solid {SAND}; border-radius: 14px;
  padding: 1rem 1.15rem;
}}
.kpi .label {{ font-size: .82rem; color: #5B7771; font-weight: 500; }}
.kpi .value {{ font-family: 'Fraunces', serif; font-size: 1.85rem; font-weight: 700; color: {PINE}; line-height: 1.2; margin-top: .15rem; }}
.kpi .sub   {{ font-size: .78rem; color: #7D948E; margin-top: .1rem; }}

/* Segment cards */
.seg {{
  background: #fff; border: 1px solid {SAND}; border-radius: 14px;
  padding: 1.1rem 1.2rem; height: 100%;
}}
.seg .name {{ font-weight: 700; font-size: 1.05rem; color: {PINE}; display:flex; align-items:center; gap:.5rem; }}
.seg .dot  {{ width: 12px; height: 12px; border-radius: 50%; display:inline-block; }}
.seg .meta {{ font-size: .82rem; color: #5B7771; margin: .35rem 0 .6rem 0; }}
.seg .row  {{ display:flex; justify-content:space-between; font-size:.88rem; padding:.18rem 0; border-top: 1px dashed {SAND}; }}
.seg .row b {{ color: {PINE}; }}
.seg .tip  {{ font-size: .84rem; margin-top: .6rem; color: {INK}; line-height: 1.45; }}

/* Result banner on Predict tab */
.result {{
  border-radius: 16px; padding: 1.4rem 1.6rem; color: #fff;
}}
.result h2 {{ color: #fff !important; margin: 0 0 .3rem 0; }}
.result p  {{ margin: 0; opacity: .92; line-height: 1.5; }}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{ gap: .35rem; border-bottom: 1px solid {SAND}; }}
.stTabs [data-baseweb="tab"] {{ border-radius: 10px 10px 0 0; padding: .6rem 1rem; font-weight: 600; }}

/* Sidebar */
section[data-testid="stSidebar"] {{ background: #fff; border-right: 1px solid {SAND}; }}
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {{ font-size: 1.05rem; }}

.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {{
  border-radius: 10px; font-weight: 600;
}}

@media (max-width: 760px) {{
  .hero {{ padding: 1.5rem; }}
  .hero h1 {{ font-size: 1.8rem; }}
  .hero .dots {{ display: none; }}
}}
</style>
""",
    unsafe_allow_html=True,
)


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=8, t=56, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color=INK, size=13),
        colorway=COLORWAY,
        title=dict(font=dict(family="Fraunces, serif", size=19, color=PINE), x=0, xanchor="left"),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font_family="Plus Jakarta Sans, sans-serif"),
    )
    fig.update_xaxes(gridcolor=SAND, zeroline=False, linecolor=SAND)
    fig.update_yaxes(gridcolor=SAND, zeroline=False, linecolor=SAND)
    return fig


# ----------------------------------------------------------------------------
# Data layer (same steps as the notebook)
# ----------------------------------------------------------------------------
REQUIRED = (
    ["Year_Birth", "Income", "Dt_Customer", "Marital_Status", "Education", "Kidhome", "Teenhome"]
    + list(PRODUCTS.keys())
)


@st.cache_data(show_spinner=False)
def read_table(raw: bytes) -> pd.DataFrame:
    # sep=None lets pandas detect tab vs comma automatically
    return pd.read_csv(io.BytesIO(raw), sep=None, engine="python")


@st.cache_data(show_spinner=False)
def make_demo_data(n: int = 2200, seed: int = 7) -> pd.DataFrame:
    """Synthetic data with the same columns - only for trying the app."""
    rng = np.random.default_rng(seed)
    income = np.clip(rng.normal(52000, 21000, n), 6000, 160000).round()
    kid = rng.choice([0, 1, 2], n, p=[0.58, 0.37, 0.05])
    teen = rng.choice([0, 1, 2], n, p=[0.52, 0.45, 0.03])
    base = (income / 52000) ** 1.6 * 520 * (1 - 0.18 * (kid + teen))
    df = pd.DataFrame(
        {
            "Year_Birth": rng.integers(1945, 2000, n),
            "Education": rng.choice(["Graduation", "PhD", "Master", "2n Cycle", "Basic"], n, p=[0.5, 0.2, 0.17, 0.09, 0.04]),
            "Marital_Status": rng.choice(["Married", "Together", "Single", "Divorced", "Widow"], n, p=[0.38, 0.26, 0.22, 0.1, 0.04]),
            "Income": income,
            "Kidhome": kid,
            "Teenhome": teen,
            "Dt_Customer": pd.to_datetime("2012-07-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D"),
        }
    )
    df["Dt_Customer"] = df["Dt_Customer"].dt.strftime("%d-%m-%Y")
    shares = {"MntWines": 0.45, "MntFruits": 0.04, "MntMeatProducts": 0.27, "MntFishProducts": 0.06, "MntSweetProducts": 0.04, "MntGoldProds": 0.07}
    for col, s in shares.items():
        df[col] = np.clip(rng.gamma(1.5, base * s / 1.5 + 1), 0, 1700).round()
    p_acc = np.clip(income / 400000, 0.01, 0.4)
    for c in CAMPAIGNS:
        df[c] = (rng.random(n) < p_acc * 0.45).astype(int)
    df["Response"] = (rng.random(n) < p_acc * 0.7).astype(int)
    return df


@st.cache_data(show_spinner=False)
def clean_and_engineer(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["Income"] = df["Income"].fillna(df["Income"].median())
    df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"], format="%d-%m-%Y", errors="coerce")
    df["Age"] = CURRENT_YEAR - df["Year_Birth"]
    df = df[(df["Age"] < 100) & (df["Income"] < 200000)].copy()

    df["Total_Spending"] = df[list(PRODUCTS.keys())].sum(axis=1)
    df["Total_Children"] = df["Kidhome"] + df["Teenhome"]
    df["Living_Status"] = df["Marital_Status"].replace(
        {"Married": "Partner", "Together": "Partner", "Single": "Alone", "Divorced": "Alone",
         "Widow": "Alone", "Alone": "Alone", "Absurd": "Alone", "YOLO": "Alone"}
    )
    df["Education_Level"] = df["Education"].replace(
        {"Graduation": "Graduate", "PhD": "Postgraduate", "Master": "Postgraduate",
         "2n Cycle": "Undergraduate", "Basic": "Undergraduate"}
    )
    present = [c for c in CAMPAIGNS if c in df.columns]
    df["Any_Campaign_Accepted"] = (df[present].sum(axis=1) > 0).astype(int) if present else 0
    return df.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def fit_segments(df: pd.DataFrame, k: int):
    X = df[FEATURES]
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(Xs)
    labels = km.labels_
    score = silhouette_score(Xs, labels)
    return scaler, km, labels, score


@st.cache_data(show_spinner=False)
def silhouette_curve(df: pd.DataFrame) -> pd.DataFrame:
    Xs = StandardScaler().fit_transform(df[FEATURES])
    rows = []
    for k in range(2, 9):
        lab = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xs)
        rows.append({"Segments (k)": k, "Silhouette score": silhouette_score(Xs, lab)})
    return pd.DataFrame(rows)


def describe_segments(profile: pd.DataFrame) -> dict:
    """Give every cluster a readable name, colour and a marketing tip."""
    order = profile["Total_Spending"].sort_values(ascending=False).index.tolist()
    k = len(order)
    info, used = {}, set()
    for rank, cid in enumerate(order):
        if rank == 0:
            tier, emoji = "Big spenders", "💎"
            tip = "Your best customers. Offer loyalty rewards, early access to premium products and personal offers."
        elif rank == k - 1:
            tier, emoji = "Budget shoppers", "🏷️"
            tip = "Price-sensitive. Use discounts, bundles and entry-level products to raise basket size slowly."
        else:
            tier, emoji = "Steady shoppers", "🛍️"
            tip = "Reliable middle. Cross-sell categories they rarely buy and nudge them up with targeted campaigns."
        fam = "families" if profile.loc[cid, "Total_Children"] >= 1.3 else "few kids"
        name = f"{tier} · {fam}"
        if name in used:
            name = f"{name} ({rank + 1})"
        used.add(name)
        info[cid] = {"name": name, "emoji": emoji, "tip": tip, "color": COLORWAY[rank % len(COLORWAY)]}
    return info


def kpi(label: str, value: str, sub: str = "") -> str:
    return f'<div class="kpi"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>'


# ----------------------------------------------------------------------------
# Sidebar: data source
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🛒 Customer Segments")
    st.caption("Explore who your customers are and how they shop.")

    st.markdown("### 1 · Data")
    up = st.file_uploader("Upload marketing_campaign.csv", type=["csv", "tsv", "txt"],
                          help="Tab- or comma-separated file with the original Kaggle columns.")
    use_demo = st.toggle("Use demo data", value=False,
                         help="Synthetic data so you can try the app without a file.")

raw = None
source_note = ""
if up is not None:
    raw = read_table(up.getvalue())
    source_note = f"Uploaded file · {up.name}"
elif Path("marketing_campaign.csv").exists():
    raw = read_table(Path("marketing_campaign.csv").read_bytes())
    source_note = "Bundled file · marketing_campaign.csv"
elif use_demo:
    raw = make_demo_data()
    source_note = "Demo data (synthetic, not real customers)"

# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
st.markdown(
    f"""
<div class="hero">
  <h1>Know your customers,<br>group by group.</h1>
  <p>See how income, age and family size shape spending, which campaigns worked,
     and which segment a new customer belongs to.</p>
  <div class="dots"><span style="background:{LEAF}"></span><span style="background:{MANGO}"></span><span style="background:{BERRY}"></span><span style="background:{SKY}"></span></div>
</div>
""",
    unsafe_allow_html=True,
)

if raw is None:
    st.info("**Start here:** upload `marketing_campaign.csv` in the sidebar, or switch on **Use demo data** to try the app.")
    st.stop()

missing = [c for c in REQUIRED if c not in raw.columns]
if missing:
    st.error(f"This file is missing columns: {', '.join(missing)}. Please upload the original marketing_campaign.csv.")
    st.stop()

data = clean_and_engineer(raw)

# ----------------------------------------------------------------------------
# Sidebar: filters + model settings
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 2 · Segments")
    k = st.slider("Number of segments", 2, 8, 4, help="The notebook uses 4.")

    st.markdown("### 3 · Filters")
    age_lo, age_hi = int(data["Age"].min()), int(data["Age"].max())
    ages = st.slider("Age", age_lo, age_hi, (age_lo, age_hi))
    inc_lo, inc_hi = int(data["Income"].min()), int(data["Income"].max())
    incomes = st.slider("Income ($)", inc_lo, inc_hi, (inc_lo, inc_hi), step=1000)
    edu_opts = sorted(data["Education_Level"].unique())
    edu = st.multiselect("Education", edu_opts, default=edu_opts)
    liv_opts = sorted(data["Living_Status"].unique())
    liv = st.multiselect("Living status", liv_opts, default=liv_opts)
    st.caption(source_note)

scaler, km, labels, sil = fit_segments(data, k)
data = data.assign(Cluster=labels)
profile_all = data.groupby("Cluster")[FEATURES].mean()
seg = describe_segments(profile_all)
data["Segment"] = data["Cluster"].map(lambda c: seg[c]["name"])
seg_colors = {seg[c]["name"]: seg[c]["color"] for c in seg}

mask = (
    data["Age"].between(*ages)
    & data["Income"].between(*incomes)
    & data["Education_Level"].isin(edu)
    & data["Living_Status"].isin(liv)
)
view = data[mask]
if view.empty:
    st.warning("No customers match these filters. Widen the age or income range, or select more groups.")
    st.stop()

# ----------------------------------------------------------------------------
# KPIs
# ----------------------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.markdown(kpi("Customers", f"{len(view):,}", f"of {len(data):,} after cleaning"), unsafe_allow_html=True)
c2.markdown(kpi("Average income", f"${view['Income'].mean():,.0f}", "per year"), unsafe_allow_html=True)
c3.markdown(kpi("Average spending", f"${view['Total_Spending'].mean():,.0f}", "across all products"), unsafe_allow_html=True)
c4.markdown(kpi("Average age", f"{view['Age'].mean():.0f}", "years"), unsafe_allow_html=True)
c5.markdown(kpi("Accepted a campaign", f"{view['Any_Campaign_Accepted'].mean() * 100:.1f}%", "at least one of 5"), unsafe_allow_html=True)
st.write("")

tab_over, tab_camp, tab_seg, tab_pred, tab_data = st.tabs(
    ["Overview", "Campaigns", "Segments", "Find a segment", "Data"]
)

# ----------------------------------------------------------------------------
# Overview
# ----------------------------------------------------------------------------
with tab_over:
    a, b = st.columns(2)
    with a:
        fig = px.histogram(view, x="Income", nbins=30, marginal="box", title="How much do customers earn?",
                           color_discrete_sequence=[LEAF])
        fig.update_layout(bargap=0.04)
        fig.update_xaxes(title="Yearly income ($)")
        fig.update_yaxes(title="Customers")
        st.plotly_chart(style_fig(fig, 400), width="stretch")
    with b:
        avg = view[list(PRODUCTS.keys())].mean().rename(index=PRODUCTS).sort_values()
        fig = go.Figure(go.Bar(x=avg.values, y=avg.index, orientation="h",
                               marker_color=[LEAF if v != avg.max() else MANGO for v in avg.values],
                               text=[f"${v:,.0f}" for v in avg.values], textposition="outside",
                               hovertemplate="%{y}: $%{x:,.1f}<extra></extra>"))
        fig.update_layout(title="What do they buy? Average spend per customer")
        fig.update_xaxes(title="Average spend ($)", range=[0, avg.max() * 1.18])
        st.plotly_chart(style_fig(fig, 400), width="stretch")

    color_by = st.radio("Colour the scatter by", ["Education_Level", "Living_Status", "Segment"],
                        horizontal=True, format_func=lambda s: s.replace("_", " "))
    cmap = seg_colors if color_by == "Segment" else None
    fig = px.scatter(view, x="Income", y="Total_Spending", color=color_by, opacity=0.65,
                     color_discrete_map=cmap, title="Income vs total spending",
                     hover_data={"Age": True, "Total_Children": True})
    slope, intercept = np.polyfit(view["Income"], view["Total_Spending"], 1)
    xs = np.linspace(view["Income"].min(), view["Income"].max(), 50)
    fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name="Trend",
                             line=dict(color=BERRY, width=3, dash="dash")))
    fig.update_xaxes(title="Yearly income ($)")
    fig.update_yaxes(title="Total spending ($)")
    st.plotly_chart(style_fig(fig, 460), width="stretch")
    corr = view["Income"].corr(view["Total_Spending"])
    st.caption(f"Correlation between income and spending: **{corr:.2f}**. Higher income usually goes with higher spending.")

# ----------------------------------------------------------------------------
# Campaigns
# ----------------------------------------------------------------------------
with tab_camp:
    present = [c for c in CAMPAIGNS if c in view.columns]
    if not present:
        st.info("This file has no AcceptedCmp columns.")
    else:
        counts = view[present].sum()
        rates = view[present].mean() * 100
        names = [f"Campaign {i + 1}" for i in range(len(present))]
        a, b = st.columns([3, 2])
        with a:
            fig = go.Figure(go.Bar(x=names, y=counts.values, marker_color=[MANGO if v == counts.max() else LEAF for v in counts.values],
                                   text=[f"{v:,}" for v in counts.values], textposition="outside",
                                   customdata=rates.values, hovertemplate="%{x}: %{y} customers (%{customdata:.1f}%)<extra></extra>"))
            fig.update_layout(title="How many customers said yes to each campaign?")
            fig.update_yaxes(title="Customers who accepted", range=[0, counts.max() * 1.2 + 1])
            st.plotly_chart(style_fig(fig, 400), width="stretch")
        with b:
            best = names[int(np.argmax(counts.values))]
            st.markdown(f"#### Best campaign: {best}")
            st.write(f"It was accepted by **{counts.max():,}** customers "
                     f"(**{rates.max():.1f}%** of the current selection).")
            st.write(f"Overall, **{view['Any_Campaign_Accepted'].mean() * 100:.1f}%** of customers accepted at least one offer.")
            if "Response" in view.columns:
                st.write(f"The most recent campaign was accepted by **{view['Response'].mean() * 100:.1f}%**.")

        by_seg = (view.groupby("Segment")["Any_Campaign_Accepted"].mean() * 100).sort_values()
        fig = go.Figure(go.Bar(x=by_seg.values, y=by_seg.index, orientation="h",
                               marker_color=[seg_colors[s] for s in by_seg.index],
                               text=[f"{v:.1f}%" for v in by_seg.values], textposition="outside"))
        fig.update_layout(title="Which segment responds most to campaigns?")
        fig.update_xaxes(title="Accepted at least one campaign (%)", range=[0, max(by_seg.max() * 1.2, 5)])
        st.plotly_chart(style_fig(fig, 340), width="stretch")

# ----------------------------------------------------------------------------
# Segments
# ----------------------------------------------------------------------------
with tab_seg:
    q = "strong" if sil >= 0.5 else "reasonable" if sil >= 0.25 else "weak"
    st.markdown(
        f"The model split customers into **{k} segments** using age, income, total spending and number of children. "
        f"Silhouette score: **{sil:.2f}** ({q} separation)."
    )

    profile = view.groupby("Cluster")[FEATURES].mean()
    sizes = view["Cluster"].value_counts()
    spend_rank = profile["Total_Spending"].sort_values(ascending=False).index
    cols = st.columns(min(len(spend_rank), 4))
    for i, cid in enumerate(spend_rank):
        s = seg[cid]
        with cols[i % len(cols)]:
            st.markdown(
                f"""<div class="seg">
  <div class="name"><span class="dot" style="background:{s['color']}"></span>{s['emoji']} {s['name']}</div>
  <div class="meta">{sizes.get(cid, 0):,} customers · {sizes.get(cid, 0) / len(view) * 100:.0f}% of selection</div>
  <div class="row"><span>Avg income</span><b>${profile.loc[cid, 'Income']:,.0f}</b></div>
  <div class="row"><span>Avg spending</span><b>${profile.loc[cid, 'Total_Spending']:,.0f}</b></div>
  <div class="row"><span>Avg age</span><b>{profile.loc[cid, 'Age']:.0f}</b></div>
  <div class="row"><span>Avg children</span><b>{profile.loc[cid, 'Total_Children']:.1f}</b></div>
  <div class="tip">{s['tip']}</div>
</div>""",
                unsafe_allow_html=True,
            )
            st.write("")

    a, b = st.columns(2)
    with a:
        fig = px.scatter(view, x="Income", y="Total_Spending", color="Segment", color_discrete_map=seg_colors,
                         opacity=0.7, title="Segments on income and spending",
                         hover_data={"Age": True, "Total_Children": True})
        fig.update_xaxes(title="Yearly income ($)")
        fig.update_yaxes(title="Total spending ($)")
        fig.update_layout(legend=dict(orientation="h", y=-0.2, title=""))
        st.plotly_chart(style_fig(fig, 470), width="stretch")
    with b:
        norm = (profile - profile.min()) / (profile.max() - profile.min()).replace(0, 1)
        theta = ["Age", "Income", "Spending", "Children"]
        fig = go.Figure()
        for cid in norm.index:
            vals = norm.loc[cid, FEATURES].tolist()
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=theta + theta[:1], fill="toself",
                                          name=seg[cid]["name"], line=dict(color=seg[cid]["color"], width=2), opacity=0.55))
        fig.update_layout(title="Segment fingerprints (0 = lowest segment, 1 = highest)",
                          polar=dict(radialaxis=dict(range=[0, 1], gridcolor=SAND), angularaxis=dict(gridcolor=SAND)),
                          legend=dict(orientation="h", y=-0.2))
        st.plotly_chart(style_fig(fig, 470), width="stretch")

    with st.expander("Is 4 the right number of segments?"):
        curve = silhouette_curve(data)
        fig = px.line(curve, x="Segments (k)", y="Silhouette score", markers=True,
                      title="Silhouette score for each number of segments", color_discrete_sequence=[LEAF])
        fig.add_vline(x=k, line_dash="dash", line_color=MANGO, annotation_text="your choice")
        st.plotly_chart(style_fig(fig, 320), width="stretch")
        st.caption("A higher score means the groups are more clearly separated.")

# ----------------------------------------------------------------------------
# Find a segment (prediction)
# ----------------------------------------------------------------------------
with tab_pred:
    st.markdown("### Which segment does a customer belong to?")
    st.caption("Enter the customer's details and the model will place them in the closest segment.")
    with st.form("predict"):
        f1, f2 = st.columns(2)
        with f1:
            p_age = st.slider("Age", 18, 99, 45)
            p_inc = st.number_input("Yearly income ($)", min_value=0, max_value=200000, value=int(data["Income"].median()), step=1000)
        with f2:
            p_spend = st.number_input("Total spending ($)", min_value=0, max_value=3000, value=int(data["Total_Spending"].median()), step=50,
                                      help="Sum of everything they spent on wine, fruit, meat, fish, sweets and gold.")
            p_kids = st.slider("Children at home (kids + teens)", 0, 5, 1)
        go_btn = st.form_submit_button("Find segment", type="primary", width="stretch")

    if go_btn:
        x = pd.DataFrame([[p_age, p_inc, p_spend, p_kids]], columns=FEATURES)
        cid = int(km.predict(scaler.transform(x))[0])
        s = seg[cid]
        st.markdown(
            f"""<div class="result" style="background:{s['color'] if s['color'] != MANGO else '#C9821F'}">
  <h2>{s['emoji']} {s['name']}</h2>
  <p>{s['tip']}</p>
</div>""",
            unsafe_allow_html=True,
        )
        st.write("")
        comp = pd.DataFrame({
            "This customer": [p_age, p_inc, p_spend, p_kids],
            "Segment average": profile_all.loc[cid, FEATURES].values,
        }, index=["Age", "Income ($)", "Total spending ($)", "Children"])
        comp["Segment average"] = comp["Segment average"].round(1)
        st.dataframe(comp, width="stretch")

# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
with tab_data:
    show = ["Segment", "Age", "Income", "Total_Spending", "Total_Children", "Education_Level", "Living_Status", "Any_Campaign_Accepted"]
    st.dataframe(view[show].rename(columns=lambda c: c.replace("_", " ")), width="stretch", height=420, hide_index=True)
    st.download_button("Download segmented data (CSV)", view.drop(columns=["Cluster"]).to_csv(index=False).encode("utf-8"),
                       file_name="customers_with_segments.csv", mime="text/csv")
    st.caption(f"Cleaning: missing income filled with the median; ages under 100 and income under $200,000 kept. Age is calculated for {CURRENT_YEAR}.")
