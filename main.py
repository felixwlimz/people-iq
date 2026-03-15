import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ══════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════
st.set_page_config(
    page_title="PeopleIQ — HR Predictive System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ══════════════════════════════════════════
# DESIGN TOKENS  (light editorial theme)
# ══════════════════════════════════════════
FD = "DM Serif Display"   # display font
FB = "Jost"               # body font

C_BG      = "#F7F5F0"
C_SURFACE = "#FFFFFF"
C_BORDER  = "#E4E0D8"
C_MUTED   = "#C8C3B8"
C_INK     = "#1C1A17"
C_SUB     = "#7A7060"

# per-module accents
C_ATTRITION   = "#C0392B"   # deep red
C_PERFORMANCE = "#1A6B8A"   # steel blue
C_PROMOTION   = "#1D7A4F"   # forest green
C_BURNOUT     = "#B5590A"   # amber-burnt

ACCENT = {
    "attrition":   C_ATTRITION,
    "performance": C_PERFORMANCE,
    "promotion":   C_PROMOTION,
    "burnout":     C_BURNOUT,
}

def plotly_base(accent=C_ATTRITION):
    return dict(
        paper_bgcolor=C_SURFACE,
        plot_bgcolor="#FAFAF8",
        font=dict(family=FB, color=C_SUB, size=12),
        margin=dict(l=16, r=16, t=48, b=16),
        xaxis=dict(gridcolor=C_BORDER, showgrid=True, zeroline=False, linecolor=C_BORDER),
        yaxis=dict(gridcolor=C_BORDER, showgrid=True, zeroline=False, linecolor=C_BORDER),
    )

# ══════════════════════════════════════════
# CSS
# ══════════════════════════════════════════
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=Jost:wght@300;400;500;600&display=swap');

*, html, body, [class*="css"] {{
    font-family: '{FB}', sans-serif;
    box-sizing: border-box;
}}

.stApp {{ background: {C_BG}; color: {C_INK}; }}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
    background: {C_SURFACE} !important;
    border-right: 1px solid {C_BORDER};
}}
section[data-testid="stSidebar"] * {{ color: {C_INK} !important; }}
section[data-testid="stSidebar"] [data-baseweb="select"] > div {{
    background: {C_BG} !important;
    border-color: {C_BORDER} !important;
    border-radius: 8px !important;
}}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {{
    background: {C_BG};
    border: 1px solid {C_BORDER};
    border-radius: 10px;
    padding: 3px;
    gap: 2px;
}}
.stTabs [data-baseweb="tab"] {{
    background: transparent;
    color: {C_SUB};
    border-radius: 8px;
    font-family: '{FB}', sans-serif;
    font-weight: 500;
    font-size: 0.82rem;
    padding: 0.38rem 1rem;
}}
.stTabs [aria-selected="true"] {{
    background: {C_INK} !important;
    color: white !important;
}}

/* ── Widgets ── */
[data-baseweb="select"] > div {{
    background: {C_SURFACE} !important;
    border-color: {C_BORDER} !important;
    border-radius: 8px !important;
    color: {C_INK} !important;
}}
.stSlider > div {{ color: {C_INK} !important; }}
.stDataFrame {{
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid {C_BORDER} !important;
}}

/* ── Buttons ── */
.stButton > button {{
    background: {C_INK} !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: '{FB}', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.84rem !important;
    padding: 0.52rem 1.5rem !important;
    letter-spacing: 0.04em !important;
}}
.stButton > button:hover {{ opacity: 0.82 !important; }}

/* ── Component classes ── */
.kpi-card {{
    background: {C_SURFACE};
    border: 1px solid {C_BORDER};
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 0.75rem;
}}
.kpi-label {{
    font-family: '{FB}', sans-serif;
    font-size: 0.67rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: {C_SUB};
    margin-bottom: 0.25rem;
}}
.kpi-value {{
    font-family: '{FD}', serif;
    font-size: 2rem;
    font-weight: 400;
    color: {C_INK};
    line-height: 1;
}}
.kpi-sub {{
    font-family: '{FB}', sans-serif;
    font-size: 0.74rem;
    color: {C_MUTED};
    margin-top: 0.28rem;
}}

.section-eyebrow {{
    font-family: '{FB}', sans-serif;
    font-size: 0.67rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    margin-bottom: 0.35rem;
}}
.section-title {{
    font-family: '{FD}', serif;
    font-size: 1.9rem;
    font-weight: 400;
    color: {C_INK};
    line-height: 1.2;
    margin-bottom: 0.3rem;
}}
.section-desc {{
    font-family: '{FB}', sans-serif;
    font-size: 0.88rem;
    color: {C_SUB};
    margin-bottom: 1.3rem;
}}

.pill {{
    display: inline-block;
    border-radius: 100px;
    padding: 0.18rem 0.7rem;
    font-family: '{FB}', sans-serif;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.06em;
}}

.result-box {{
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    margin-top: 1rem;
    border: 1px solid;
}}

.emp-card {{
    background: {C_SURFACE};
    border: 1px solid {C_BORDER};
    border-radius: 12px;
    padding: 0.85rem 1.1rem;
    margin-bottom: 0.45rem;
}}

hr.rule {{
    border: none;
    border-top: 1px solid {C_BORDER};
    margin: 1.3rem 0 1.5rem;
}}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════
# SYNTHETIC DATA GENERATOR
# ══════════════════════════════════════════
@st.cache_data
def generate_hr_data(n=1000):
    np.random.seed(2024)

    depts       = ["Engineering", "Sales", "Marketing", "Operations", "Finance", "HR", "Product"]
    levels      = ["Junior", "Mid", "Senior", "Lead", "Manager", "Director"]
    genders     = ["Male", "Female", "Non-binary"]
    edu         = ["High School", "Diploma", "Bachelor", "Master", "PhD"]
    job_roles   = {
        "Engineering": ["Software Engineer", "Data Engineer", "DevOps", "QA Engineer"],
        "Sales":       ["Account Executive", "Sales Rep", "BDR", "Regional Manager"],
        "Marketing":   ["Marketing Analyst", "Content Strategist", "Growth Manager", "Brand Lead"],
        "Operations":  ["Ops Analyst", "Supply Chain", "Project Manager", "Coordinator"],
        "Finance":     ["Financial Analyst", "Accountant", "Controller", "CFO Staff"],
        "HR":          ["HR Generalist", "Recruiter", "L&D Specialist", "HRBP"],
        "Product":     ["Product Manager", "UX Designer", "Product Analyst", "Scrum Master"],
    }

    dept_arr   = np.random.choice(depts, n, p=[0.22, 0.18, 0.12, 0.16, 0.10, 0.10, 0.12])
    level_arr  = np.random.choice(levels, n, p=[0.22, 0.28, 0.22, 0.14, 0.10, 0.04])

    df = pd.DataFrame({
        "emp_id":            [f"EMP{str(i).zfill(4)}" for i in range(n)],
        "age":               np.random.randint(22, 58, n),
        "gender":            np.random.choice(genders, n, p=[0.46, 0.48, 0.06]),
        "education":         np.random.choice(edu, n, p=[0.05, 0.10, 0.50, 0.28, 0.07]),
        "department":        dept_arr,
        "job_level":         level_arr,
        "years_at_company":  np.round(np.random.exponential(4.5, n), 1).clip(0.5, 25),
        "years_in_role":     np.round(np.random.exponential(2.5, n), 1).clip(0.3, 15),
        "monthly_salary":    np.round(np.random.lognormal(8.5, 0.45, n) / 1000, 1) * 1000,
        "overtime_hours":    np.random.poisson(6, n),
        "travel_frequency":  np.random.choice(["None", "Rarely", "Frequently"], n, p=[0.3, 0.45, 0.25]),
        "remote_work_pct":   np.random.choice([0, 25, 50, 75, 100], n, p=[0.15, 0.15, 0.35, 0.20, 0.15]),
        "num_reports":       np.where(np.isin(level_arr, ["Manager", "Director", "Lead"]),
                                      np.random.randint(3, 15, n), np.random.randint(0, 2, n)),
        "training_hours_yr": np.random.poisson(22, n),
        "projects_completed":np.random.poisson(8, n),
        "peer_review_score": np.round(np.random.beta(6, 2, n) * 4 + 1, 1).clip(1, 5),
        "manager_rating":    np.round(np.random.beta(5, 2, n) * 4 + 1, 1).clip(1, 5),
        "engagement_score":  np.round(np.random.beta(4, 3, n) * 9 + 1, 1).clip(1, 10),
        "last_promotion_yrs":np.round(np.random.exponential(2.5, n), 1).clip(0, 12),
        "salary_hike_pct":   np.round(np.random.normal(8, 4, n), 1).clip(0, 30),
        "absenteeism_days":  np.random.poisson(4, n),
        "work_life_balance": np.random.randint(1, 6, n),
        "job_satisfaction":  np.random.randint(1, 6, n),
        "num_companies":     np.random.poisson(2, n).clip(1, 8),
    })

    df["job_role"] = df["department"].apply(lambda d: np.random.choice(job_roles[d]))

    # ── Attrition label ──
    risk = (
        0.20 * (df["overtime_hours"] / 20).clip(0, 1) +
        0.15 * (1 - df["job_satisfaction"] / 5) +
        0.15 * (1 - df["work_life_balance"] / 5) +
        0.12 * (df["last_promotion_yrs"] / 10).clip(0, 1) +
        0.10 * (df["num_companies"] / 6).clip(0, 1) +
        0.08 * (1 - df["engagement_score"] / 10) +
        0.08 * (df["travel_frequency"] == "Frequently").astype(float) +
        0.07 * (df["monthly_salary"] < df["monthly_salary"].quantile(0.3)).astype(float) +
        0.05 * np.random.rand(n)
    )
    df["attrition"] = (risk > risk.quantile(0.78)).astype(int)

    # ── Performance label ──
    perf_score = (
        0.30 * df["manager_rating"] / 5 +
        0.25 * df["peer_review_score"] / 5 +
        0.20 * (df["projects_completed"] / 15).clip(0, 1) +
        0.10 * (df["training_hours_yr"] / 40).clip(0, 1) +
        0.10 * df["engagement_score"] / 10 +
        0.05 * np.random.rand(n)
    )
    df["performance_band"] = pd.cut(perf_score,
        bins=[0, 0.45, 0.60, 0.75, 1.0],
        labels=["Needs Improvement", "Meets Expectations", "Exceeds Expectations", "Outstanding"])

    # ── Promotion readiness label ──
    prom_score = (
        0.25 * df["manager_rating"] / 5 +
        0.20 * (1 - (df["last_promotion_yrs"] / 8).clip(0, 1)) +
        0.15 * df["peer_review_score"] / 5 +
        0.15 * df["engagement_score"] / 10 +
        0.10 * (df["training_hours_yr"] / 40).clip(0, 1) +
        0.10 * (df["years_in_role"] / 5).clip(0, 1) +
        0.05 * np.random.rand(n)
    )
    df["promotion_ready"] = (prom_score > prom_score.quantile(0.72)).astype(int)

    # ── Burnout risk label ──
    burn_score = (
        0.25 * (df["overtime_hours"] / 20).clip(0, 1) +
        0.20 * (1 - df["work_life_balance"] / 5) +
        0.15 * (1 - df["job_satisfaction"] / 5) +
        0.15 * (df["absenteeism_days"] / 15).clip(0, 1) +
        0.12 * (1 - df["engagement_score"] / 10) +
        0.08 * (df["travel_frequency"] == "Frequently").astype(float) +
        0.05 * np.random.rand(n)
    )
    df["burnout_risk"] = (burn_score > burn_score.quantile(0.70)).astype(int)

    return df

df_raw = generate_hr_data(1000)


# ══════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════
with st.sidebar:
    st.markdown(f"""
    <div style='padding:1.1rem 0 0.5rem;'>
        <div style='font-family:{FD},serif; font-size:1.55rem; color:{C_INK}; line-height:1;'>PeopleIQ</div>
        <div style='font-family:{FB},sans-serif; font-size:0.67rem; color:{C_ATTRITION};
                    text-transform:uppercase; letter-spacing:0.15em; margin-top:4px;'>HR Predictive System</div>
    </div>
    <hr style='border-color:{C_BORDER}; margin:0.8rem 0;'>
    """, unsafe_allow_html=True)

    module = st.selectbox("", [
        "🏠  Overview",
        "🔄  Attrition / Turnover",
        "📈  Performance Prediction",
        "🚀  Promotion Readiness",
        "🔥  Burnout Risk Detection",
    ], label_visibility="collapsed")

    st.markdown(f"<hr style='border-color:{C_BORDER}; margin:0.9rem 0;'>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-family:{FB}; font-size:0.68rem; color:{C_SUB}; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:0.5rem;'>Filters</div>", unsafe_allow_html=True)

    dept_opts = ["All"] + sorted(df_raw["department"].unique().tolist())
    dept_f    = st.selectbox("Department", dept_opts, label_visibility="collapsed")
    level_opts= ["All"] + sorted(df_raw["job_level"].unique().tolist())
    level_f   = st.selectbox("Job Level", level_opts, label_visibility="collapsed")

    df = df_raw.copy()
    if dept_f  != "All": df = df[df["department"]  == dept_f]
    if level_f != "All": df = df[df["job_level"]   == level_f]

    st.markdown(f"""
    <hr style='border-color:{C_BORDER}; margin:0.9rem 0;'>
    <div style='font-family:{FB}; font-size:0.72rem; color:{C_MUTED}; line-height:1.9;'>
    ✦ {len(df):,} employees loaded<br>
    ✦ {df['department'].nunique()} departments<br>
    ✦ Synthetic data · v1.0<br>
    ✦ 4 predictive modules
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════
# HELPERS
# ══════════════════════════════════════════
def kpi(label, value, sub="", accent=C_ATTRITION):
    return f"""<div class='kpi-card' style='border-left:3px solid {accent};'>
        <div class='kpi-label'>{label}</div>
        <div class='kpi-value'>{value}</div>
        <div class='kpi-sub'>{sub}</div>
    </div>"""

def header(eyebrow, title_txt, desc_txt, accent):
    st.markdown(f"<div class='section-eyebrow' style='color:{accent};'>{eyebrow}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='section-title'>{title_txt}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='section-desc'>{desc_txt}</div>", unsafe_allow_html=True)

def styled_fig(fig, height=350, title_txt="", accent=C_INK):
    fig.update_layout(**plotly_base(accent), height=height)
    if title_txt:
        fig.update_layout(title=dict(text=title_txt, font=dict(family=FD, color=C_INK, size=15)))
    return fig

def legend_cfg():
    return dict(bgcolor=C_SURFACE, bordercolor=C_BORDER, borderwidth=1, font=dict(family=FB, size=11))

def emp_card(row, accent, show_score=None, score_label=""):
    score_html = ""
    if show_score is not None:
        score_html = f"<span style='font-family:{FB}; font-size:0.78rem; font-weight:600; color:{accent};'>{score_label}: {show_score:.1%}</span>"
    return f"""<div class='emp-card' style='border-left:3px solid {accent};'>
        <div style='display:flex; justify-content:space-between; align-items:center;'>
            <div>
                <div style='font-family:{FB}; font-weight:600; color:{C_INK}; font-size:0.9rem;'>{row['emp_id']} · {row['job_role']}</div>
                <div style='font-family:{FB}; font-size:0.78rem; color:{C_SUB}; margin-top:2px;'>{row['department']} · {row['job_level']} · {row['years_at_company']:.1f} yrs</div>
            </div>
            {score_html}
        </div>
    </div>"""


# ══════════════════════════════════════════
# 🏠 OVERVIEW
# ══════════════════════════════════════════
if module == "🏠  Overview":
    st.markdown(f"""
    <div style='padding:0.5rem 0 2rem;'>
        <div style='font-family:{FB}; font-size:0.68rem; color:{C_ATTRITION}; text-transform:uppercase; letter-spacing:0.18em; margin-bottom:0.6rem;'>HR Predictive Intelligence</div>
        <div style='font-family:{FD}; font-size:3rem; font-weight:400; color:{C_INK}; line-height:1.1; margin-bottom:0.6rem;'>People Analytics<br>& Workforce Intelligence</div>
        <div style='font-family:{FB}; font-size:0.92rem; color:{C_SUB};'>1,000 synthetic employees · 4 predictive modules · Actionable HR insights</div>
    </div>""", unsafe_allow_html=True)

    atr_rate  = df["attrition"].mean() * 100
    burn_rate = df["burnout_risk"].mean() * 100
    prom_rate = df["promotion_ready"].mean() * 100
    avg_eng   = df["engagement_score"].mean()

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(kpi("Attrition Rate",   f"{atr_rate:.1f}%",  f"{df['attrition'].sum()} employees at risk",    C_ATTRITION),   unsafe_allow_html=True)
    with c2: st.markdown(kpi("Burnout Risk",      f"{burn_rate:.1f}%", f"{df['burnout_risk'].sum()} flagged employees", C_BURNOUT),     unsafe_allow_html=True)
    with c3: st.markdown(kpi("Promotion Ready",   f"{prom_rate:.1f}%", f"{df['promotion_ready'].sum()} candidates",    C_PROMOTION),   unsafe_allow_html=True)
    with c4: st.markdown(kpi("Avg Engagement",    f"{avg_eng:.1f}/10", "Company-wide score",                            C_PERFORMANCE), unsafe_allow_html=True)

    st.markdown("<hr class='rule'>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        dept_stats = df.groupby("department").agg(
            headcount=("emp_id", "count"),
            attrition_rate=("attrition", "mean"),
            burnout_rate=("burnout_risk", "mean"),
        ).reset_index()
        fig = px.bar(dept_stats, x="department", y=["attrition_rate", "burnout_rate"],
                     barmode="group",
                     color_discrete_map={"attrition_rate": C_ATTRITION, "burnout_rate": C_BURNOUT},
                     labels={"value": "Rate", "variable": "Metric"})
        styled_fig(fig, 340, "Attrition & Burnout Rate by Department")
        fig.update_layout(legend=legend_cfg(), xaxis_tickangle=-25)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        level_perf = df.groupby(["job_level", "performance_band"]).size().reset_index(name="count")
        fig2 = px.bar(level_perf, x="job_level", y="count", color="performance_band",
                      color_discrete_sequence=[C_ATTRITION, C_BURNOUT, C_PERFORMANCE, C_PROMOTION],
                      barmode="stack",
                      category_orders={"job_level": ["Junior", "Mid", "Senior", "Lead", "Manager", "Director"]})
        styled_fig(fig2, 340, "Performance Band by Job Level")
        fig2.update_layout(legend=legend_cfg(), xaxis_tickangle=-20)
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig3 = px.scatter(df.sample(min(400, len(df))), x="engagement_score", y="monthly_salary",
                          color="attrition", symbol="department",
                          color_discrete_map={0: C_PERFORMANCE, 1: C_ATTRITION},
                          size_max=7, opacity=0.7)
        styled_fig(fig3, 310, "Engagement vs Salary — Attrition Overlay")
        fig3.update_layout(legend=legend_cfg())
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        corr_cols = ["overtime_hours", "job_satisfaction", "engagement_score",
                     "work_life_balance", "absenteeism_days", "manager_rating"]
        corr = df[corr_cols].corr()
        fig4 = go.Figure(data=go.Heatmap(
            z=corr.values, x=corr.columns, y=corr.index,
            colorscale=[[0, C_ATTRITION], [0.5, C_SURFACE], [1, C_PERFORMANCE]],
            text=np.round(corr.values, 2), texttemplate="%{text}",
            zmid=0
        ))
        fig4.update_layout(**plotly_base(), height=310,
            title=dict(text="HR Feature Correlation Matrix", font=dict(family=FD, color=C_INK, size=15)))
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("<hr class='rule'>", unsafe_allow_html=True)
    st.markdown(f"<div style='font-family:{FD}; font-size:1.1rem; color:{C_INK}; margin-bottom:1rem;'>Module Overview</div>", unsafe_allow_html=True)
    mods = [
        ("🔄", "Attrition", "Predict resignation risk before it happens",       C_ATTRITION),
        ("📈", "Performance", "Forecast performance band at next review",        C_PERFORMANCE),
        ("🚀", "Promotion", "Identify employees ready to level up",              C_PROMOTION),
        ("🔥", "Burnout", "Detect burnout signals early and intervene",          C_BURNOUT),
    ]
    cols = st.columns(4)
    for i, (icon, ttl, dsc, col) in enumerate(mods):
        with cols[i]:
            st.markdown(f"""<div class='kpi-card' style='border-top:3px solid {col}; border-left:none; text-align:center;'>
                <div style='font-size:1.6rem; margin-bottom:0.4rem;'>{icon}</div>
                <div style='font-family:{FD}; font-size:1rem; color:{C_INK}; margin-bottom:0.25rem;'>{ttl}</div>
                <div style='font-family:{FB}; font-size:0.76rem; color:{C_SUB};'>{dsc}</div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════
# 🔄 ATTRITION
# ══════════════════════════════════════════
elif module == "🔄  Attrition / Turnover":
    header("Module 01", "Attrition & Turnover Prediction",
           "Identify employees at high risk of voluntary resignation — before they hand in their notice.", C_ATTRITION)

    cat_cols = ["gender", "education", "department", "job_level", "travel_frequency", "job_role"]
    df_m = df.copy()
    le   = LabelEncoder()
    for c in cat_cols: df_m[c + "_e"] = le.fit_transform(df_m[c].astype(str))

    feats = ["age", "years_at_company", "years_in_role", "monthly_salary", "overtime_hours",
             "job_satisfaction", "work_life_balance", "engagement_score", "last_promotion_yrs",
             "num_companies", "absenteeism_days", "training_hours_yr",
             "department_e", "job_level_e", "travel_frequency_e"]
    X, y = df_m[feats], df_m["attrition"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    m = GradientBoostingClassifier(n_estimators=150, random_state=42)
    m.fit(Xtr, ytr)
    df_m["atr_prob"] = m.predict_proba(X)[:, 1]
    df_m["risk_band"] = df_m["atr_prob"].apply(lambda x: "🔴 High" if x > 0.65 else ("🟡 Medium" if x > 0.35 else "🟢 Low"))
    try: auc = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
    except: auc = 0.5

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(kpi("AUC-ROC", f"{auc:.3f}", "Model accuracy", C_ATTRITION), unsafe_allow_html=True)
    with c2: st.markdown(kpi("High Risk", str((df_m["risk_band"] == "🔴 High").sum()), "Employees", C_ATTRITION), unsafe_allow_html=True)
    with c3: st.markdown(kpi("Attrition Rate", f"{df_m['attrition'].mean()*100:.1f}%", "Current workforce", C_BURNOUT), unsafe_allow_html=True)
    with c4: st.markdown(kpi("Avg Risk Score", f"{df_m['atr_prob'].mean():.2f}", "0 = safe · 1 = leaving", C_PERFORMANCE), unsafe_allow_html=True)

    st.markdown("<hr class='rule'>", unsafe_allow_html=True)

    t1, t2, t3, t4 = st.tabs(["📋  Risk List", "📊  Risk by Segment", "🔍  Key Drivers", "🎯  Predict Employee"])

    with t1:
        rb = st.selectbox("Filter risk:", ["All", "🔴 High", "🟡 Medium", "🟢 Low"])
        disp = df_m[["emp_id", "job_role", "department", "job_level", "years_at_company",
                      "monthly_salary", "job_satisfaction", "atr_prob", "risk_band"]].copy()
        disp["atr_prob"] = disp["atr_prob"].apply(lambda x: f"{x:.1%}")
        disp["monthly_salary"] = disp["monthly_salary"].apply(lambda x: f"Rp {x/1e6:.2f}M")
        disp.columns = ["ID", "Role", "Dept", "Level", "Years", "Salary", "Satisfaction", "Attrition Prob", "Risk"]
        if rb != "All": disp = disp[disp["Risk"] == rb]
        st.dataframe(disp.sort_values("Attrition Prob", ascending=False).head(50), use_container_width=True, hide_index=True)

    with t2:
        col1, col2 = st.columns(2)
        with col1:
            dept_risk = df_m.groupby("department")["atr_prob"].mean().sort_values(ascending=False).reset_index()
            fig = px.bar(dept_risk, x="atr_prob", y="department", orientation="h",
                         color="atr_prob", color_continuous_scale=[[0, "#f5ddd9"], [1, C_ATTRITION]])
            styled_fig(fig, 320, "Avg Attrition Risk by Department")
            fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            level_risk = df_m.groupby("job_level")["atr_prob"].mean().reset_index()
            fig2 = px.bar(level_risk, x="job_level", y="atr_prob",
                          color="atr_prob", color_continuous_scale=[[0, "#f5ddd9"], [1, C_ATTRITION]],
                          text_auto=".2f",
                          category_orders={"job_level": ["Junior","Mid","Senior","Lead","Manager","Director"]})
            styled_fig(fig2, 320, "Attrition Risk by Job Level")
            fig2.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig2, use_container_width=True)

        fig3 = px.box(df_m, x="risk_band", y="monthly_salary",
                      color="risk_band",
                      color_discrete_map={"🔴 High": C_ATTRITION, "🟡 Medium": C_BURNOUT, "🟢 Low": C_PROMOTION},
                      category_orders={"risk_band": ["🟢 Low", "🟡 Medium", "🔴 High"]})
        styled_fig(fig3, 320, "Salary Distribution by Risk Band")
        fig3.update_layout(showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)

    with t3:
        imp = pd.DataFrame({"Feature": feats, "Importance": m.feature_importances_}).sort_values("Importance", ascending=False).head(10)
        fig = px.bar(imp.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale=[[0, "#f5ddd9"], [1, C_ATTRITION]])
        styled_fig(fig, 380, "Top 10 Attrition Drivers")
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with t4:
        st.markdown(f"<div style='font-family:{FD}; font-size:1.1rem; color:{C_INK}; margin-bottom:0.8rem;'>Predict an Individual Employee's Risk</div>", unsafe_allow_html=True)
        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            p_age    = st.slider("Age", 22, 58, 30)
            p_yac    = st.slider("Years at Company", 0.5, 20.0, 3.0, 0.5)
            p_yir    = st.slider("Years in Role", 0.5, 10.0, 2.0, 0.5)
            p_sal    = st.slider("Monthly Salary (Rp)", 2000000, 30000000, 8000000, 500000)
        with cc2:
            p_ot     = st.slider("Overtime Hours/Month", 0, 30, 8)
            p_jsat   = st.slider("Job Satisfaction (1–5)", 1, 5, 3)
            p_wlb    = st.slider("Work-Life Balance (1–5)", 1, 5, 3)
            p_eng    = st.slider("Engagement Score (1–10)", 1, 10, 6)
        with cc3:
            p_prom   = st.slider("Years Since Promotion", 0.0, 10.0, 2.0, 0.5)
            p_ncomp  = st.slider("Previous Companies", 1, 8, 2)
            p_abs    = st.slider("Absenteeism Days/Year", 0, 20, 4)
            p_train  = st.slider("Training Hours/Year", 0, 60, 20)
            p_dept   = st.selectbox("Department", sorted(df["department"].unique()))
            p_level  = st.selectbox("Job Level", ["Junior","Mid","Senior","Lead","Manager","Director"])
            p_travel = st.selectbox("Travel Frequency", ["None","Rarely","Frequently"])

        if st.button("⚡ Predict Attrition Risk"):
            dept_enc  = sorted(df["department"].unique()).index(p_dept)
            level_enc = ["Director","Junior","Lead","Manager","Mid","Senior"].index(p_level)
            trav_enc  = ["Frequently","None","Rarely"].index(p_travel)
            inp = pd.DataFrame([[p_age, p_yac, p_yir, p_sal, p_ot, p_jsat, p_wlb, p_eng,
                                  p_prom, p_ncomp, p_abs, p_train, dept_enc, level_enc, trav_enc]], columns=feats)
            prob = m.predict_proba(inp)[0][1]
            color = C_ATTRITION if prob > 0.65 else (C_BURNOUT if prob > 0.35 else C_PROMOTION)
            label = "HIGH RISK" if prob > 0.65 else ("MODERATE RISK" if prob > 0.35 else "LOW RISK")
            rec   = "🚨 Immediate 1-on-1, compensation review, and retention offer." if prob > 0.65 else \
                    ("💡 Schedule career conversation, explore growth path." if prob > 0.35 else "✅ Employee appears stable — continue regular check-ins.")
            st.markdown(f"""<div class='result-box' style='border-color:{color}30; background:{C_SURFACE};'>
                <div style='font-family:{FD}; font-size:2.2rem; color:{color};'>{prob:.1%} — {label}</div>
                <div style='font-family:{FB}; color:{C_SUB}; font-size:0.88rem; margin-top:0.5rem;'>{rec}</div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════
# 📈 PERFORMANCE PREDICTION
# ══════════════════════════════════════════
elif module == "📈  Performance Prediction":
    header("Module 02", "Performance Band Prediction",
           "Forecast an employee's next performance review rating based on behavioural and output signals.", C_PERFORMANCE)

    df_m = df.copy()
    le = LabelEncoder()
    for c in ["department", "job_level", "gender", "education", "job_role"]:
        df_m[c + "_e"] = le.fit_transform(df_m[c].astype(str))
    df_m["perf_e"] = le.fit_transform(df_m["performance_band"].astype(str))

    feats = ["age", "years_at_company", "years_in_role", "monthly_salary",
             "overtime_hours", "training_hours_yr", "projects_completed",
             "peer_review_score", "manager_rating", "engagement_score",
             "work_life_balance", "absenteeism_days", "department_e", "job_level_e"]
    X, y = df_m[feats], df_m["perf_e"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=7)
    m = RandomForestClassifier(n_estimators=200, random_state=7)
    m.fit(Xtr, ytr)
    df_m["perf_pred"] = m.predict(X)
    acc = (df_m["perf_pred"] == df_m["perf_e"]).mean()

    band_labels = sorted(df_m["performance_band"].unique())

    c1, c2, c3 = st.columns(3)
    with c1: st.markdown(kpi("Model Accuracy", f"{acc:.1%}", "Classification accuracy", C_PERFORMANCE), unsafe_allow_html=True)
    with c2:
        top = (df_m["performance_band"].isin(["Exceeds Expectations", "Outstanding"])).mean()
        st.markdown(kpi("High Performers", f"{top:.1%}", "Exceeds / Outstanding", C_PROMOTION), unsafe_allow_html=True)
    with c3:
        ni = (df_m["performance_band"] == "Needs Improvement").mean()
        st.markdown(kpi("Needs Improvement", f"{ni:.1%}", "Requires intervention", C_ATTRITION), unsafe_allow_html=True)

    st.markdown("<hr class='rule'>", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["📋  Employee Table", "📊  Band Analytics", "🎯  Predict Employee"])

    with t1:
        band_f = st.selectbox("Filter band:", ["All"] + band_labels)
        disp = df_m[["emp_id", "job_role", "department", "job_level",
                      "manager_rating", "peer_review_score", "projects_completed", "performance_band"]].copy()
        disp.columns = ["ID", "Role", "Dept", "Level", "Mgr Rating", "Peer Score", "Projects", "Performance Band"]
        if band_f != "All": disp = disp[disp["Performance Band"] == band_f]
        st.dataframe(disp.head(50), use_container_width=True, hide_index=True)

    with t2:
        col1, col2 = st.columns(2)
        with col1:
            band_dept = df_m.groupby(["department", "performance_band"]).size().reset_index(name="n")
            fig = px.bar(band_dept, x="department", y="n", color="performance_band",
                         color_discrete_sequence=[C_ATTRITION, C_BURNOUT, C_PERFORMANCE, C_PROMOTION], barmode="stack")
            styled_fig(fig, 320, "Performance Bands by Department", C_PERFORMANCE)
            fig.update_layout(legend=legend_cfg(), xaxis_tickangle=-25)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig2 = px.box(df_m, x="performance_band", y="manager_rating",
                          color="performance_band",
                          color_discrete_sequence=[C_ATTRITION, C_BURNOUT, C_PERFORMANCE, C_PROMOTION],
                          category_orders={"performance_band": band_labels})
            styled_fig(fig2, 320, "Manager Rating by Performance Band", C_PERFORMANCE)
            fig2.update_layout(showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        imp = pd.DataFrame({"Feature": feats, "Importance": m.feature_importances_}).sort_values("Importance", ascending=False).head(8)
        fig3 = px.bar(imp.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                      color="Importance", color_continuous_scale=[[0, "#d6eaf4"], [1, C_PERFORMANCE]])
        styled_fig(fig3, 320, "Top Predictors of Performance")
        fig3.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    with t3:
        st.markdown(f"<div style='font-family:{FD}; font-size:1.1rem; color:{C_INK}; margin-bottom:0.8rem;'>Forecast an Employee's Performance Band</div>", unsafe_allow_html=True)
        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            p_age    = st.slider("Age", 22, 58, 32)
            p_yac    = st.slider("Years at Company", 0.5, 20.0, 4.0, 0.5)
            p_yir    = st.slider("Years in Role", 0.5, 10.0, 2.5, 0.5)
            p_sal    = st.slider("Monthly Salary (Rp)", 2000000, 30000000, 9000000, 500000)
            p_ot     = st.slider("Overtime Hours/Month", 0, 30, 6)
        with cc2:
            p_train  = st.slider("Training Hours/Year", 0, 60, 24)
            p_proj   = st.slider("Projects Completed", 0, 20, 8)
            p_peer   = st.slider("Peer Review Score (1–5)", 1.0, 5.0, 3.8, 0.1)
            p_mgr    = st.slider("Manager Rating (1–5)", 1.0, 5.0, 3.9, 0.1)
        with cc3:
            p_eng    = st.slider("Engagement Score (1–10)", 1, 10, 7)
            p_wlb    = st.slider("Work-Life Balance (1–5)", 1, 5, 3)
            p_abs    = st.slider("Absenteeism Days/Year", 0, 20, 3)
            p_dept   = st.selectbox("Department", sorted(df["department"].unique()), key="perf_dept")
            p_level  = st.selectbox("Job Level", ["Junior","Mid","Senior","Lead","Manager","Director"], key="perf_level")

        if st.button("⚡ Predict Performance Band"):
            dept_enc  = sorted(df["department"].unique()).index(p_dept)
            level_enc = ["Director","Junior","Lead","Manager","Mid","Senior"].index(p_level)
            inp = pd.DataFrame([[p_age, p_yac, p_yir, p_sal, p_ot, p_train, p_proj,
                                  p_peer, p_mgr, p_eng, p_wlb, p_abs, dept_enc, level_enc]], columns=feats)
            pred_band_e = m.predict(inp)[0]
            proba       = m.predict_proba(inp)[0]
            pred_band   = le.inverse_transform([pred_band_e])[0]
            color = {
                "Outstanding": C_PROMOTION, "Exceeds Expectations": C_PERFORMANCE,
                "Meets Expectations": C_BURNOUT, "Needs Improvement": C_ATTRITION
            }.get(pred_band, C_INK)
            st.markdown(f"""<div class='result-box' style='border-color:{color}30; background:{C_SURFACE};'>
                <div style='font-family:{FD}; font-size:2rem; color:{color};'>Predicted: {pred_band}</div>
                <div style='font-family:{FB}; color:{C_SUB}; font-size:0.85rem; margin-top:0.5rem;'>
                    {" &nbsp;·&nbsp; ".join([f"{b}: {p:.0%}" for b, p in zip(le.classes_, proba)])}
                </div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════
# 🚀 PROMOTION READINESS
# ══════════════════════════════════════════
elif module == "🚀  Promotion Readiness":
    header("Module 03", "Promotion Readiness Prediction",
           "Surface employees who are ready — and most likely — to succeed at the next level.", C_PROMOTION)

    df_m = df.copy()
    le = LabelEncoder()
    for c in ["department", "job_level", "gender", "education", "performance_band"]:
        df_m[c + "_e"] = le.fit_transform(df_m[c].astype(str))

    feats = ["age", "years_at_company", "years_in_role", "monthly_salary",
             "manager_rating", "peer_review_score", "engagement_score",
             "training_hours_yr", "projects_completed", "last_promotion_yrs",
             "work_life_balance", "num_reports", "department_e", "job_level_e", "performance_band_e"]
    X, y = df_m[feats], df_m["promotion_ready"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=3)
    m = GradientBoostingClassifier(n_estimators=150, random_state=3)
    m.fit(Xtr, ytr)
    df_m["promo_prob"] = m.predict_proba(X)[:, 1]
    df_m["promo_band"] = df_m["promo_prob"].apply(lambda x: "🌟 Ready Now" if x > 0.70 else ("🔄 Developing" if x > 0.40 else "🔵 Not Yet"))
    try: auc = roc_auc_score(yte, m.predict_proba(Xte)[:, 1])
    except: auc = 0.5

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(kpi("AUC-ROC", f"{auc:.3f}", "Model accuracy", C_PROMOTION), unsafe_allow_html=True)
    with c2: st.markdown(kpi("Ready Now", str((df_m["promo_band"] == "🌟 Ready Now").sum()), "High-confidence candidates", C_PROMOTION), unsafe_allow_html=True)
    with c3: st.markdown(kpi("Developing", str((df_m["promo_band"] == "🔄 Developing").sum()), "On track for promotion", C_PERFORMANCE), unsafe_allow_html=True)
    with c4: st.markdown(kpi("Avg Readiness", f"{df_m['promo_prob'].mean():.2f}", "Company-wide score", C_BURNOUT), unsafe_allow_html=True)

    st.markdown("<hr class='rule'>", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🌟  Candidate Pipeline", "📊  Readiness Analytics", "🎯  Predict Employee"])

    with t1:
        col1, col2 = st.columns([2, 1])
        with col1:
            band_sel = st.selectbox("Filter:", ["All", "🌟 Ready Now", "🔄 Developing", "🔵 Not Yet"])
            disp = df_m[["emp_id", "job_role", "department", "job_level", "years_in_role",
                          "manager_rating", "last_promotion_yrs", "promo_prob", "promo_band"]].copy()
            disp["promo_prob"] = disp["promo_prob"].apply(lambda x: f"{x:.1%}")
            disp.columns = ["ID", "Role", "Dept", "Level", "Yrs in Role", "Mgr Rating", "Yrs Since Promo", "Readiness", "Status"]
            if band_sel != "All": disp = disp[disp["Status"] == band_sel]
            st.dataframe(disp.sort_values("Readiness", ascending=False).head(40), use_container_width=True, hide_index=True)
        with col2:
            ready_by_dept = df_m[df_m["promo_band"] == "🌟 Ready Now"].groupby("department").size().sort_values(ascending=False).reset_index(name="n")
            fig = px.bar(ready_by_dept, x="n", y="department", orientation="h",
                         color="n", color_continuous_scale=[[0, "#d5eed8"], [1, C_PROMOTION]])
            styled_fig(fig, 360, "Ready-Now by Dept")
            fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

    with t2:
        col1, col2 = st.columns(2)
        with col1:
            fig = px.scatter(df_m.sample(min(300, len(df_m))), x="last_promotion_yrs", y="promo_prob",
                             color="promo_band", size="manager_rating",
                             color_discrete_map={"🌟 Ready Now": C_PROMOTION, "🔄 Developing": C_PERFORMANCE, "🔵 Not Yet": C_MUTED})
            styled_fig(fig, 320, "Readiness vs Years Since Last Promotion", C_PROMOTION)
            fig.update_layout(legend=legend_cfg())
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            level_promo = df_m.groupby(["job_level", "promo_band"]).size().reset_index(name="n")
            fig2 = px.bar(level_promo, x="job_level", y="n", color="promo_band",
                          color_discrete_map={"🌟 Ready Now": C_PROMOTION, "🔄 Developing": C_PERFORMANCE, "🔵 Not Yet": C_MUTED},
                          barmode="stack",
                          category_orders={"job_level": ["Junior","Mid","Senior","Lead","Manager","Director"]})
            styled_fig(fig2, 320, "Promotion Pipeline by Level", C_PROMOTION)
            fig2.update_layout(legend=legend_cfg())
            st.plotly_chart(fig2, use_container_width=True)

        imp = pd.DataFrame({"Feature": feats, "Importance": m.feature_importances_}).sort_values("Importance", ascending=False).head(8)
        fig3 = px.bar(imp.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                      color="Importance", color_continuous_scale=[[0, "#d5eed8"], [1, C_PROMOTION]])
        styled_fig(fig3, 300, "Top Drivers of Promotion Readiness")
        fig3.update_layout(coloraxis_showscale=False)
        st.plotly_chart(fig3, use_container_width=True)

    with t3:
        st.markdown(f"<div style='font-family:{FD}; font-size:1.1rem; color:{C_INK}; margin-bottom:0.8rem;'>Assess Promotion Readiness</div>", unsafe_allow_html=True)
        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            p_age    = st.slider("Age", 22, 58, 29)
            p_yac    = st.slider("Years at Company", 0.5, 20.0, 3.5, 0.5)
            p_yir    = st.slider("Years in Role", 0.5, 10.0, 2.0, 0.5)
            p_sal    = st.slider("Monthly Salary (Rp)", 2000000, 30000000, 9000000, 500000)
            p_mgr    = st.slider("Manager Rating (1–5)", 1.0, 5.0, 4.2, 0.1)
        with cc2:
            p_peer   = st.slider("Peer Review Score (1–5)", 1.0, 5.0, 4.0, 0.1)
            p_eng    = st.slider("Engagement Score (1–10)", 1, 10, 8)
            p_train  = st.slider("Training Hours/Year", 0, 60, 28)
            p_proj   = st.slider("Projects Completed", 0, 20, 10)
        with cc3:
            p_prom   = st.slider("Years Since Promotion", 0.0, 10.0, 2.5, 0.5)
            p_wlb    = st.slider("Work-Life Balance (1–5)", 1, 5, 4)
            p_rep    = st.slider("Direct Reports", 0, 15, 0)
            p_dept   = st.selectbox("Department", sorted(df["department"].unique()), key="promo_dept")
            p_level  = st.selectbox("Job Level", ["Junior","Mid","Senior","Lead","Manager","Director"], key="promo_level")
            p_pband  = st.selectbox("Performance Band", band_labels if "band_labels" in dir() else
                                     ["Needs Improvement","Meets Expectations","Exceeds Expectations","Outstanding"])

        if st.button("⚡ Assess Promotion Readiness"):
            dept_enc  = sorted(df["department"].unique()).index(p_dept)
            level_enc = ["Director","Junior","Lead","Manager","Mid","Senior"].index(p_level)
            pb_order  = ["Exceeds Expectations","Meets Expectations","Needs Improvement","Outstanding"]
            pb_enc    = pb_order.index(p_pband) if p_pband in pb_order else 0
            inp = pd.DataFrame([[p_age, p_yac, p_yir, p_sal, p_mgr, p_peer, p_eng,
                                  p_train, p_proj, p_prom, p_wlb, p_rep, dept_enc, level_enc, pb_enc]], columns=feats)
            prob = m.predict_proba(inp)[0][1]
            color = C_PROMOTION if prob > 0.70 else (C_PERFORMANCE if prob > 0.40 else C_MUTED)
            label = "READY FOR PROMOTION" if prob > 0.70 else ("DEVELOPING — Monitor" if prob > 0.40 else "NOT YET — Continue Growth")
            rec   = "🌟 Schedule promotion conversation — high confidence candidate." if prob > 0.70 else \
                    ("📚 Assign stretch projects & mentorship for next cycle." if prob > 0.40 else "🔵 Focus on skill development and role tenure.")
            st.markdown(f"""<div class='result-box' style='border-color:{color}30; background:{C_SURFACE};'>
                <div style='font-family:{FD}; font-size:1.9rem; color:{color};'>{prob:.1%} — {label}</div>
                <div style='font-family:{FB}; color:{C_SUB}; font-size:0.88rem; margin-top:0.5rem;'>{rec}</div>
            </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════
# 🔥 BURNOUT RISK
# ══════════════════════════════════════════
elif module == "🔥  Burnout Risk Detection":
    header("Module 04", "Burnout Risk Detection",
           "Detect early-stage burnout signals across your workforce — intervene before it becomes a crisis.", C_BURNOUT)

    df_m = df.copy()
    le = LabelEncoder()
    for c in ["department", "job_level", "travel_frequency", "performance_band"]:
        df_m[c + "_e"] = le.fit_transform(df_m[c].astype(str))

    feats = ["age", "overtime_hours", "work_life_balance", "job_satisfaction",
             "absenteeism_days", "engagement_score", "training_hours_yr",
             "manager_rating", "peer_review_score", "last_promotion_yrs",
             "salary_hike_pct", "years_in_role", "remote_work_pct",
             "department_e", "job_level_e", "travel_frequency_e"]
    X, y = df_m[feats], df_m["burnout_risk"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=99)
    sc = StandardScaler()
    m  = GradientBoostingClassifier(n_estimators=150, random_state=99)
    m.fit(sc.fit_transform(Xtr), ytr)
    df_m["burn_prob"] = m.predict_proba(sc.transform(X))[:, 1]
    df_m["burn_band"] = df_m["burn_prob"].apply(lambda x: "🔥 Critical" if x > 0.70 else ("⚠️ Elevated" if x > 0.40 else "✅ Healthy"))
    try: auc = roc_auc_score(yte, m.predict_proba(sc.transform(Xte))[:, 1])
    except: auc = 0.5

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.markdown(kpi("AUC-ROC", f"{auc:.3f}", "Detection accuracy", C_BURNOUT), unsafe_allow_html=True)
    with c2: st.markdown(kpi("Critical Cases", str((df_m["burn_band"] == "🔥 Critical").sum()), "Urgent intervention needed", C_ATTRITION), unsafe_allow_html=True)
    with c3: st.markdown(kpi("Elevated Risk", str((df_m["burn_band"] == "⚠️ Elevated").sum()), "Monitor closely", C_BURNOUT), unsafe_allow_html=True)
    with c4: st.markdown(kpi("Healthy", str((df_m["burn_band"] == "✅ Healthy").sum()), "Low burnout indicators", C_PROMOTION), unsafe_allow_html=True)

    st.markdown("<hr class='rule'>", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["🔥  Risk Register", "📊  Burnout Analytics", "🎯  Predict Employee"])

    with t1:
        bf = st.selectbox("Filter:", ["All", "🔥 Critical", "⚠️ Elevated", "✅ Healthy"])
        disp = df_m[["emp_id", "job_role", "department", "job_level",
                      "overtime_hours", "work_life_balance", "absenteeism_days", "burn_prob", "burn_band"]].copy()
        disp["burn_prob"] = disp["burn_prob"].apply(lambda x: f"{x:.1%}")
        disp.columns = ["ID", "Role", "Dept", "Level", "Overtime Hrs", "WLB Score", "Absent Days", "Burnout Prob", "Status"]
        if bf != "All": disp = disp[disp["Status"] == bf]
        st.dataframe(disp.sort_values("Burnout Prob", ascending=False).head(50), use_container_width=True, hide_index=True)

    with t2:
        col1, col2 = st.columns(2)
        with col1:
            dept_burn = df_m.groupby("department")["burn_prob"].mean().sort_values(ascending=False).reset_index()
            fig = px.bar(dept_burn, x="burn_prob", y="department", orientation="h",
                         color="burn_prob", color_continuous_scale=[[0, "#fdebd0"], [1, C_BURNOUT]])
            styled_fig(fig, 320, "Avg Burnout Risk by Department", C_BURNOUT)
            fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig2 = px.scatter(df_m.sample(min(350, len(df_m))), x="overtime_hours", y="engagement_score",
                              color="burn_band", size="absenteeism_days",
                              color_discrete_map={"🔥 Critical": C_BURNOUT, "⚠️ Elevated": C_ATTRITION, "✅ Healthy": C_PROMOTION})
            styled_fig(fig2, 320, "Overtime vs Engagement — Burnout Signal", C_BURNOUT)
            fig2.update_layout(legend=legend_cfg())
            st.plotly_chart(fig2, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            travel_burn = df_m.groupby("travel_frequency")["burn_prob"].mean().reset_index()
            fig3 = px.bar(travel_burn, x="travel_frequency", y="burn_prob",
                          color="burn_prob", color_continuous_scale=[[0, "#fdebd0"], [1, C_BURNOUT]], text_auto=".2f")
            styled_fig(fig3, 280, "Burnout Risk by Travel Frequency")
            fig3.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig3, use_container_width=True)
        with col4:
            imp = pd.DataFrame({"Feature": feats, "Importance": m.feature_importances_}).sort_values("Importance", ascending=False).head(8)
            fig4 = px.bar(imp.sort_values("Importance"), x="Importance", y="Feature", orientation="h",
                          color="Importance", color_continuous_scale=[[0, "#fdebd0"], [1, C_BURNOUT]])
            styled_fig(fig4, 280, "Top Burnout Risk Drivers")
            fig4.update_layout(coloraxis_showscale=False)
            st.plotly_chart(fig4, use_container_width=True)

    with t3:
        st.markdown(f"<div style='font-family:{FD}; font-size:1.1rem; color:{C_INK}; margin-bottom:0.8rem;'>Assess an Employee's Burnout Risk</div>", unsafe_allow_html=True)
        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            p_age    = st.slider("Age", 22, 58, 34)
            p_ot     = st.slider("Overtime Hours/Month", 0, 30, 12)
            p_wlb    = st.slider("Work-Life Balance (1–5)", 1, 5, 2)
            p_jsat   = st.slider("Job Satisfaction (1–5)", 1, 5, 2)
            p_abs    = st.slider("Absenteeism Days/Year", 0, 20, 8)
        with cc2:
            p_eng    = st.slider("Engagement Score (1–10)", 1, 10, 4)
            p_train  = st.slider("Training Hours/Year", 0, 60, 15)
            p_mgr    = st.slider("Manager Rating (1–5)", 1.0, 5.0, 3.0, 0.1)
            p_peer   = st.slider("Peer Review Score (1–5)", 1.0, 5.0, 3.2, 0.1)
        with cc3:
            p_prom   = st.slider("Years Since Promotion", 0.0, 10.0, 4.0, 0.5)
            p_hike   = st.slider("Last Salary Hike %", 0.0, 30.0, 5.0, 0.5)
            p_yir    = st.slider("Years in Role", 0.5, 10.0, 3.5, 0.5)
            p_remote = st.slider("Remote Work %", 0, 100, 25, 5)
            p_dept   = st.selectbox("Department", sorted(df["department"].unique()), key="burn_dept")
            p_level  = st.selectbox("Job Level", ["Junior","Mid","Senior","Lead","Manager","Director"], key="burn_level")
            p_travel = st.selectbox("Travel Frequency", ["None","Rarely","Frequently"], key="burn_travel")

        if st.button("⚡ Assess Burnout Risk"):
            dept_enc  = sorted(df["department"].unique()).index(p_dept)
            level_enc = ["Director","Junior","Lead","Manager","Mid","Senior"].index(p_level)
            trav_enc  = ["Frequently","None","Rarely"].index(p_travel)
            pb_enc    = 0
            inp = pd.DataFrame([[p_age, p_ot, p_wlb, p_jsat, p_abs, p_eng, p_train,
                                  p_mgr, p_peer, p_prom, p_hike, p_yir, p_remote,
                                  dept_enc, level_enc, trav_enc]], columns=feats)
            prob = m.predict_proba(sc.transform(inp))[0][1]
            color = C_BURNOUT if prob > 0.70 else (C_ATTRITION if prob > 0.40 else C_PROMOTION)
            label = "CRITICAL BURNOUT RISK" if prob > 0.70 else ("ELEVATED RISK" if prob > 0.40 else "HEALTHY INDICATORS")
            rec   = "🔥 Immediate manager check-in, consider temporary workload reduction and EAP referral." if prob > 0.70 else \
                    ("⚠️ Schedule a wellness conversation, review workload and WLB conditions." if prob > 0.40 else "✅ Employee signals look healthy — continue regular engagement.")
            st.markdown(f"""<div class='result-box' style='border-color:{color}30; background:{C_SURFACE};'>
                <div style='font-family:{FD}; font-size:1.9rem; color:{color};'>{prob:.1%} — {label}</div>
                <div style='font-family:{FB}; color:{C_SUB}; font-size:0.88rem; margin-top:0.5rem;'>{rec}</div>
            </div>""", unsafe_allow_html=True)