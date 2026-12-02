import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Page setup
st.set_page_config(
    page_title="Employee Salaries | Salary Intelligence",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for Modern Glassmorphism & SaaS Look
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    .hero-box {
        background: linear-gradient(90deg, #3b82f6 0%, #8b5cf6 50%, #ec4899 100%);
        padding: 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(139, 92, 246, 0.3);
    }
    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: white;
        margin: 0;
    }
    .hero-sub {
        font-size: 1.05rem;
        color: #e0e7ff;
        margin-top: 0.4rem;
    }
    .kpi-card {
        background: rgba(30, 41, 59, 0.75);
        border: 1px solid rgba(148, 163, 184, 0.2);
        backdrop-filter: blur(12px);
        padding: 1.4rem;
        border-radius: 14px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
    }
    .kpi-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 700;
        color: #38bdf8;
        margin-top: 0.3rem;
    }
    .kpi-value-green {
        font-size: 2.1rem;
        font-weight: 800;
        color: #34d399;
        margin-top: 0.3rem;
    }
</style>
""", unsafe_allow_html=True)

# Load Assets
@st.cache_resource
def load_assets():
    model = joblib.load("linear_regression_model.joblib")
    encoder = joblib.load("encoder.joblib")
    scaler = joblib.load("scaler.joblib")
    df = pd.read_csv("salary/Employee_Salaries.csv")
    return model, encoder, scaler, df

model, encoder, scaler, df = load_assets()
salary_col = [c for c in df.columns if "salary" in c.lower()][0]

# Hero Header Banner
st.markdown("""
<div class="hero-box">
    <div class="hero-title"> Employee Salaries—Prediction</div>
    <div class="hero-sub">Interactive Machine Learning Salary Estimator & Department Analytics</div>
</div>
""", unsafe_allow_html=True)

# Extract Columns
cat_cols = list(encoder.feature_names_in_) if hasattr(encoder, "feature_names_in_") else df.select_dtypes(include=["object", "category"]).columns.tolist()
encoded_count = len(encoder.get_feature_names_out(cat_cols))
num_count = scaler.n_features_in_ - encoded_count
target_keywords = ["salary", "base_salary", "base salary"]
all_num = df.select_dtypes(include=[np.number]).columns.tolist()
num_cols = [c for c in all_num if c.lower() not in target_keywords][:num_count]

# Input Section inside a clean Container on Main Screen
with st.container(border=True):
    st.markdown("### 🎯 Configure Employee Profile")
    user_cat = {}
    filtered_df = df.copy()
    
    # Categorical Dropdowns in Columns
    cols_ui = st.columns(len(cat_cols))
    for idx, col in enumerate(cat_cols):
        options = sorted(filtered_df[col].dropna().unique().tolist())
        if not options:
            options = sorted(df[col].dropna().unique().tolist())
        selected = cols_ui[idx].selectbox(f"{col.replace('_', ' ')}", options)
        user_cat[col] = selected
        if col in ["Department", "Department_Name"]:
            filtered_df = filtered_df[filtered_df[col] == selected]

    # Numeric Sliders / Inputs in Columns
    user_num = {}
    num_ui = st.columns(len(num_cols))
    for idx, col in enumerate(num_cols):
        min_val = float(df[col].min())
        max_val = float(df[col].max())
        default_val = float(df[col].median())
        user_num[col] = num_ui[idx].number_input(f"{col.replace('_', ' ')} ($)", min_value=min_val, max_value=max_val, value=default_val, step=50.0)

# Live Prediction Calculation
cat_df = pd.DataFrame([user_cat])
encoded_data = encoder.transform(cat_df)
if hasattr(encoded_data, "toarray"):
    encoded_data = encoded_data.toarray()

num_df = pd.DataFrame([user_num]).values
combined_input = np.hstack([num_df, encoded_data])
scaled_input = scaler.transform(combined_input)
predicted_salary = model.predict(scaled_input)[0]

dept_col = cat_cols[0]
dept_df = df[df[dept_col] == user_cat[dept_col]]
dept_avg = dept_df[salary_col].mean()
diff = predicted_salary - dept_avg
diff_sign = "+" if diff >= 0 else ""

st.markdown("<br>", unsafe_allow_html=True)

# 3 Glowing KPI Cards
k1, k2, k3 = st.columns(3)
with k1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Predicted Annual Salary</div>
        <div class="kpi-value-green">${predicted_salary:,.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with k2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">{user_cat[dept_col]} Dept Benchmark</div>
        <div class="kpi-value">${dept_avg:,.2f}</div>
    </div>
    """, unsafe_allow_html=True)

with k3:
    diff_color = "#34d399" if diff >= 0 else "#f87171"
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-label">Variance vs Dept Avg</div>
        <div class="kpi-value" style="color: {diff_color};">{diff_sign}${diff:,.2f}</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Interactive Plotly Charts Row
c1, c2 = st.columns([1, 1.4])

with c1:
    # Speedometer Gauge Chart
    max_sal = float(df[salary_col].max())
    fig_gauge = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=predicted_salary,
        delta={'reference': dept_avg, 'increasing': {'color': "#34d399"}, 'decreasing': {'color': "#f87171"}},
        title={'text': "Salary Positioning Gauge", 'font': {'color': 'white', 'size': 18}},
        number={'prefix': "$", 'font': {'color': '#38bdf8'}},
        gauge={
            'axis': {'range': [0, max_sal], 'tickcolor': "white"},
            'bar': {'color': "#8b5cf6"},
            'bgcolor': "rgba(30,41,59,0.5)",
            'steps': [
                {'range': [0, dept_avg * 0.8], 'color': 'rgba(59, 130, 246, 0.2)'},
                {'range': [dept_avg * 0.8, dept_avg * 1.2], 'color': 'rgba(139, 92, 246, 0.3)'},
                {'range': [dept_avg * 1.2, max_sal], 'color': 'rgba(236, 72, 153, 0.3)'}
            ],
            'threshold': {'line': {'color': "#34d399", 'width': 4}, 'thickness': 0.75, 'value': dept_avg}
        }
    ))
    fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"}, height=340, margin=dict(t=50, b=20, l=30, r=30))
    st.plotly_chart(fig_gauge, use_container_width=True)

with c2:
    # Interactive Top Departments Bar Chart
    top_depts = df.groupby(dept_col)[salary_col].mean().sort_values(ascending=True).tail(10).reset_index()
    fig_bar = px.bar(
        top_depts,
        x=salary_col,
        y=dept_col,
        orientation='h',
        title="Top 10 Departments by Average Compensation",
        color=salary_col,
        color_continuous_scale="Purples"
    )
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={'color': "white"},
        xaxis_title="Average Salary ($)",
        yaxis_title="",
        coloraxis_showscale=False,
        height=340,
        margin=dict(t=50, b=20, l=20, r=20)
    )
    st.plotly_chart(fig_bar, use_container_width=True)

# Expandable Data Explorer
with st.expander("🔍 View Filtered Department Records"):
    st.dataframe(dept_df.head(50), use_container_width=True)