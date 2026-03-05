"""
DataMind AI – Interactive Analytics Platform
=============================================
A Streamlit app that lets non-technical users upload datasets
and explore them using AI-powered insights and visualizations.

Dependencies:
    pip install streamlit pandas plotly openpyxl anthropic

Run:
    streamlit run app.py
"""

import io
import re
import warnings
import anthropic
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DataMind AI",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# CUSTOM CSS  (clean dark theme)
# ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #0E1117; }
.metric-card {
    background: #1A1D27; border: 1px solid #2A2D3E;
    border-radius: 10px; padding: 16px 20px; text-align: center;
}
.metric-card .value { font-size: 28px; font-weight: 700; color: #4FFFB0; }
.metric-card .label { font-size: 13px; color: #8B95B0; margin-top: 4px; }
.insight-box {
    background: #111A14; border: 1px solid #1E3B28;
    border-left: 4px solid #4FFFB0;
    border-radius: 8px; padding: 14px 18px; margin-bottom: 10px;
}
.chat-user {
    background: #1A2540; border-radius: 10px;
    padding: 12px 16px; margin: 8px 0; text-align: right;
}
.chat-ai {
    background: #111A14; border: 1px solid #1E3B28;
    border-radius: 10px; padding: 12px 16px; margin: 8px 0;
}
div[data-testid="stSidebarContent"] { background: #111318; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────
for key, default in {
    "df": None,
    "file_name": None,
    "chat_history": [],
    "insights": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─────────────────────────────────────────────────────────────
# HELPER: load file
# ─────────────────────────────────────────────────────────────
def load_file(uploaded) -> pd.DataFrame:
    name = uploaded.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded)
    elif name.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded)
    else:
        st.error("Unsupported file type. Please upload CSV or Excel.")
        return None

# ─────────────────────────────────────────────────────────────
# HELPER: build dataset summary for AI context
# ─────────────────────────────────────────────────────────────
def build_context(df: pd.DataFrame, max_rows: int = 6) -> str:
    buf = io.StringIO()
    df.info(buf=buf)
    info_str = buf.getvalue()

    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()

    stats = df[num_cols].describe().to_string() if num_cols else "No numeric columns."

    missing = df.isnull().sum()
    missing_str = missing[missing > 0].to_string() if missing.any() else "None"

    sample = df.head(max_rows).to_string(index=False)

    return f"""
DATASET: {st.session_state.file_name}
Shape: {df.shape[0]} rows × {df.shape[1]} columns
Columns: {', '.join(df.columns.tolist())}
Numeric columns: {', '.join(num_cols) or 'None'}
Categorical columns: {', '.join(cat_cols) or 'None'}

STATISTICS:
{stats}

MISSING VALUES:
{missing_str}

SAMPLE (first {max_rows} rows):
{sample}
"""

# ─────────────────────────────────────────────────────────────
# HELPER: call Claude AI
# ─────────────────────────────────────────────────────────────
def ask_claude(user_message: str, context: str, history: list) -> str:
    client = anthropic.Anthropic()
    system = f"""You are DataMind, an expert data analyst AI assistant.
You help non-technical business users understand their data clearly.

Here is the dataset you are analysing:
{context}

Guidelines:
- Answer in plain business language, no jargon
- Use bullet points and structure when helpful
- Give specific numbers from the data when possible
- If the user asks for a chart, describe what it should show
- Be concise but thorough
- When asked for insights, highlight the most important findings
"""
    messages = []
    for h in history:
        messages.append({"role": "user", "content": h["user"]})
        messages.append({"role": "assistant", "content": h["assistant"]})
    messages.append({"role": "user", "content": user_message})

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        system=system,
        messages=messages,
    )
    return response.content[0].text

# ─────────────────────────────────────────────────────────────
# HELPER: auto-generate insights
# ─────────────────────────────────────────────────────────────
def generate_insights(df: pd.DataFrame, context: str) -> str:
    client = anthropic.Anthropic()
    prompt = f"""Analyse this dataset and provide exactly 5 key business insights.
Each insight should start with an emoji, then a bolded title, then 1-2 sentences.
Focus on what matters most to a business user.
Be specific with numbers.

{context}"""
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text

# ─────────────────────────────────────────────────────────────
# HELPER: create auto visualizations
# ─────────────────────────────────────────────────────────────
def create_visualizations(df: pd.DataFrame):
    """Return a list of (title, plotly_figure) tuples."""
    figs = []
    num_cols = df.select_dtypes(include="number").columns.tolist()
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    date_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()

    # Try to detect date columns stored as strings
    for col in cat_cols[:]:
        try:
            parsed = pd.to_datetime(df[col], infer_datetime_format=True, errors="coerce")
            if parsed.notna().sum() > len(df) * 0.7:
                df[col + "_date"] = parsed
                date_cols.append(col + "_date")
        except Exception:
            pass

    # 1. Histograms for numeric columns (up to 3)
    for col in num_cols[:3]:
        fig = px.histogram(
            df, x=col, nbins=30,
            title=f"Distribution of {col}",
            color_discrete_sequence=["#4FFFB0"],
            template="plotly_dark",
        )
        fig.update_layout(bargap=0.05)
        figs.append((f"📊 Distribution: {col}", fig))

    # 2. Bar chart for top categorical column
    if cat_cols and num_cols:
        cat = cat_cols[0]
        num = num_cols[0]
        top = df.groupby(cat)[num].sum().nlargest(10).reset_index()
        fig = px.bar(
            top, x=cat, y=num,
            title=f"Top 10 {cat} by {num}",
            color=num,
            color_continuous_scale="Teal",
            template="plotly_dark",
        )
        figs.append((f"📈 Top {cat} by {num}", fig))

    # 3. Line chart for time-series
    if date_cols and num_cols:
        dcol = date_cols[0]
        ncol = num_cols[0]
        ts = df[[dcol, ncol]].dropna().sort_values(dcol)
        fig = px.line(
            ts, x=dcol, y=ncol,
            title=f"{ncol} over time",
            color_discrete_sequence=["#4FFFB0"],
            template="plotly_dark",
        )
        figs.append((f"📉 Trend: {ncol}", fig))

    # 4. Correlation heatmap (numeric)
    if len(num_cols) >= 3:
        corr = df[num_cols].corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            title="Correlation Heatmap",
            color_continuous_scale="RdBu",
            template="plotly_dark",
            aspect="auto",
        )
        figs.append(("🔥 Correlation Heatmap", fig))

    # 5. Scatter (first two numeric cols)
    if len(num_cols) >= 2:
        color_arg = {"color": cat_cols[0]} if cat_cols else {}
        fig = px.scatter(
            df, x=num_cols[0], y=num_cols[1],
            title=f"{num_cols[0]} vs {num_cols[1]}",
            template="plotly_dark",
            opacity=0.7,
            **color_arg,
        )
        figs.append((f"🔵 {num_cols[0]} vs {num_cols[1]}", fig))

    return figs

# ─────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ DataMind AI")
    st.caption("Interactive Analytics Platform")
    st.divider()

    # API key
    api_key = st.text_input("🔑 Anthropic API Key", type="password", placeholder="sk-ant-...")
    if api_key:
        import os
        os.environ["ANTHROPIC_API_KEY"] = api_key

    st.divider()

    # File upload
    st.markdown("### 📂 Upload Dataset")
    uploaded = st.file_uploader(
        "CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Upload your data file to get started",
    )

    if uploaded:
        df = load_file(uploaded)
        if df is not None:
            st.session_state.df = df
            st.session_state.file_name = uploaded.name
            st.session_state.insights = None  # reset on new upload
            st.success(f"✅ Loaded **{uploaded.name}**")

    # Dataset info
    if st.session_state.df is not None:
        df = st.session_state.df
        st.divider()
        st.markdown("### 📋 Dataset Info")
        st.markdown(f"""
- **Rows:** {df.shape[0]:,}
- **Columns:** {df.shape[1]}
- **File:** {st.session_state.file_name}
        """)
        st.markdown("**Columns:**")
        for col in df.columns:
            dtype = str(df[col].dtype)
            icon = "🔢" if "int" in dtype or "float" in dtype else "📅" if "date" in dtype else "🔤"
            st.caption(f"{icon} {col} `{dtype}`")

    st.divider()
    st.caption("Powered by Claude AI · Built with Streamlit")

# ─────────────────────────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────────────────────────
if st.session_state.df is None:
    # Welcome screen
    st.markdown("""
    <div style='text-align:center;padding:60px 0 20px'>
        <div style='font-size:64px'>📊</div>
        <h1 style='color:#E8EAF0;margin-bottom:8px'>DataMind AI Analytics</h1>
        <p style='color:#8B95B0;font-size:16px;max-width:500px;margin:0 auto'>
        Upload any CSV or Excel dataset and instantly get AI-powered insights,
        interactive charts, and a conversational analyst — no coding needed.
        </p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    for col, icon, title, desc in [
        (c1, "📂", "Upload Data", "CSV & Excel supported"),
        (c2, "🔍", "Auto Insights", "AI-generated analysis"),
        (c3, "📈", "Smart Charts", "Interactive visualizations"),
        (c4, "💬", "AI Chat", "Ask anything about your data"),
    ]:
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <div style='font-size:28px'>{icon}</div>
                <div style='font-size:15px;font-weight:700;color:#E8EAF0;margin-top:8px'>{title}</div>
                <div style='font-size:12px;color:#8B95B0;margin-top:4px'>{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    st.info("👈 Upload your dataset using the sidebar to get started. Also enter your Anthropic API key.")
    st.stop()

# ─────── Data is loaded ──────────────────────────────────────
df = st.session_state.df
context = build_context(df)

tab1, tab2, tab3, tab4 = st.tabs(["📋 Data Preview", "🔍 Auto Insights", "📈 Charts", "💬 AI Chat"])

# ─────────────────────────────────────────────────────────────
# TAB 1 – DATA PREVIEW
# ─────────────────────────────────────────────────────────────
with tab1:
    st.subheader("Dataset Overview")

    # Top metrics
    m1, m2, m3, m4 = st.columns(4)
    num_cols = df.select_dtypes(include="number").columns.tolist()
    missing_pct = round(df.isnull().sum().sum() / df.size * 100, 1)
    dupes = df.duplicated().sum()

    for col, val, lbl in [
        (m1, f"{df.shape[0]:,}", "Total Rows"),
        (m2, df.shape[1], "Total Columns"),
        (m3, f"{missing_pct}%", "Missing Values"),
        (m4, dupes, "Duplicate Rows"),
    ]:
        with col:
            st.markdown(f"""
            <div class='metric-card'>
                <div class='value'>{val}</div>
                <div class='label'>{lbl}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # Column types summary
    with st.expander("📊 Column Summary", expanded=True):
        col_info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Non-Null": df.notnull().sum().values,
            "Null": df.isnull().sum().values,
            "Unique": df.nunique().values,
        })
        st.dataframe(col_info, use_container_width=True, hide_index=True)

    # Data preview
    with st.expander("🗂 Data Preview (first 100 rows)", expanded=True):
        st.dataframe(df.head(100), use_container_width=True)

    # Descriptive stats
    if num_cols:
        with st.expander("📐 Descriptive Statistics"):
            st.dataframe(df[num_cols].describe().round(2), use_container_width=True)

# ─────────────────────────────────────────────────────────────
# TAB 2 – AUTO INSIGHTS
# ─────────────────────────────────────────────────────────────
with tab2:
    st.subheader("🔍 AI-Generated Insights")

    if not st.session_state.get("ANTHROPIC_API_KEY") and not __import__("os").environ.get("ANTHROPIC_API_KEY"):
        st.warning("Enter your Anthropic API key in the sidebar to generate AI insights.")
    else:
        if st.session_state.insights is None:
            with st.spinner("🤖 Analysing your dataset…"):
                try:
                    st.session_state.insights = generate_insights(df, context)
                except Exception as e:
                    st.error(f"AI error: {e}")
                    st.session_state.insights = ""

        if st.session_state.insights:
            for line in st.session_state.insights.strip().split("\n"):
                if line.strip():
                    st.markdown(f"<div class='insight-box'>{line}</div>", unsafe_allow_html=True)

        if st.button("🔄 Regenerate Insights"):
            st.session_state.insights = None
            st.rerun()

    st.markdown("---")
    st.subheader("📊 Quick Stats")

    # Missing values chart
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if not missing.empty:
        fig = px.bar(
            x=missing.index, y=missing.values,
            labels={"x": "Column", "y": "Missing Count"},
            title="Missing Values by Column",
            color=missing.values,
            color_continuous_scale="Reds",
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("✅ No missing values found in the dataset.")

    # Top categories
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    if cat_cols:
        chosen_cat = st.selectbox("View value distribution for:", cat_cols)
        top_vals = df[chosen_cat].value_counts().head(15)
        fig = px.bar(
            x=top_vals.index, y=top_vals.values,
            labels={"x": chosen_cat, "y": "Count"},
            title=f"Top values in '{chosen_cat}'",
            color=top_vals.values,
            color_continuous_scale="Teal",
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────
# TAB 3 – CHARTS
# ─────────────────────────────────────────────────────────────
with tab3:
    st.subheader("📈 Visualizations")

    auto_tab, custom_tab = st.tabs(["🤖 Auto Charts", "🎛 Custom Chart"])

    with auto_tab:
        with st.spinner("Generating charts…"):
            figs = create_visualizations(df.copy())
        if figs:
            for i in range(0, len(figs), 2):
                cols = st.columns(2)
                for j, col in enumerate(cols):
                    if i + j < len(figs):
                        title, fig = figs[i + j]
                        with col:
                            st.markdown(f"**{title}**")
                            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough data to auto-generate charts.")

    with custom_tab:
        st.markdown("Build your own chart:")
        num_cols = df.select_dtypes(include="number").columns.tolist()
        all_cols = df.columns.tolist()

        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            chart_type = st.selectbox("Chart type", ["Bar", "Line", "Scatter", "Histogram", "Box", "Pie"])
        with cc2:
            x_col = st.selectbox("X axis", all_cols)
        with cc3:
            y_col = st.selectbox("Y axis", num_cols if num_cols else all_cols)

        color_col = st.selectbox("Color by (optional)", ["None"] + all_cols)
        color_arg = {} if color_col == "None" else {"color": color_col}

        if st.button("🎨 Generate Chart"):
            try:
                if chart_type == "Bar":
                    fig = px.bar(df, x=x_col, y=y_col, template="plotly_dark", **color_arg)
                elif chart_type == "Line":
                    fig = px.line(df.sort_values(x_col), x=x_col, y=y_col, template="plotly_dark", **color_arg)
                elif chart_type == "Scatter":
                    fig = px.scatter(df, x=x_col, y=y_col, template="plotly_dark", **color_arg)
                elif chart_type == "Histogram":
                    fig = px.histogram(df, x=x_col, template="plotly_dark", color_discrete_sequence=["#4FFFB0"])
                elif chart_type == "Box":
                    fig = px.box(df, x=x_col, y=y_col, template="plotly_dark", **color_arg)
                elif chart_type == "Pie":
                    counts = df[x_col].value_counts().head(10)
                    fig = px.pie(values=counts.values, names=counts.index, template="plotly_dark")
                st.plotly_chart(fig, use_container_width=True)
            except Exception as e:
                st.error(f"Chart error: {e}")

# ─────────────────────────────────────────────────────────────
# TAB 4 – AI CHAT
# ─────────────────────────────────────────────────────────────
with tab4:
    st.subheader("💬 AI Data Assistant")
    st.caption("Ask anything about your dataset in plain English.")

    # Check API key
    import os
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY"))

    if not has_key:
        st.warning("Enter your Anthropic API key in the sidebar to use the AI assistant.")
    else:
        # Render chat history
        for turn in st.session_state.chat_history:
            st.markdown(f"<div class='chat-user'>👤 **You:** {turn['user']}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='chat-ai'>⚡ **DataMind AI:**\n\n{turn['assistant']}</div>", unsafe_allow_html=True)

        # Suggested questions
        if not st.session_state.chat_history:
            st.markdown("**💡 Try asking:**")
            suggestions = [
                "What are the key insights in this dataset?",
                "Which column has the most missing data?",
                "What trends should I focus on?",
                "Are there any anomalies or outliers?",
                "Give me an executive summary of this data.",
            ]
            cols = st.columns(len(suggestions))
            for i, (col, q) in enumerate(zip(cols, suggestions)):
                with col:
                    if st.button(q, key=f"sug_{i}", use_container_width=True):
                        st.session_state._prefill = q
                        st.rerun()

        # Input
        prefill = st.session_state.pop("_prefill", "")
        user_input = st.chat_input("Ask a question about your data…") or prefill

        if user_input:
            with st.spinner("🤖 Thinking…"):
                try:
                    reply = ask_claude(user_input, context, st.session_state.chat_history)
                    st.session_state.chat_history.append({"user": user_input, "assistant": reply})
                    st.rerun()
                except Exception as e:
                    st.error(f"AI error: {e}")

        if st.session_state.chat_history:
            if st.button("🗑 Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()
