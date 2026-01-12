
---

### app.py

```python
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import altair as alt
import seaborn as sns
import pydeck as pdk
from io import BytesIO
from sklearn.preprocessing import StandardScaler
import os
from datetime import datetime

st.set_page_config(page_title="Brilliant DataViz Dashboard", layout="wide", initial_sidebar_state="expanded")

# -------------------------
# Custom CSS for unique look
# -------------------------
CUSTOM_CSS = """
<style>
/* page background */
[data-testid="stAppViewContainer"] {
  background: linear-gradient(180deg, #0f172a 0%, #071029 100%);
  color: #e6eef8;
}

/* main container */
section.main > div {
  background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
  border-radius: 12px;
  padding: 18px;
}

/* header */
.header {
  display:flex;
  align-items:center;
  gap:16px;
}
.brand {
  font-size:28px;
  font-weight:700;
  color:#a7f3d0;
  letter-spacing:0.6px;
}
.subtitle {
  color:#c7d2fe;
  font-size:13px;
  margin-top:4px;
}

/* KPI cards */
.kpi {
  background: linear-gradient(90deg, rgba(255,255,255,0.03), rgba(255,255,255,0.01));
  border-radius:10px;
  padding:12px;
  box-shadow: 0 4px 18px rgba(2,6,23,0.6);
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# -------------------------
# Helper functions
# -------------------------
@st.cache_data(show_spinner=False)
def list_csv_files(data_dir="data"):
    if not os.path.exists(data_dir):
        return []
    files = [f for f in os.listdir(data_dir) if f.lower().endswith(".csv")]
    return files

@st.cache_data(show_spinner=False)
def load_csv(path, nrows=None):
    # Try common encodings and separators
    encodings = ["utf-8", "latin1", "utf-16"]
    seps = [",", ";", "\t"]
    for enc in encodings:
        for sep in seps:
            try:
                df = pd.read_csv(path, sep=sep, encoding=enc, nrows=nrows)
                return df
            except Exception:
                continue
    # fallback
    return pd.read_csv(path, engine="python", error_bad_lines=False)

def detect_lat_lon(df):
    cols = [c.lower() for c in df.columns]
    lat_candidates = [c for c in df.columns if c.lower() in ("lat", "latitude")]
    lon_candidates = [c for c in df.columns if c.lower() in ("lon", "lng", "longitude")]
    if lat_candidates and lon_candidates:
        return lat_candidates[0], lon_candidates[0]
    return None, None

def compute_kpis(df):
    numeric = df.select_dtypes(include=[np.number])
    kpis = {}
    if not numeric.empty:
        kpis["Rows"] = len(df)
        kpis["Columns"] = len(df.columns)
        kpis["Numeric Columns"] = len(numeric.columns)
        # top numeric summary
        kpis["Mean of first numeric"] = numeric.iloc[:,0].mean()
        kpis["Median of first numeric"] = numeric.iloc[:,0].median()
    else:
        kpis["Rows"] = len(df)
        kpis["Columns"] = len(df.columns)
    return kpis

def to_excel_bytes(df):
    buffer = BytesIO()
    df.to_excel(buffer, index=False)
    buffer.seek(0)
    return buffer

# -------------------------
# Sidebar controls
# -------------------------
st.sidebar.markdown("<div class='header'><div class='brand'>Brilliant</div></div>", unsafe_allow_html=True)
st.sidebar.markdown("<div class='subtitle'>Interactive Data Explorer</div>", unsafe_allow_html=True)
st.sidebar.write("")

csv_files = list_csv_files()
if not csv_files:
    st.sidebar.warning("No CSV files found in `data/`. Add CSV files to the `data` folder in the repo.")
    st.stop()

selected_file = st.sidebar.selectbox("Select CSV file", csv_files)
file_path = os.path.join("data", selected_file)

# Load data
with st.spinner("Loading data..."):
    df = load_csv(file_path)

# -------------------------
# Top area
# -------------------------
st.markdown("<div style='display:flex;justify-content:space-between;align-items:center'>"
            "<div><h1 style='color:#a7f3d0;margin:0'>Brilliant DataViz Dashboard</h1>"
            "<p style='color:#c7d2fe;margin:0'>Smart, fast, and beautiful visual exploration</p></div>"
            "<div style='text-align:right;color:#9ca3af'>File: <b>{}</b></div></div>".format(selected_file), unsafe_allow_html=True)

# Preview and types
st.markdown("### Data preview")
col1, col2 = st.columns([2,1])
with col1:
    st.dataframe(df.head(100), use_container_width=True)
with col2:
    st.markdown("#### Column types")
    types = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str)})
    st.table(types)

# -------------------------
# Filters
# -------------------------
st.markdown("---")
st.markdown("### Filters and quick KPIs")
filter_cols = st.multiselect("Pick columns to create filters for", df.columns.tolist(), default=df.columns[:3].tolist())

filtered_df = df.copy()
for col in filter_cols:
    if pd.api.types.is_numeric_dtype(df[col]):
        min_val = float(df[col].min(skipna=True))
        max_val = float(df[col].max(skipna=True))
        step = (max_val - min_val) / 100 if max_val != min_val else 1
        rng = st.slider(f"{col} range", min_val, max_val, (min_val, max_val), step=step)
        filtered_df = filtered_df[filtered_df[col].between(rng[0], rng[1])]
    elif pd.api.types.is_datetime64_any_dtype(df[col]) or pd.api.types.is_object_dtype(df[col]) and pd.to_datetime(df[col], errors="coerce").notna().any():
        try:
            dates = pd.to_datetime(df[col], errors="coerce")
            min_date = dates.min()
            max_date = dates.max()
            sel = st.date_input(f"{col} date range", value=(min_date.date() if pd.notna(min_date) else None, max_date.date() if pd.notna(max_date) else None))
            if sel and len(sel) == 2 and sel[0] and sel[1]:
                start, end = pd.to_datetime(sel[0]), pd.to_datetime(sel[1])
                filtered_df = filtered_df[(pd.to_datetime(df[col], errors="coerce") >= start) & (pd.to_datetime(df[col], errors="coerce") <= end)]
        except Exception:
            vals = df[col].dropna().unique().tolist()
            sel = st.multiselect(f"{col} values", vals, default=vals[:5])
            filtered_df = filtered_df[filtered_df[col].isin(sel)]
    else:
        vals = df[col].dropna().unique().tolist()
        sel = st.multiselect(f"{col} values", vals, default=vals[:5])
        filtered_df = filtered_df[filtered_df[col].isin(sel)]

kpis = compute_kpis(filtered_df)
k1, k2, k3, k4 = st.columns(4)
k1.metric("Rows", kpis.get("Rows", "—"))
k2.metric("Columns", kpis.get("Columns", "—"))
k3.metric("Numeric Columns", kpis.get("Numeric Columns", "—"))
k4.metric("Mean first numeric", round(kpis.get("Mean of first numeric", 0), 2) if "Mean of first numeric" in kpis else "—")

# -------------------------
# Charts area
# -------------------------
st.markdown("---")
st.markdown("### Visualizations")
chart_col1, chart_col2 = st.columns([2,1])

with chart_col1:
    chart_type = st.selectbox("Chart type", ["Auto suggestion", "Time series", "Bar", "Histogram", "Scatter", "Correlation heatmap"])
    if chart_type == "Auto suggestion":
        # pick sensible defaults
        numeric_cols = filtered_df.select_dtypes(include=[np.number]).columns.tolist()
        date_cols = [c for c in filtered_df.columns if pd.api.types.is_datetime64_any_dtype(filtered_df[c]) or pd.to_datetime(filtered_df[c], errors="coerce").notna().any()]
        if date_cols and numeric_cols:
            chart_type = "Time series"
        elif numeric_cols and len(numeric_cols) >= 2:
            chart_type = "Scatter"
        elif numeric_cols:
            chart_type = "Histogram"
        else:
            chart_type = "Bar"

    if chart_type == "Time series":
        date_col = st.selectbox("Date column", [None] + date_cols if 'date_cols' in locals() else [None])
        y_col = st.selectbox("Value column", filtered_df.select_dtypes(include=[np.number]).columns.tolist())
        if date_col and y_col:
            df_ts = filtered_df.copy()
            df_ts[date_col] = pd.to_datetime(df_ts[date_col], errors="coerce")
            df_ts = df_ts.dropna(subset=[date_col, y_col])
            fig = px.line(df_ts.sort_values(date_col), x=date_col, y=y_col, title=f"{y_col} over time")
            st.plotly_chart(fig, use_container_width=True)
    elif chart_type == "Bar":
        cat_col = st.selectbox("Category column", filtered_df.select_dtypes(include=['object','category']).columns.tolist())
        val_col = st.selectbox("Value column", filtered_df.select_dtypes(include=[np.number]).columns.tolist())
        if cat_col and val_col:
            agg = filtered_df.groupby(cat_col)[val_col].mean().reset_index().sort_values(val_col, ascending=False)
            fig = px.bar(agg, x=cat_col, y=val_col, title=f"Average {val_col} by {cat_col}")
            st.plotly_chart(fig, use_container_width=True)
    elif chart_type == "Histogram":
        num_col = st.selectbox("Numeric column", filtered_df.select_dtypes(include=[np.number]).columns.tolist())
        bins = st.slider("Bins", 5, 200, 30)
        if num_col:
            fig = px.histogram(filtered_df, x=num_col, nbins=bins, title=f"Distribution of {num_col}")
            st.plotly_chart(fig, use_container_width=True)
    elif chart_type == "Scatter":
        num_cols = filtered_df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) >= 2:
            x_col = st.selectbox("X axis", num_cols, index=0)
            y_col = st.selectbox("Y axis", num_cols, index=1)
            color_col = st.selectbox("Color by (optional)", [None] + filtered_df.columns.tolist())
            fig = px.scatter(filtered_df, x=x_col, y=y_col, color=color_col, title=f"{y_col} vs {x_col}", trendline="ols")
            st.plotly_chart(fig, use_container_width=True)
    elif chart_type == "Correlation heatmap":
        num = filtered_df.select_dtypes(include=[np.number])
        if not num.empty:
            corr = num.corr()
            fig = px.imshow(corr, text_auto=True, aspect="auto", title="Correlation matrix")
            st.plotly_chart(fig, use_container_width=True)

with chart_col2:
    st.markdown("#### Quick insights")
    st.write("Top 5 columns by missing values")
    miss = (filtered_df.isna().sum() / len(filtered_df)).sort_values(ascending=False).head(5)
    st.table(miss)

# -------------------------
# Map view if lat lon present
# -------------------------
lat_col, lon_col = detect_lat_lon(filtered_df)
if lat_col and lon_col:
    st.markdown("---")
    st.markdown("### Map view")
    map_df = filtered_df.dropna(subset=[lat_col, lon_col])
    if not map_df.empty:
        midpoint = (map_df[lat_col].mean(), map_df[lon_col].mean())
        st.pydeck_chart(pdk.Deck(
            map_style='mapbox://styles/mapbox/light-v9',
            initial_view_state=pdk.ViewState(
                latitude=midpoint[0],
                longitude=midpoint[1],
                zoom=10,
                pitch=40,
            ),
            layers=[
                pdk.Layer(
                    'ScatterplotLayer',
                    data=map_df,
                    get_position=[lon_col, lat_col],
                    get_color='[255, 140, 0, 160]',
                    get_radius=100,
                )
            ],
        ))
    else:
        st.info("No valid lat/lon rows to display on the map.")

# -------------------------
# Download filtered data
# -------------------------
st.markdown("---")
st.markdown("### Export")
st.download_button("Download filtered data as Excel", data=to_excel_bytes(filtered_df), file_name=f"filtered_{selected_file.replace('.csv','.xlsx')}", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# -------------------------
# Footer
# -------------------------
st.markdown("<div style='text-align:center;color:#9ca3af;margin-top:18px'>Built with care for brilliant insights</div>", unsafe_allow_html=True)