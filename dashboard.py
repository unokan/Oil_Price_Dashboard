import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Bangchak Fuel Price Dashboard 2026", layout="wide"
)

ASSET_DIR = "dashboard_assets"


@st.cache_data
def load_data():
  clean_path = os.path.join(ASSET_DIR, "oil_clean.csv")
  feat_path = os.path.join(ASSET_DIR, "oil_forecast_features.csv")
  comp_path = os.path.join(ASSET_DIR, "model_comparison.csv")

  df_clean = pd.read_csv(clean_path)
  if "Date" in df_clean.columns:
    df_clean["Date"] = pd.to_datetime(df_clean["Date"])
    df_clean = df_clean.sort_values("Date").reset_index(drop=True)

  df_feat = pd.read_csv(feat_path) if os.path.exists(feat_path) else None
  df_comp = pd.read_csv(comp_path) if os.path.exists(comp_path) else None
  return df_clean, df_feat, df_comp


@st.cache_resource
def load_models():
  model_names = [
      "Gradient Boosting Regressor",
      "Random Forest Regressor",
      "Linear Regression",
  ]
  loaded = {}
  for name in model_names:
    fname = f"{name.lower().replace(' ', '_')}.joblib"
    fpath = os.path.join(ASSET_DIR, fname)
    if os.path.exists(fpath):
      loaded[name] = joblib.load(fpath)
  return loaded


df_clean, df_feat, df_comp = load_data()
models = load_models()

st.title("ระบบวิเคราะห์และพยากรณ์ราคาน้ำมันเชื้อเพลิงบางจาก (ปี 2026)")
st.caption(
    "แสดงผลจากชุดข้อมูล 62 รอบการประกาศราคาและการเปรียบเทียบโมเดล Machine"
    " Learning"
)

exclude_cols = {"Date", "Year", "Month", "Day"}
oil_cols = [
    c
    for c in df_clean.columns
    if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_clean[c])
]

st.sidebar.header("ตัวกรองข้อมูล")
selected_fuels = st.sidebar.multiselect(
    "เลือกประเภทน้ำมันเชื้อเพลิง",
    options=oil_cols,
    default=oil_cols[:4] if len(oil_cols) >= 4 else oil_cols,
)

if "Date" in df_clean.columns and not df_clean.empty:
  min_d = df_clean["Date"].min().date()
  max_d = df_clean["Date"].max().date()
  date_range = st.sidebar.date_input(
      "ช่วงวันที่ประกาศราคา", value=(min_d, max_d), min_value=min_d, max_value=max_d
  )
  if isinstance(date_range, tuple) and len(date_range) == 2:
    mask = (df_clean["Date"].dt.date >= date_range[0]) & (
        df_clean["Date"].dt.date <= date_range[1]
    )
    filtered_df = df_clean.loc[mask].copy()
  else:
    filtered_df = df_clean.copy()
else:
  filtered_df = df_clean.copy()

col1, col2, col3, col4 = st.columns(4)
col1.metric("จำนวนรอบประกาศราคา", f"{len(filtered_df)} รอบ")

if selected_fuels and not filtered_df.empty:
  main_fuel = selected_fuels[0]
  latest_val = filtered_df[main_fuel].iloc[-1]
  avg_val = filtered_df[main_fuel].mean()
  col2.metric(f"ราคาล่าสุด ({main_fuel})", f"{latest_val:.2f} บาท/ลิตร")
  col3.metric(f"ราคาเฉลี่ย ({main_fuel})", f"{avg_val:.2f} บาท/ลิตร")
else:
  col2.metric("ราคาล่าสุด", "-")
  col3.metric("ราคาเฉลี่ย", "-")

if df_comp is not None and not df_comp.empty:
  best_row = df_comp.iloc[0]
  mae_col = [c for c in df_comp.columns if "MAE" in c]
  mae_txt = f"{best_row[mae_col[0]]:.4f}" if mae_col else "-"
  col4.metric("โมเดล MAE ต่ำสุด", f"{best_row.iloc[0]} ({mae_txt})")
else:
  col4.metric("โมเดล MAE ต่ำสุด", "-")

tab1, tab2 = st.tabs(
    ["1. สำรวจแนวโน้มและการกระจายตัว", "2. ผลการพยากรณ์และทดลองทำนาย"]
)

with tab1:
  if not selected_fuels or filtered_df.empty:
    st.warning("กรุณาเลือกประเภทน้ำมันหรือช่วงวันที่ที่มีข้อมูล")
  else:
    st.subheader("แนวโน้มราคาน้ำมันตามรอบการประกาศราคา")
    if "Date" in filtered_df.columns:
      chart_df = filtered_df.set_index("Date")[selected_fuels]
      st.line_chart(chart_df)

    st.subheader("การกระจายตัวของราคา (Boxplot)")
    fig, ax = plt.subplots(figsize=(10, 4))
    filtered_df[selected_fuels].plot(kind="box", vert=False, ax=ax)
    ax.set_xlabel("Price (THB/Liter)")
    st.pyplot(fig)

    with st.expander("ดูตารางข้อมูลที่กรองแล้ว"):
      st.dataframe(filtered_df, use_container_width=True)

with tab2:
  st.subheader("ตารางเปรียบเทียบประสิทธิภาพทั้ง 3 โมเดล")
  if df_comp is not None:
    st.dataframe(df_comp, use_container_width=True)
  else:
    st.info("ไม่พบไฟล์ model_comparison.csv ในโฟลเดอร์ dashboard_assets")

  st.subheader("ทดลองพยากรณ์ด้วยโมเดลที่บันทึกไว้")
  if not models:
    st.info(
        "ยังไม่พบไฟล์โมเดล .joblib ในโฟลเดอร์ dashboard_assets"
        " (สามารถแนบโมเดลที่เทรนไว้เพิ่มได้)"
    )
  elif df_feat is not None and not df_feat.empty:
    chosen_model_name = st.selectbox("เลือกโมเดล", list(models.keys()))
    chosen_model = models[chosen_model_name]

    feature_cols = [
        c for c in df_feat.columns if pd.api.types.is_numeric_dtype(df_feat[c])
    ]
    sample_row = df_feat[feature_cols].iloc[[-1]].copy()

    st.write(
        "ค่าฟีเจอร์อ้างอิงล่าสุดจาก `oil_forecast_features.csv`"
        " (ปรับแก้ตัวเลขได้ตามต้องการ):"
    )
    edited_input = {}
    cols_ui = st.columns(3)
    for idx, col in enumerate(feature_cols):
      with cols_ui[idx % 3]:
        edited_input[col] = st.number_input(
            label=col, value=float(sample_row[col].iloc[0]), format="%.4f"
        )

    if st.button("พยากรณ์ราคา"):
      try:
        X_input = pd.DataFrame([edited_input])
        if hasattr(chosen_model, "feature_names_in_"):
          X_input = X_input[chosen_model.feature_names_in_]
        pred_val = chosen_model.predict(X_input)[0]
        st.success(
            f"ผลการพยากรณ์จาก **{chosen_model_name}**: **{pred_val:.2f}"
            " บาท/ลิตร**"
        )
      except Exception as e:
        st.error(
            f"พยากรณ์ไม่สำเร็จ กรุณาตรวจสอบคอลัมน์ฟีเจอร์ให้ตรงกับตอนเทรน: {e}"
        )
  else:
    st.info(
        "ไม่พบไฟล์ oil_forecast_features.csv สำหรับสร้างฟอร์มกรอกฟีเจอร์พยากรณ์"
    )
