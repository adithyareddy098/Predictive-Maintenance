import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

st.set_page_config(page_title="Predictive Maintenance", page_icon="⚙️", layout="wide")

# ==========================================
# PREMIUM UI/UX CUSTOM CSS
# ==========================================
st.markdown("""
    <style>
    /* Fix Bouncy Scrolling */
    html, body, [data-testid="stAppViewContainer"] {
        overscroll-behavior-y: none !important;
        overscroll-behavior-x: none !important;
        overflow-x: hidden !important;
    }
    
    /* 
       THE BACKGROUND FIX 
       Forces a soft frosted lavender-to-slate gradient instead of plain white.
    */
    .stApp {
        background: linear-gradient(135deg, #f3edf9 0%, #ffffff 45%, #eef1f6 100%) !important;
    }
    
    /* Glowing Headings */
    h1, h2, h3 {
        text-shadow: 0px 4px 15px rgba(0, 0, 0, 0.05);
        letter-spacing: 0.5px;
    }
    
    /* Glowing Gold Metric */
    div[data-testid="stMetricValue"] {
        font-size: 3.5rem;
        color: #D4AF37;
        font-weight: 800;
        text-shadow: 0px 4px 20px rgba(212, 175, 55, 0.4); 
    }
    
    /* ==========================================
       UX MICRO-INTERACTIONS
       ========================================== */
       
    /* 1. Button Physics */
    div.stButton > button {
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1) !important;
        border-radius: 8px !important;
    }
    div.stButton > button:hover {
        transform: scale(1.02) translateY(-2px) !important; 
        box-shadow: 0px 8px 20px rgba(106, 13, 173, 0.3) !important; 
    }
    
    /* 2. Input Fields & Dropdowns Hover Physics */
    div[data-baseweb="select"] > div, 
    div[data-baseweb="input"] > div, 
    div[data-baseweb="number_input"] > div {
        transition: all 0.3s ease-in-out !important;
        border-radius: 6px !important;
        border: 1px solid transparent;
        background-color: rgba(255, 255, 255, 0.7) !important; /* Slight transparency for inputs */
    }
    
    div[data-baseweb="select"] > div:hover, 
    div[data-baseweb="input"] > div:hover, 
    div[data-baseweb="number_input"] > div:hover {
        transform: translateY(-2px) !important; 
        box-shadow: 0px 6px 15px rgba(106, 13, 173, 0.15) !important; 
        border-color: #6A0DAD !important; 
    }
    
    /* 3. Tab Hover Physics */
    button[data-baseweb="tab"] {
        transition: all 0.3s ease !important;
    }
    button[data-baseweb="tab"]:hover {
        background-color: rgba(106, 13, 173, 0.05) !important;
        transform: translateY(-1px) !important;
    }
    
    /* Clean Tab Styling */
    .stTabs { 
        border-top: 3px solid #6A0DAD; 
        padding-top: 10px; 
    }
    </style>
""", unsafe_allow_html=True)

# Main Dashboard Header (Renamed for Maintenance Focus)
st.title("⚙️ Predictive Maintenance Scheduler")
st.markdown("Forecast equipment health and schedule proactive maintenance before critical failures occur.")
st.markdown("---")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, 'model', 'machine_model.pkl')

@st.cache_resource
def load_model():
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

model = load_model()

if model is None:
    st.error(f"⚠️ Model file not found. Please run `python train_machine.py` first.")
    
    # --- CLOUD DEBUGGING SONAR ---
    st.warning("🔍 **Cloud Debugging Info:**")
    st.write(f"**Streamlit is currently looking here:** `{BASE_DIR}`")
    st.write("**Files and folders Streamlit can see in this directory:**")
    st.write(os.listdir(BASE_DIR))
    
    # Check if a 'model' folder exists at all, regardless of capitalization
    for item in os.listdir(BASE_DIR):
        if item.lower() == 'model' and os.path.isdir(os.path.join(BASE_DIR, item)):
            st.write(f"**Found a folder named '{item}'. Its contents are:**")
            st.write(os.listdir(os.path.join(BASE_DIR, item)))
            
else:
    # ==========================================
    # SIDEBAR: PARAMETER CONFIGURATION (Keep your existing sidebar code here)
else:
    # ==========================================
    # SIDEBAR: PARAMETER CONFIGURATION
    # ==========================================
    st.sidebar.title("Parameter Configuration")
    
    type_input = st.sidebar.selectbox("Equipment Quality Type", ["Low", "Medium", "High"])
    
    air_temp = st.sidebar.number_input("Air temperature [K]", value=298.1)
    process_temp = st.sidebar.number_input("Process temperature [K]", value=308.6)
    rpm = st.sidebar.number_input("Rotational speed [rpm]", value=1551)
    torque = st.sidebar.number_input("Torque [Nm]", value=42.8)
    tool_wear = st.sidebar.number_input("Current Tool wear [min]", value=0)
    
    st.sidebar.markdown("---")
    run_manual = st.sidebar.button("Predict Maintenance Timeline", type="primary", use_container_width=True)

    # ==========================================
    # MAIN TABS
    # ==========================================
    tab1, tab2 = st.tabs(["📊 Live Prediction", "📁 Batch CSV Processing"])
    
    with tab1:
        st.subheader("Asset Status")
        if run_manual:
            type_map = {'Low': 0, 'Medium': 1, 'High': 2}
            
            input_data = pd.DataFrame([{
                'Type': type_map[type_input],
                'Air temperature [K]': air_temp,
                'Process temperature [K]': process_temp,
                'Rotational speed [rpm]': rpm,
                'Torque [Nm]': torque,
                'Tool wear [min]': tool_wear
            }])
            
            prediction = model.predict(input_data)[0]
            cycles_left = int(np.round(prediction))
            
            col_metric, col_alert = st.columns([1, 2])
            with col_metric:
                st.metric(label="Safe Cycles Remaining", value=f"{cycles_left}")
            with col_alert:
                if cycles_left < 15:
                    st.error("⚠️ **CRITICAL (RED):** Imminent failure likely. Schedule maintenance immediately.")
                elif cycles_left < 40:
                    st.warning("⚡ **WARNING (ORANGE):** Tool degradation high. Plan upcoming maintenance.")
                else:
                    st.success("✅ **NORMAL (GREEN):** Equipment operating within safe parameters.")
        else:
            st.info("👈 Enter operational values in the sidebar and click Predict.")

    with tab2:
        st.subheader("Upload Telemetry File")
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"], label_visibility="hidden")
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                if st.button("Calculate Maintenance Schedules", type="primary"):
                    features = ['Type', 'Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
                    X_pred = df[features].copy()
                    
                    X_pred['Type'] = X_pred['Type'].map({'L': 0, 'M': 1, 'H': 2})
                    
                    predictions = model.predict(X_pred)
                    df['Predicted_Cycles_Left'] = np.round(predictions).astype(int)
                    
                    st.success(f"✅ Calculated maintenance timelines for {len(df)} machine records!")
                    st.dataframe(df, use_container_width=True)
                    
                    st.download_button(
                        label="📥 Export Maintenance Schedule",
                        data=df.to_csv(index=False).encode('utf-8'),
                        file_name='maintenance_schedule_report.csv',
                        mime='text/csv'
                    )
            except Exception as e:
                st.error(f"Error processing the file. Details: {e}")
