import streamlit as st
import pandas as pd
import joblib

# Load the artifacts exported from your notebook.
# These 4 files must sit in the SAME folder as this app.py:
#   best_forest_cover_model.pkl, scaler.pkl, feature_columns.pkl, class_labels.pkl
model = joblib.load("best_forest_cover_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_columns = joblib.load("feature_columns.pkl")
class_labels = joblib.load("class_labels.pkl")

WILD_AREA_MAP = {
    "Rawah_WA": 1,
    "Neota_WA": 2,
    "Comanche_Peak_WA": 3,
    "Cache_la_Poudre_WA": 4,
}

st.title("Forest Cover Type Predictor")

elevation = st.number_input("Elevation", value=2500)
aspect = st.number_input("Aspect", value=50)
slope = st.number_input("Slope", value=10)
hd_hydro = st.number_input("Horizontal Distance to Hydrology", value=200)
vd_hydro = st.number_input("Vertical Distance to Hydrology", value=0)
hd_road = st.number_input("Horizontal Distance to Roadways", value=500)
hs_9am = st.number_input("Hillshade 9am", value=220)
hs_noon = st.number_input("Hillshade Noon", value=230)
hs_3pm = st.number_input("Hillshade 3pm", value=140)
hd_fire = st.number_input("Horizontal Distance to Fire Points", value=1000)
wild_area = st.selectbox("Wilderness Area", list(WILD_AREA_MAP.keys()))
soil_type = st.number_input("Soil Type (1-40)", min_value=1, max_value=40, value=1)

if st.button("Predict"):
    row = {
        "Elevation": elevation,
        "Aspect": aspect,
        "Slope": slope,
        "HD_Hydrology": hd_hydro,
        "VD_Hydrology": vd_hydro,
        "HD_Roadways": hd_road,
        "Hillshade_9am": hs_9am,
        "Hillshade_Noon": hs_noon,
        "Hillshade_3pm": hs_3pm,
        "HD_Fire_Point": hd_fire,
        "Wild Areas": WILD_AREA_MAP[wild_area],
        "Soil types": soil_type,
    }

    # enforce the exact column order the model was trained on
    input_df = pd.DataFrame([row])[feature_columns]

    # MUST scale with the same fitted scaler before predicting
    input_scaled = scaler.transform(input_df)

    pred_idx = model.predict(input_scaled)[0]
    st.success(f"Predicted Cover Type: {class_labels[pred_idx]}")
