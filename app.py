from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.joblib"
FEATURES = ["Pclass", "Sex", "Age", "Fare"]  # same order as training

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Titanic Survival Predictor")
st.write("Enter a passenger's details to estimate their chance of survival.")

try:
    model = load_model()
except FileNotFoundError:
    st.error("The model file is missing. Add model.joblib next to app.py.")
    st.stop()
except Exception:
    st.error("The model could not be loaded. Check the versions in requirements.txt.")
    st.stop()

pclass = st.selectbox("Passenger class", [1, 2, 3], index=2,
                      format_func=lambda c: {1: "1st", 2: "2nd", 3: "3rd"}[c])
sex = st.radio("Sex", ["Male", "Female"], horizontal=True)
age = st.slider("Age (years)", 0, 80, 30)
fare = st.slider("Ticket fare (pounds)", 0.0, 520.0, 15.0, step=0.5)

if st.button("Predict survival", type="primary"):
    row = pd.DataFrame([[pclass, int(sex == "Female"), age, fare]], columns=FEATURES)
    try:
        probability = model.predict_proba(row)[0][1]
    except ValueError:
        st.error("These inputs could not be used. Change them and try again.")
    else:
        st.metric("Chance of survival", f"{probability:.0%}")
        st.progress(float(probability))

st.caption(
    "Model: decision tree (max depth 4) trained on 712 Titanic passengers, "
    "77.7% accurate on 179 unseen ones. Educational example only, not advice."
)
