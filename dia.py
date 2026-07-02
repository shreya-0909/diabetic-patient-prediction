import streamlit as st
import pickle
import numpy as np
import pandas as pd
import time
import warnings
warnings.filterwarnings("ignore")
# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

# -----------------------------
# Load Model
# -----------------------------
model = pickle.load(open("model.pkl", "rb"))
sc = pickle.load(open("sc.pkl", 'rb'))

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown("""
<style>

.stApp{
background: linear-gradient(135deg,#dbeafe,#fef9c3,#fce7f3);
}

.title{
text-align:center;
font-size:42px;
font-weight:bold;
color:#0f172a;
}

.subtitle{
text-align:center;
font-size:20px;
color:#334155;
}

.block{
padding:20px;
border-radius:20px;
background:white;
box-shadow:0px 0px 15px rgba(0,0,0,0.2);
}

.result{
padding:20px;
border-radius:15px;
text-align:center;
font-size:25px;
font-weight:bold;
}

.falling{
position: fixed;
top:-10%;
font-size:30px;
animation: fall 5s linear infinite;
}

@keyframes fall{
0%{
transform:translateY(-100px);
}
100%{
transform:translateY(120vh);
}
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.markdown("<div class='title'>🩺 Diabetes Prediction System</div>",
unsafe_allow_html=True)

st.markdown("<div class='subtitle'>Predict whether a patient has diabetes using Machine Learning</div>",
unsafe_allow_html=True)

st.write("")

col1, col2 = st.columns(2)

with col1:

    Pregnancies = st.slider("Pregnancies",0, 17, 1)

    Glucose = st.slider("Glucose",50, 200, 120)

    BloodPressure = st.slider("Blood Pressure",40, 140, 72)

    SkinThickness = st.slider("Skin Thickness", 7, 99, 20)

with col2:

    Insulin = st.slider("Insulin", 15, 300, 80)

    BMI = st.slider("BMI", 18.0, 50.0, 32.0, step=0.1)

    DiabetesPedigreeFunction = st.slider(
        "Diabetes Pedigree Function",
        0.05,3.0,step=0.001
    )

    Age = st.slider("Age", 21, 81, 33)

st.write("")

# -----------------------------
# Predict Button
# -----------------------------
if st.button("🔍 Predict Diabetes", use_container_width=True):

    progress = st.progress(0)

    for i in range(100):
        time.sleep(0.01)
        progress.progress(i+1)

    columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
    myinput = [[Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age]]
    myinput = pd.DataFrame(data  = myinput, columns = columns)
    myinput = pd.DataFrame(data  = sc.transform(myinput), columns = columns)
    result = model.predict(myinput)

    st.write("")

    if result[0] == 1:

        st.error("⚠️ Patient is likely to have Diabetes")

        html = """
        <style>

        /* CSS */

        .item{
            position:fixed;
            top:-50px;
            font-size:35px;
            animation:fall 5s linear infinite;
        }

        @keyframes fall{
            0%{
                transform:translateY(-50px);
            }
            100%{
                transform:translateY(110vh);
            }
        }

        </style>

        <!-- HTML -->

        <div class="item" style="left:10%;">🍬</div>
        <div class="item" style="left:30%; animation-delay:1s;">🍭</div>
        <div class="item" style="left:60%; animation-delay:2s;">🍫</div>
        <div class="item" style="left:80%; animation-delay:3s;">🍩</div>

        """

        st.markdown(html, unsafe_allow_html=True)
        st.markdown("""
        ### 💡 Health Suggestions

        - Reduce sugar intake 🍭
        - Exercise regularly 🚶
        - Drink more water 💧
        - Consult your doctor 👨‍⚕️
        - Maintain healthy weight ❤️
        """)

    else:

        st.success("✅ Patient is NOT likely to have Diabetes")

        st.balloons()

        st.markdown("""
        ### 🎉 Great!

        Keep maintaining a healthy lifestyle.

        🥗 Balanced Diet

        🏃 Exercise Daily

        💧 Stay Hydrated

        😴 Sleep Well
        """)

st.write("")
st.markdown("---")
st.markdown(
"<center>Made with ❤️ using Streamlit</center>",
unsafe_allow_html=True
)