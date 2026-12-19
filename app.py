"""Student Final Grade Predictor — Introduction to Machine Learning, Project 71."""
import joblib
import pandas as pd
import streamlit as st

from features import RAW_COLS, prepare

st.set_page_config(page_title="Student Grade Predictor", page_icon="🎓", layout="centered")

st.markdown("""
<style>
html, body, [class*="css"], .stApp, button, input {font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", Arial, sans-serif !important;}
.block-container {padding-top: 2.2rem; max-width: 900px;}
.hero {background: radial-gradient(120% 140% at 0% 0%, #1d1d24 0%, #0b0b0f 60%); border: 1px solid #2c2c31;
       border-radius: 24px; padding: 34px 34px 28px; margin-bottom: 20px;}
.hero h1 {font-size: 2.5rem; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 10px 0; padding: 0;
          background: linear-gradient(90deg,#ffffff 0%,#a1a1aa 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {color: #a1a1a6; font-size: 1.05rem; line-height: 1.55; margin: 0;}
.hero b {color: #f5f5f7;}
.chips {margin-top: 18px;}
.chip {display:inline-block; background: #1c1c1e; border:1px solid #2c2c31; color:#d1d1d6;
       padding: 5px 13px; border-radius: 999px; font-size: .82rem; margin: 4px 6px 0 0;}
h3 {font-weight: 650 !important; letter-spacing: -0.01em;}
div[data-testid="stButton"] button {border-radius: 980px; font-weight: 500; border: 1px solid #2c2c31; background:#1c1c1e; transition: all .2s;}
div[data-testid="stButton"] button:hover {border-color:#0A84FF; color:#fff;}
div[data-testid="stButton"] button[kind="primary"] {background:#0A84FF; border:none; color:#fff; font-weight:600; padding: .6rem 0;}
div[data-testid="stButton"] button[kind="primary"]:hover {background:#3395ff;}
div[data-testid="stExpander"] {border-radius: 16px; border: 1px solid #2c2c31; background:#0b0b0f;}
section[data-testid="stSidebar"] {background: #0b0b0f; border-right: 1px solid #1f1f23;}
div[data-testid="stMetricValue"] {font-weight: 650; letter-spacing: -0.02em;}
.result {border-radius: 22px; padding: 26px 30px; margin: 10px 0 6px 0; background:#1c1c1e; border: 1px solid #2c2c31;}
.result .big {font-size: 3.6rem; font-weight: 700; letter-spacing: -0.03em; line-height: 1;}
.result .lbl {font-size: .9rem; color:#a1a1a6; margin-bottom: 8px; text-transform: uppercase; letter-spacing: .06em;}
.result .msg {font-size: 1.02rem; color:#d1d1d6; margin-top: 12px;}
.bar {position: relative; height: 8px; border-radius: 999px; margin: 18px 0 6px 0;
      background: linear-gradient(90deg,#FF453A 0%,#FF453A 50%,#FF9F0A 50%,#FF9F0A 60%,#30D158 60%,#30D158 100%);}
.mark {position:absolute; top:-7px; width: 22px; height: 22px; margin-left:-9px; background:#fff; border-radius: 50%;
       box-shadow: 0 0 0 4px rgba(255,255,255,.18);}
.ticks {display:flex; justify-content: space-between; font-size:.75rem; color:#8e8e93;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_bundle():
    return joblib.load("model.joblib")  # saved model, never retrained in the app


bundle = load_bundle()
model, columns, defaults, metrics = bundle["model"], bundle["columns"], bundle["defaults"], bundle["metrics"]

# ---------- example students for the demo ----------
EXAMPLES = {
    "motivated": dict(school="GP", sex="F", age=17, failures=0, higher="yes", studytime=3,
                      Medu=4, Fedu=3, absences=2, Dalc=1, Walc=1, goout=2, schoolsup="no",
                      internet="yes", health=4, freetime=3),
    "at_risk": dict(school="MS", sex="M", age=18, failures=2, higher="no", studytime=1,
                    Medu=1, Fedu=1, absences=10, Dalc=3, Walc=4, goout=5, schoolsup="no",
                    internet="no", health=3, freetime=4),
}


def set_values(values):
    for c in RAW_COLS:
        st.session_state[c] = values.get(c, defaults[c])
    st.session_state.pop("result", None)


if "school" not in st.session_state:
    set_values({})

# ---------- header ----------
st.markdown("""
<div class="hero">
  <h1>🎓 Student Final Grade Predictor</h1>
  <p>This app predicts a secondary-school student's <b>final Portuguese grade (G3, from 0 to 20)</b>
  from their background, study habits and lifestyle. It uses our best model from the course project,
  trained on 649 real students from two Portuguese schools.</p>
  <div class="chips"><span class="chip">🤖 SVR model</span><span class="chip">📊 649 students</span>
  <span class="chip">⏱ Early warning — no G1/G2</span></div>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("About the model")
    st.write("**Model:** Support Vector Regression (RBF kernel, C = 3) in a scikit-learn Pipeline with scaling.")
    st.write("**Data:** UCI Student Performance dataset (Portuguese course), 649 students.")
    m1, m2 = st.columns(2)
    m1.metric("Test MAE", f"{metrics['mae']:.2f}")
    m2.metric("Test RMSE", f"{metrics['rmse']:.2f}")
    st.metric("Test R²", f"{metrics['r2']:.2f}")
    st.write("The model does **not** use the first- and second-period grades (G1, G2), so it can be "
             "used early in the year to find students who may need help.")
    st.caption("Introduction to Machine Learning · Team 71")

c1, c2, c3 = st.columns(3)
c1.button("Example: motivated student", on_click=set_values, args=(EXAMPLES["motivated"],), width="stretch")
c2.button("Example: student at risk", on_click=set_values, args=(EXAMPLES["at_risk"],), width="stretch")
c3.button("Reset to typical student", on_click=set_values, args=({},), width="stretch")

YN = ["no", "yes"]
EDU = {0: "0 – none", 1: "1 – primary (4th grade)", 2: "2 – 5th–9th grade", 3: "3 – secondary", 4: "4 – higher education"}
STUDY = {1: "1 – less than 2 hours", 2: "2 – 2 to 5 hours", 3: "3 – 5 to 10 hours", 4: "4 – more than 10 hours"}
TRAVEL = {1: "1 – less than 15 min", 2: "2 – 15 to 30 min", 3: "3 – 30 min to 1 hour", 4: "4 – more than 1 hour"}
JOBS = ["at_home", "health", "other", "services", "teacher"]

# ---------- main inputs ----------
st.subheader("1. Most important information")
a, b = st.columns(2)
with a:
    st.number_input("Past class failures", 0, 4, key="failures",
                    help="Number of past class failures (the strongest signal in our data).")
    st.selectbox("Wants to take higher education?", YN, key="higher")
    st.selectbox("Weekly study time", list(STUDY), format_func=STUDY.get, key="studytime")
    st.selectbox("School", ["GP", "MS"], key="school",
                 format_func={"GP": "GP – Gabriel Pereira", "MS": "MS – Mousinho da Silveira"}.get)
    st.slider("Age", 15, 22, key="age")
    st.selectbox("Sex", ["F", "M"], key="sex", format_func={"F": "Female", "M": "Male"}.get)
with b:
    st.number_input("School absences (days)", 0, 93, key="absences")
    st.slider("Workday alcohol use (1 very low – 5 very high)", 1, 5, key="Dalc")
    st.slider("Weekend alcohol use (1 very low – 5 very high)", 1, 5, key="Walc")
    st.slider("Going out with friends (1 very low – 5 very high)", 1, 5, key="goout")
    st.selectbox("Mother's education", list(EDU), format_func=EDU.get, key="Medu")
    st.selectbox("Father's education", list(EDU), format_func=EDU.get, key="Fedu")

with st.expander("2. More details (optional — typical values are already filled in)"):
    a, b = st.columns(2)
    with a:
        st.selectbox("Extra educational support from school", YN, key="schoolsup")
        st.selectbox("Family educational support", YN, key="famsup")
        st.selectbox("Extra paid classes", YN, key="paid")
        st.selectbox("Extra-curricular activities", YN, key="activities")
        st.selectbox("Attended nursery school", YN, key="nursery")
        st.selectbox("Internet access at home", YN, key="internet")
        st.selectbox("In a romantic relationship", YN, key="romantic")
        st.selectbox("Home address", ["U", "R"], key="address", format_func={"U": "Urban", "R": "Rural"}.get)
        st.selectbox("Family size", ["GT3", "LE3"], key="famsize",
                     format_func={"GT3": "More than 3", "LE3": "3 or less"}.get)
    with b:
        st.selectbox("Parents' status", ["T", "A"], key="Pstatus",
                     format_func={"T": "Living together", "A": "Apart"}.get)
        st.selectbox("Mother's job", JOBS, key="Mjob")
        st.selectbox("Father's job", JOBS, key="Fjob")
        st.selectbox("Reason to choose this school", ["course", "home", "reputation", "other"], key="reason")
        st.selectbox("Guardian", ["mother", "father", "other"], key="guardian")
        st.selectbox("Home to school travel time", list(TRAVEL), format_func=TRAVEL.get, key="traveltime")
        st.slider("Quality of family relationships (1–5)", 1, 5, key="famrel")
        st.slider("Free time after school (1–5)", 1, 5, key="freetime")
        st.slider("Current health status (1 very bad – 5 very good)", 1, 5, key="health")

# ---------- prediction ----------
st.subheader("3. Prediction")
if st.button("Predict", type="primary", width="stretch"):
    row = pd.DataFrame([{c: st.session_state[c] for c in RAW_COLS}])
    X = prepare(row)[columns]
    st.session_state["result"] = float(min(max(model.predict(X)[0], 0), 20))

if "result" in st.session_state:
    g = st.session_state["result"]
    if g < 10:
        color, msg = "#FF453A", "Below 10 means the student is likely to <b>fail</b> the course. This student may need extra support."
    elif g < 12:
        color, msg = "#FF9F0A", "Close to the pass mark (10). The student will probably pass, but it is worth keeping an eye on them."
    else:
        color, msg = "#30D158", "The student is likely to <b>pass</b> the course."
    st.markdown(f"""
<div class="result">
  <div class="lbl">Predicted final grade</div>
  <div class="big" style="color:{color}">{g:.1f} <span style="font-size:1.4rem;font-weight:500;color:#8e8e93">/ 20</span></div>
  <div class="msg">{msg}</div>
</div>
<div class="bar"><div class="mark" style="left:{g/20*100:.1f}%"></div></div>
<div class="ticks"><span>0</span><span>5</span><span>10 · pass</span><span>15</span><span>20</span></div>
""", unsafe_allow_html=True)
    st.caption(f"On new students the model is wrong by about {metrics['mae']:.1f} points on average, "
               "so treat the result as an early warning, not an exact grade.")
else:
    st.caption("Enter the student's information and press **Predict**.")
