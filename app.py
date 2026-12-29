"""Streamlit demo. Run with:  streamlit run app.py"""

import altair as alt
import pandas as pd
import streamlit as st

from nafld.predict import load_model, predict

CONDITIONS = {
    "nafld_case": "Fatty liver disease (NAFLD)",
    "diabetes": "Diabetes",
    "hypertension": "High blood pressure",
    "dyslipidemia": "Abnormal cholesterol or blood fats",
    "heart_failure": "Heart failure",
    "heart_attack": "Heart attack",
    "angina_ischemia": "Angina or reduced blood flow to the heart",
    "atrial_fibrillation": "Atrial fibrillation",
    "cardiac_arrest": "Cardiac arrest",
    "stroke": "Stroke",
}

st.set_page_config(page_title="NAFLD Mortality Risk", page_icon="🩺", layout="wide")
model = st.cache_resource(load_model)()

st.title("Mortality risk in a fatty liver disease study")
st.warning("This is a machine learning demo, not medical advice. Do not use it for health decisions.")

inputs, output = st.columns(2, gap="large")

with inputs:
    st.subheader("Person at study entry")
    age = st.slider("Age", 18, 98, 60)
    sex = st.radio("Sex", ["Female", "Male"], horizontal=True)
    bmi_known = st.checkbox("BMI is known", value=True)
    bmi = st.slider("BMI", 15.0, 65.0, 28.0, 0.5, disabled=not bmi_known)
    selected = st.multiselect("Medical history", list(CONDITIONS), format_func=CONDITIONS.get)

person = {
    "age": age,
    "bmi": bmi if bmi_known else None,
    "male": int(sex == "Male"),
    **{condition: int(condition in selected) for condition in CONDITIONS},
}
result = predict(model, person)

# Show each person's own values in the chart, such as "Diabetes: no"
labels = {
    "age": f"Age: {age}",
    "bmi": f"BMI: {bmi:g}" if bmi_known else "BMI: unknown",
    "male": f"Sex: {sex.lower()}",
    **{key: f"{name}: {'yes' if key in selected else 'no'}" for key, name in CONDITIONS.items()},
}

with output:
    st.subheader("Prediction")
    risk, average = st.columns(2)
    risk.metric("Predicted risk of death", f"{result.risk:.1%}")
    average.metric("Study average", f"{model['average_risk']:.1%}")
    st.caption(
        "Risk of dying during the study's follow-up, which lasted about 6 years for a typical "
        f"participant. The model labels people at or above {model['threshold']:.0%} as high risk."
    )
    if result.high_risk:
        st.error("Classified as **high risk**")
    else:
        st.success("Classified as **lower risk**")

    st.subheader("What shaped this prediction")
    top = result.contributions.rename(labels).sort_values(key=abs, ascending=False).head(6)
    chart_data = pd.DataFrame({"Feature": top.index, "Effect": top.values})
    chart_data["Direction"] = ["Raises risk" if v > 0 else "Lowers risk" for v in top]
    st.altair_chart(
        alt.Chart(chart_data).mark_bar().encode(
            x=alt.X("Effect:Q", title="Effect on predicted risk (SHAP value)"),
            y=alt.Y("Feature:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color("Direction:N", title=None, legend=alt.Legend(orient="bottom"),
                            scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                            range=["#e74c3c", "#3498db"])),
            tooltip=["Feature", alt.Tooltip("Effect", format="+.2f")],
        ),
        use_container_width=True,
    )
    st.caption(
        "Effects are relative to the model's average prediction. "
        "They are patterns the model learned, not causes of death."
    )
