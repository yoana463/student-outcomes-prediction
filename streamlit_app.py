import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Career Path Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Career Path Predictor")

st.write(
    "Enter your educational background to explore how likely you are "
    "to work in your field after graduation."
)

st.caption(
    "This is a research prototype, not professional career advice."
)

with st.form("prediction_form"):

    primary_major = st.selectbox(
        "Primary major",
        [
            "Computer Science / Data Science",
            "Engineering",
            "Business",
            "Health Sciences",
            "Natural Sciences",
            "Social Sciences",
            "Arts and Humanities",
            "Other"
        ]
    )

    second_major = st.selectbox(
        "Secondary major",
        [
            "None",
            "Computer Science / Data Science",
            "Engineering",
            "Business",
            "Health Sciences",
            "Natural Sciences",
            "Social Sciences",
            "Arts and Humanities",
            "Other"
        ]
    )

    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Current age",
            min_value=18,
            max_value=80,
            value=22
        )

        bachelors_year = st.number_input(
            "Bachelor's graduation year",
            min_value=1950,
            max_value=2026,
            value=2026
        )

        college_type = st.selectbox(
            "College type",
            ["Public", "Private"]
        )

    with col2:
        region = st.selectbox(
            "Region",
            ["Northeast", "Midwest", "South", "West", "Outside the U.S."]
        )

        community_college = st.selectbox(
            "Attended community college?",
            ["No", "Yes"]
        )

        undergraduate_loans = st.selectbox(
            "Used undergraduate student loans?",
            ["No", "Yes"]
        )

    mother_education = st.selectbox(
        "Mother's highest education",
        [
            "Less than high school",
            "High school",
            "Some college",
            "Bachelor's degree",
            "Graduate degree"
        ]
    )

    father_education = st.selectbox(
        "Father's highest education",
        [
            "Less than high school",
            "High school",
            "Some college",
            "Bachelor's degree",
            "Graduate degree"
        ]
    )

    citizenship = st.selectbox(
        "Citizenship status",
        ["U.S. citizen", "Permanent resident", "Other"]
    )

    submitted = st.form_submit_button(
        "Predict career outcome",
        type="primary",
        use_container_width=True
    )

if submitted:

    # Mock probabilities for the prototype.
    # Replace this section with the trained model later.
    in_field = 0.74
    opted_out = 0.20
    pushed_out = 0.06

    if second_major != "None":
        in_field += 0.03
        opted_out -= 0.02
        pushed_out -= 0.01

    if undergraduate_loans == "Yes":
        in_field -= 0.03
        opted_out += 0.02
        pushed_out += 0.01

    if community_college == "Yes":
        in_field -= 0.02
        opted_out += 0.01
        pushed_out += 0.01

    probabilities = pd.DataFrame({
        "Outcome": ["In Field", "Opted Out", "Pushed Out"],
        "Probability": [in_field, opted_out, pushed_out]
    })

    predicted_outcome = probabilities.loc[
        probabilities["Probability"].idxmax(),
        "Outcome"
    ]

    st.divider()
    st.subheader("Prediction")

    st.success(f"Most likely outcome: **{predicted_outcome}**")

    st.bar_chart(
        probabilities.set_index("Outcome"),
        y="Probability"
    )

    st.subheader("Estimated probabilities")

    col1, col2, col3 = st.columns(3)

    col1.metric("In Field", f"{in_field:.1%}")
    col2.metric("Opted Out", f"{opted_out:.1%}")
    col3.metric("Pushed Out", f"{pushed_out:.1%}")

    st.subheader("Factors influencing this prediction")

    st.write(f"- Primary major: **{primary_major}**")
    st.write(f"- Years since graduation: **{2026 - bachelors_year}**")
    st.write(f"- College type: **{college_type}**")

    if second_major != "None":
        st.write("- Having a secondary major increased the in-field estimate.")

    if undergraduate_loans == "Yes":
        st.write("- Undergraduate loan use affected the estimated probabilities.")

    st.info(
        "These results are generated for demonstration purposes. "
        "The final version will use the team's trained machine-learning model."
    )
