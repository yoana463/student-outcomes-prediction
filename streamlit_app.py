from datetime import date
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


# Category codes verified against the 2023 NSCG public-use codebook:
# https://ncses.nsf.gov/822/assets/0/files/college_grads_2023.zip
# Ppcg23.sas: MINOR_ED_GROUP_CODES_NEW, PUBLIC_PRIVATE_CODES,
# REGION_CODES, YES_NO_CODES, AMOUNT_BORROW_OWE_2D,
# EDUCATION_LEVEL_CODES, and CITIZENSHIP_CODES.
MAJORS = {
    11: "Computer and information sciences",
    12: "Mathematics and statistics",
    21: "Agricultural and food sciences",
    22: "Biological sciences",
    23: "Environmental life sciences",
    31: "Chemistry, except biochemistry",
    32: "Earth, atmospheric and ocean sciences",
    33: "Physics and astronomy",
    34: "Other physical sciences",
    41: "Economics",
    42: "Political and related sciences",
    43: "Psychology",
    44: "Sociology and anthropology",
    45: "Other social sciences",
    51: "Aerospace, aeronautical and astronautical engineering",
    52: "Chemical engineering",
    53: "Civil and architectural engineering",
    54: "Electrical and computer engineering",
    55: "Industrial engineering",
    56: "Mechanical engineering",
    57: "Other engineering",
    61: "Health",
    62: "Science and mathematics teacher education",
    63: "Technology and technical fields",
    64: "Other science and engineering related fields",
    71: "Management and administration fields",
    72: "Education, except science and mathematics teacher education",
    73: "Social service and related fields",
    74: "Sales and marketing fields",
    75: "Arts and humanities fields",
    76: "Other non-science and engineering fields",
}

COLLEGE_TYPES = {
    "1": "Public",
    "2": "Private",
    "L": "Not applicable (survey skip)",
    "M": "School type information unavailable",
}

REGIONS = {
    0: "United States",
    10: "Europe",
    20: "Asia",
    30: "North America outside the U.S. (excluding regions below)",
    31: "Central America",
    33: "Caribbean",
    37: "South America",
    40: "Africa",
    50: "Oceania",
    55: "Outside the U.S., region unspecified",
}

LOANS = {
    2: "$0",
    3: "$1–$10,000",
    4: "$10,001–$20,000",
    5: "$20,001–$30,000",
    6: "$30,001–$40,000",
    7: "$40,001–$50,000",
    8: "$50,001–$60,000",
    9: "$60,001–$70,000",
    10: "$70,001–$80,000",
    11: "$80,001–$90,000",
    12: "$90,001 or more",
}

EDUCATION = {
    1: "Less than high school",
    2: "High school diploma or equivalent",
    3: "Some college, vocational/trade school, or a two-year degree",
    4: "Bachelor's degree",
    5: "Master's degree",
    6: "Professional degree (e.g., JD, MD, DDS)",
    7: "Doctorate (e.g., PhD, EdD)",
    8: "Not applicable",
}

CITIZENSHIP = {
    1: "U.S. citizen by birth",
    2: "U.S. citizen by naturalization",
    3: "Non-U.S. citizen — permanent resident",
    4: "Non-U.S. citizen — temporary resident",
}

FEATURE_LABELS = {
    "NBAMENG": "Primary major",
    "NBANENG": "Secondary major",
    "BAPBP21C": "College type",
    "BARGN": "Location of bachelor's institution",
    "COMCOLI": "Community college attendance",
    "UGLOANR": "Undergraduate borrowing",
    "EDMOM": "Mother's education",
    "EDDAD": "Father's education",
    "CTZN": "Citizenship status",
    "AGE": "Age",
    "BAYR": "Bachelor's graduation year",
}


@st.cache_resource
def load_model():
    # This loads the fitted preprocessing AND classifier. No training runs here.
    return joblib.load(Path(__file__).parent / "logistic_model.joblib")


def explain_prediction(model, input_df, predicted_outcome):
    """Use the same grouped coefficient contributions as the team's notebook."""
    preprocessor = model.named_steps["preprocessing"]
    logistic_model = model.named_steps["model"]
    transformed = preprocessor.transform(input_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    class_index = list(logistic_model.classes_).index(predicted_outcome)
    contributions = transformed.ravel() * logistic_model.coef_[class_index]
    names = preprocessor.get_feature_names_out()

    def original_feature(name):
        name = name.split("__", 1)[-1]
        for feature in input_df.columns:
            if name == feature or name.startswith(feature + "_"):
                return feature
        return name

    grouped = pd.Series(
        contributions, index=[original_feature(name) for name in names]
    ).groupby(level=0).sum()
    top3 = grouped.loc[grouped.abs().sort_values(ascending=False).head(3).index]
    return pd.DataFrame({
        "Characteristic": [FEATURE_LABELS[name] for name in top3.index],
        "Contribution to model score": top3.to_numpy(),
    })


st.set_page_config(
    page_title="Career Path Predictor", page_icon="🎓", layout="centered"
)
st.title("🎓 Career Path Predictor")
st.write(
    "Enter an educational background to explore the career outcome predicted "
    "by our logistic regression model."
)
st.caption("This is a research prototype, not professional career advice.")
st.caption(
    "The model uses the 2023 survey of employed graduates whose highest degree "
    "was a bachelor's earned between 2003 and 2021. It describes patterns in "
    "that sample, rather than forecasting a student's future career."
)

try:
    model = load_model()
except FileNotFoundError:
    st.error("Put logistic_model.joblib in the same folder as streamlit_app.py.")
    st.stop()
except Exception as exc:
    st.error(
        "The saved model could not be loaded. Install the packages in "
        "requirements.txt, then restart the app."
    )
    with st.expander("Error details"):
        st.code(str(exc))
    st.stop()

preprocessor = model.named_steps["preprocessing"]
categorical_features = list(preprocessor.transformers_[0][2])
encoder = preprocessor.named_transformers_["categorical"].named_steps["encoder"]
known_categories = dict(zip(categorical_features, encoder.categories_))


def category_input(label, feature, choices, help=None):
    # Keep codes and their types exactly as seen by the fitted encoder.
    options = [code for code in choices if code in known_categories[feature]]
    return st.selectbox(
        label, options, format_func=choices.__getitem__, key=feature, help=help
    )


with st.form("prediction_form"):
    primary_major = category_input("Primary major", "NBAMENG", MAJORS)
    second_major = category_input(
        "Secondary major", "NBANENG", {98: "None", **MAJORS},
        help="A second major for the same bachelor's degree, not a minor.",
    )
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input(
            "Age at the time being assessed", min_value=18, max_value=80,
            value=32, key="age",
            help="Training ages were measured in 2023.",
        )
        bachelors_year = st.number_input(
            "Bachelor's graduation year", min_value=1950,
            max_value=date.today().year, value=2013, key="bachelors_year",
        )
        college_type = category_input("College type", "BAPBP21C", COLLEGE_TYPES)
    with col2:
        region = category_input(
            "Where was your bachelor's institution?", "BARGN", REGIONS,
            help="Location of the school, not your current residence.",
        )
        community_college = category_input(
            "Ever taken courses at a community college?", "COMCOLI",
            {"N": "No", "Y": "Yes"},
        )
        undergraduate_loans = category_input(
            "Total borrowed for undergraduate education", "UGLOANR", LOANS,
            help="Total originally borrowed, not the amount still owed.",
        )
    mother_education = category_input(
        "Mother's highest education", "EDMOM", EDUCATION
    )
    father_education = category_input(
        "Father's highest education", "EDDAD", EDUCATION
    )
    citizenship = category_input("Citizenship status", "CTZN", CITIZENSHIP)
    submitted = st.form_submit_button(
        "Predict career outcome", type="primary", width="stretch"
    )

if submitted:
    if not 2003 <= bachelors_year <= 2021:
        st.warning(
            "This graduation year is outside the 2003–2021 training range. "
            "The prediction is an extrapolation and may be unreliable."
        )

    # BAYR is the graduation year, not years since graduation: this matches
    # the actual saved notebook model even though preprocessing creates both.
    input_df = pd.DataFrame([{
        "NBAMENG": primary_major,
        "NBANENG": second_major,
        "BAPBP21C": college_type,
        "BARGN": region,
        "COMCOLI": community_college,
        "UGLOANR": undergraduate_loans,
        "EDMOM": mother_education,
        "EDDAD": father_education,
        "CTZN": citizenship,
        "AGE": age,
        "BAYR": bachelors_year,
    }])[list(model.feature_names_in_)]

    predicted_outcome = model.predict(input_df)[0]
    probability_values = model.predict_proba(input_df)[0]
    probabilities = pd.DataFrame({
        "Outcome": model.classes_, "Probability": probability_values
    })
    # Look up by class name so the class order cannot swap the displayed values.
    by_outcome = dict(zip(model.classes_, probability_values))
    in_field = by_outcome["In Field"]
    opted_out = by_outcome["Opted Out"]
    pushed_out = by_outcome["Pushed Out"]

    st.divider()
    st.subheader("Prediction")
    st.success(f"Most likely outcome: **{predicted_outcome}**")
    st.bar_chart(probabilities.set_index("Outcome"), y="Probability")
    st.subheader("Model-estimated probabilities")
    col1, col2, col3 = st.columns(3)
    col1.metric("In Field", f"{in_field:.1%}")
    col2.metric("Opted Out", f"{opted_out:.1%}")
    col3.metric("Pushed Out", f"{pushed_out:.1%}")
    st.caption(
        "The model gives extra weight to rarer outcomes during training. "
        "These percentages are model outputs, not calibrated personal odds."
    )

    st.subheader("Factors influencing this prediction")
    explanation = explain_prediction(model, input_df, predicted_outcome)
    st.dataframe(
        explanation.round(4), hide_index=True, width="stretch"
    )
    st.caption(
        f"The three largest contributions in magnitude to the model's score "
        f"for '{predicted_outcome}'. Positive values raise that class's score; "
        "negative values lower it. These are score contributions, not percentage "
        "point changes or evidence of cause and effect."
    )

    with st.expander("Model details"):
        st.write("Saved logistic regression with fitted one-hot encoding and scaling.")
        st.write("C = 0.04; L1 penalty; class weights = 1 : 3 : 12.")
        st.write("Reported training CV Macro-F1: 0.4325; major baseline: 0.2955.")
