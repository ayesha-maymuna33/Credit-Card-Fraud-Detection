import io
import warnings

import joblib
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning)

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
)

MODEL_PATH = "fraud_detection_model.pkl"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
LABELS = {0: "Normal transaction", 1: "Potentially fraudulent transaction"}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def predict_transactions(data: pd.DataFrame, model):
    missing = [column for column in FEATURES if column not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    features = data[FEATURES].copy()
    for column in FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    if features.isna().any().any():
        bad_columns = features.columns[features.isna().any()].tolist()
        raise ValueError(
            "Every feature must contain a numeric value. Check: "
            + ", ".join(bad_columns)
        )

    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]

    results = data.copy()
    results["Prediction"] = [
        LABELS.get(int(value), str(value)) for value in predictions
    ]
    results["Estimated fraud probability (%)"] = np.round(probabilities * 100, 2)
    return results


st.title("💳 Credit Card Fraud Detection")
st.caption("An educational machine-learning demo using a trained Random Forest model.")

with st.sidebar:
    st.header("About this project")
    st.write(
        "This app demonstrates the Random Forest classifier trained in the "
        "Credit Card Fraud Detection project."
    )
    st.markdown(
        """
        **Model:** Random Forest  
        **Input:** 30 transaction features  
        **Output:** Normal / potentially fraudulent
        """
    )
    st.warning(
        "Educational use only. Do not use this demo to approve, decline, "
        "or block real financial transactions."
    )

try:
    model = load_model()
except Exception as exc:
    st.error(
        "The trained model could not be loaded. Check that "
        "`fraud_detection_model.pkl` is in the same repository folder and "
        "that the installed scikit-learn version matches the version used "
        "to save the model."
    )
    st.exception(exc)
    st.stop()

st.info(
    "The dataset's V1–V28 columns are anonymized PCA components, not ordinary "
    "transaction details. This demo is intended for testing with correctly "
    "formatted data from the same dataset."
)

tab_csv, tab_manual = st.tabs(["Upload transaction CSV", "Enter one transaction"])

with tab_csv:
    st.subheader("Predict transactions from a CSV file")
    st.write(
        "Upload a CSV containing the 30 feature columns: `Time`, `V1`–`V28`, "
        "and `Amount`. An optional `Class` column is ignored."
    )

    template = pd.DataFrame([{feature: 0.0 for feature in FEATURES}])
    st.download_button(
        "Download CSV template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="fraud_detection_input_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Choose a transaction CSV", type=["csv"])
    if uploaded is not None:
        try:
            incoming = pd.read_csv(uploaded)
            if "Class" in incoming.columns:
                incoming = incoming.drop(columns=["Class"])

            if incoming.empty:
                st.warning("The uploaded CSV has no transaction rows.")
            else:
                with st.spinner("Running model predictions..."):
                    results = predict_transactions(incoming, model)

                fraud_count = int(
                    (results["Prediction"] == LABELS[1]).sum()
                )
                normal_count = len(results) - fraud_count

                col1, col2, col3 = st.columns(3)
                col1.metric("Transactions checked", len(results))
                col2.metric("Predicted normal", normal_count)
                col3.metric("Flagged for review", fraud_count)

                st.dataframe(results, use_container_width=True)

                st.download_button(
                    "Download predictions",
                    data=results.to_csv(index=False).encode("utf-8"),
                    file_name="fraud_detection_predictions.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Could not process this file: {exc}")

with tab_manual:
    st.subheader("Enter one transaction")
    st.caption(
        "For a valid test, enter actual feature values from a compatible dataset. "
        "Zero values are only placeholders, not a meaningful real transaction."
    )

    with st.form("single_transaction_form"):
        values = {}
        st.markdown("**Transaction timing and amount**")
        a, b = st.columns(2)
        values["Time"] = a.number_input("Time", value=0.0, format="%.6f")
        values["Amount"] = b.number_input(
            "Amount", min_value=0.0, value=0.0, format="%.6f"
        )

        st.markdown("**Anonymized PCA features (V1–V28)**")
        feature_columns = st.columns(4)
        for index in range(1, 29):
            with feature_columns[(index - 1) % 4]:
                values[f"V{index}"] = st.number_input(
                    f"V{index}", value=0.0, format="%.6f", key=f"v_{index}"
                )

        submitted = st.form_submit_button("Check transaction", type="primary")

    if submitted:
        one_row = pd.DataFrame(
            [[values[feature] for feature in FEATURES]], columns=FEATURES
        )
        try:
            result = predict_transactions(one_row, model)
            prediction = result.loc[0, "Prediction"]
            probability = result.loc[0, "Estimated fraud probability (%)"]

            if prediction == LABELS[1]:
                st.error(f"Model result: {prediction}")
            else:
                st.success(f"Model result: {prediction}")

            st.metric("Estimated fraud probability", f"{probability:.2f}%")
            st.caption(
                "This is the model's estimated probability, not a guarantee "
                "or a calibrated financial risk score."
            )
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

st.divider()
st.caption(
    "Project portfolio demo • Python • Pandas • Scikit-learn • Streamlit"
)
