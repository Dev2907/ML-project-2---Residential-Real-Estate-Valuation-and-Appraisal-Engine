from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "ames_best_model_pipeline.joblib"
SCHEMA_PATH = APP_DIR / "feature_schema.json"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_schema():
    with SCHEMA_PATH.open(encoding="utf-8") as f:
        return json.load(f)


def option_label(value: object) -> str:
    labels = {
        "__MISSING__": "Unknown / not provided",
        "__UNKNOWN__": "Unknown / not rated",
        "NoAlley": "No alley access",
        "NoBasement": "No basement",
        "NoFireplace": "No fireplace",
        "NoGarage": "No garage",
        "NoPool": "No pool",
        "NoFence": "No fence",
        "NoMiscFeature": "No miscellaneous feature",
    }
    return labels.get(str(value), str(value))


def widget_key(feature_name: str, suffix: str = "value") -> str:
    clean = "".join(ch.lower() if ch.isalnum() else "_" for ch in feature_name)
    return f"{clean}_{suffix}"


def make_input_widgets(features: list[dict]) -> tuple[bool, dict]:
    groups: dict[str, list[dict]] = {}
    for feature in features:
        groups.setdefault(feature["group"], []).append(feature)

    values: dict[str, object] = {}
    for group_index, (group_name, group_features) in enumerate(groups.items()):
        with st.expander(group_name, expanded=(group_index == 0)):
            left, right = st.columns(2)
            for index, feature in enumerate(group_features):
                column = left if index % 2 == 0 else right
                with column:
                    name = feature["name"]
                    label = feature.get("label", name)
                    help_text = feature.get("help", name)
                    if feature["kind"] == "categorical":
                        choices = feature["options"]
                        default = feature["default"]
                        default_index = choices.index(default) if default in choices else 0
                        selected = st.selectbox(
                            label,
                            options=choices,
                            index=default_index,
                            format_func=option_label,
                            help=help_text,
                            key=widget_key(name),
                        )
                        # Let the fitted imputer apply the same missing-category
                        # treatment used during training.
                        values[name] = np.nan if selected == "__MISSING__" else selected
                    else:
                        if feature.get("nullable", False):
                            is_missing = st.checkbox(
                                "Value unknown",
                                value=False,
                                help="Leave this measurement missing so the model's fitted imputer can handle it.",
                                key=widget_key(name, "missing"),
                            )
                        else:
                            is_missing = False
                        is_integer = feature["integer"]
                        minimum = int(feature["min"]) if is_integer else float(feature["min"])
                        maximum = int(feature["max"]) if is_integer else float(feature["max"])
                        default = int(feature["default"]) if is_integer else float(feature["default"])
                        number = st.number_input(
                            label,
                            min_value=minimum,
                            max_value=maximum,
                            value=default,
                            step=1 if is_integer else 0.1,
                            help=help_text,
                            disabled=is_missing,
                            key=widget_key(name),
                        )
                        values[name] = np.nan if is_missing else number

    # Outside a form, inputs rerun immediately. This lets the missing toggle
    # enable/disable its paired number input as soon as it changes.
    submitted = st.button(
        "Estimate sale price", type="primary", use_container_width=True,
        key="estimate_sale_price",
    )
    return submitted, values


def main() -> None:
    st.set_page_config(page_title="Ames Home Price Estimator", page_icon="🏠", layout="wide")
    schema = load_schema()
    model = load_model()

    st.title("Ames Home Price Estimator")
    st.write(
        "Enter a home's recorded features to estimate its sale price using the project's "
        "selected CatBoost model. Fields start with typical values from the Ames dataset; "
        "adjust them to describe a property."
    )
    st.info(
        "This model was trained on Ames, Iowa sales from 2006–2010. Its estimate is in "
        "historical dataset dollars and is not a current market valuation or appraisal."
    )

    with st.expander("About the model and validation results"):
        st.write(
            "CatBoost was selected by five-fold training cross-validation and had the lowest "
            "validation MAE among the compared models. On the held-out validation split, "
            "MAE was about $12,681, RMSE about $20,177, and R² 0.949. Tuned XGBoost had a "
            "slightly lower validation RMSE and higher R², while CatBoost had the lower MAE."
        )
        st.caption(
            "Validation MAE is the average absolute prediction error; RMSE gives larger "
            "errors more weight. These are project evaluation results, not a guarantee for "
            "an individual prediction."
        )

    st.subheader("Property details")
    st.caption(
        f"Enter the {schema['feature_count']} property features used by the model. "
        "Optional missing measurements can be marked unknown. For absent features such as "
        "a basement or garage, choose the matching ‘No …’ category."
    )
    submitted, values = make_input_widgets(schema["features"])

    if submitted:
        row = pd.DataFrame(
            [{name: values[name] for name in model.feature_names_in_}],
            columns=list(model.feature_names_in_),
        )
        estimate = float(model.predict(row)[0])
        st.success("Estimate complete")
        st.metric("Estimated sale price", f"${estimate:,.0f}")
        st.caption("The prediction reflects patterns learned from historical Ames sales.")
        with st.expander("Review the submitted inputs"):
            review = row.iloc[0].rename("Value").reset_index()
            review.columns = ["Feature", "Value"]
            labels = {item["name"]: item.get("label", item["name"]) for item in schema["features"]}
            review["Feature"] = review["Feature"].map(labels).fillna(review["Feature"])
            st.dataframe(review, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
