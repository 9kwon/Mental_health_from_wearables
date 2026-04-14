from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from pandas.api.types import is_categorical_dtype, is_object_dtype
from statsmodels.stats.outliers_influence import variance_inflation_factor


MODEL_SPECS: list[tuple[str, list[str]]] = [
    ("model_1", ["age", "sex", "edu"]),
    ("model_2", ["age", "sex", "edu", "gad7", "brs"]),
    ("model_3", ["age", "sex", "edu", "gad7", "brs", "MeanHR", "HFn"]),
    (
        "model_4",
        ["age", "sex", "edu", "gad7", "brs", "MeanHR", "HFn", "stress_avg", "SRI", "tst", "sleep_cv", "main_ratio"],
    ),
]


def require_columns(frame: pd.DataFrame, required: list[str], name: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def encode_predictors(frame: pd.DataFrame) -> pd.DataFrame:
    encoded = frame.copy()
    for column in encoded.columns:
        if is_object_dtype(encoded[column]) or is_categorical_dtype(encoded[column]):
            encoded[column] = pd.Categorical(encoded[column]).codes
        encoded[column] = pd.to_numeric(encoded[column], errors="coerce")
    return encoded


def load_analysis_frame(data_dir: Path) -> pd.DataFrame:
    survey = pd.read_csv(data_dir / "total_survey.csv")
    require_columns(
        survey,
        ["prt", "gender", "age", "edu", "marital", "BMI", "brs", "pss", "phq9", "gad7"],
        "total_survey.csv",
    )

    hrv = pd.read_csv(data_dir / "2024_2025_HRV_7.csv")
    require_columns(hrv, ["prt", "state", "MeanHR", "HFn"], "2024_2025_HRV_7.csv")
    hrv = hrv.copy()
    hrv = hrv[hrv["state"].astype(str).str.lower() == "baseline"]

    stress = pd.read_csv(data_dir / "14_stress.csv")
    require_columns(stress, ["prt", "stress_avg"], "14_stress.csv")

    sleep = pd.read_csv(data_dir / "sleep_regularity_trimmed.csv")
    require_columns(sleep, ["prt", "SRI", "total_sleep_avg", "sleep_CV"], "sleep_regularity_trimmed.csv")

    ratio = pd.read_csv(data_dir / "sleep_ratio_trimmed.csv")
    require_columns(ratio, ["prt", "main_ratio"], "sleep_ratio_trimmed.csv")

    merged = (
        survey.merge(hrv, on="prt", how="inner")
        .merge(stress, on="prt", how="inner")
        .merge(sleep, on="prt", how="inner")
        .merge(ratio, on="prt", how="inner")
    )

    keep_columns = {
        "prt": "prt",
        "gender": "sex",
        "age": "age",
        "edu": "edu",
        "marital": "marital",
        "BMI": "BMI",
        "brs": "brs",
        "pss": "pss",
        "gad7": "gad7",
        "phq9": "phq9",
        "MeanHR": "MeanHR",
        "HFn": "HFn",
        "stress_avg": "stress_avg",
        "SRI": "SRI",
        "total_sleep_avg": "tst",
        "sleep_CV": "sleep_cv",
        "main_ratio": "main_ratio",
    }
    analysis = merged[list(keep_columns)].rename(columns=keep_columns).copy()
    analysis["log_phq9"] = np.log(analysis["phq9"] + 1)

    work_type_path = data_dir / "work_type.csv"
    if work_type_path.exists():
        work_type = pd.read_csv(work_type_path)
        if {"prt", "work_type"}.issubset(work_type.columns):
            pass
        elif {"prt", "work_type2"}.issubset(work_type.columns):
            work_type = work_type.rename(columns={"work_type2": "work_type"})
        else:
            raise ValueError("work_type.csv must include either ['prt', 'work_type'] or ['prt', 'work_type2'].")

        analysis = analysis.merge(work_type[["prt", "work_type"]], on="prt", how="left")
        analysis["on_call_yn"] = (analysis["work_type"] == "on_call(24h)").astype(int)

    return analysis


def fit_model(frame: pd.DataFrame, predictors: list[str]):
    X = encode_predictors(frame[predictors])
    X = sm.add_constant(X, has_constant="add")
    y = frame["log_phq9"]
    return sm.OLS(y, X).fit()


def save_model_summaries(models: dict[str, sm.regression.linear_model.RegressionResultsWrapper], out_dir: Path) -> None:
    for name, model in models.items():
        with (out_dir / f"{name}_summary.txt").open("w", encoding="utf-8") as handle:
            handle.write(model.summary().as_text())
            handle.write("\n")


def save_model_comparisons(models: dict[str, sm.regression.linear_model.RegressionResultsWrapper], out_dir: Path) -> None:
    model_1 = models["model_1"]
    model_2 = models["model_2"]
    model_3 = models["model_3"]
    model_4 = models["model_4"]

    comparisons = []
    for left_name, right_name in [("model_2", "model_1"), ("model_3", "model_2"), ("model_4", "model_3")]:
        left = models[left_name]
        right = models[right_name]
        f_stat, p_value, df_diff = left.compare_f_test(right)
        comparisons.append(
            {
                "comparison": f"{left_name} vs {right_name}",
                "f_statistic": f_stat,
                "p_value": p_value,
                "df_diff": df_diff,
                "r2_change": left.rsquared - right.rsquared,
            }
        )

    pd.DataFrame(comparisons).to_csv(out_dir / "model_comparisons.csv", index=False)

    coefficients = pd.DataFrame(
        {
            "term": model_4.params.index,
            "coefficient": model_4.params.values,
            "std_error": model_4.bse.values,
            "t_value": model_4.tvalues.values,
            "p_value": model_4.pvalues.values,
        }
    )
    coefficients.to_csv(out_dir / "model_4_coefficients.csv", index=False)


def save_vif(frame: pd.DataFrame, out_dir: Path) -> None:
    predictors = MODEL_SPECS[-1][1]
    X = encode_predictors(frame[predictors])
    X = sm.add_constant(X, has_constant="add")
    vif = pd.DataFrame(
        {
            "feature": X.columns,
            "vif": [variance_inflation_factor(X.values, index) for index in range(X.shape[1])],
        }
    )
    vif.to_csv(out_dir / "model_4_vif.csv", index=False)


def save_optional_work_type_sensitivity(frame: pd.DataFrame, out_dir: Path) -> None:
    if "work_type" not in frame.columns:
        return

    binary_predictors = MODEL_SPECS[-1][1] + ["on_call_yn"]
    binary_model = fit_model(frame.dropna(subset=binary_predictors + ["log_phq9"]), binary_predictors)

    categorical_frame = frame.copy()
    dummies = pd.get_dummies(categorical_frame["work_type"], prefix="work_type", drop_first=True)
    categorical_frame = pd.concat([categorical_frame, dummies], axis=1)
    extra_columns = [column for column in dummies.columns if column != "work_type_on_call(24h)"]
    categorical_predictors = MODEL_SPECS[-1][1] + extra_columns
    categorical_model = fit_model(
        categorical_frame.dropna(subset=categorical_predictors + ["log_phq9"]),
        categorical_predictors,
    )

    with (out_dir / "work_type_sensitivity.txt").open("w", encoding="utf-8") as handle:
        handle.write("Binary on-call sensitivity model\n")
        handle.write(binary_model.summary().as_text())
        handle.write("\n\nCategorical work-type sensitivity model\n")
        handle.write(categorical_model.summary().as_text())
        handle.write("\n")


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run privacy-safe hierarchical regression models.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/private"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/hierarchical_regression"))
    return parser


def main() -> None:
    args = build_argument_parser().parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    analysis = load_analysis_frame(args.data_dir)
    all_predictors = sorted({predictor for _, predictors in MODEL_SPECS for predictor in predictors})
    complete_case = analysis.dropna(subset=all_predictors + ["log_phq9"]).copy()

    models = {name: fit_model(complete_case, predictors) for name, predictors in MODEL_SPECS}

    save_model_summaries(models, args.out_dir)
    save_model_comparisons(models, args.out_dir)
    save_vif(complete_case, args.out_dir)
    save_optional_work_type_sensitivity(analysis, args.out_dir)

    print(f"Saved hierarchical regression outputs to: {args.out_dir}")
    print(f"Complete-case sample size used for main models: {len(complete_case)}")


if __name__ == "__main__":
    main()
