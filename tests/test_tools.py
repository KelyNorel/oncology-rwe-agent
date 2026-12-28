"""Unit tests for the survival-analysis tools (no network, no LLM)."""

import base64
import json

import pytest

import src.tools as tools


def _is_png(b64: str) -> bool:
    return base64.b64decode(b64)[:8] == b"\x89PNG\r\n\x1a\n"


def _json_roundtrip(result: dict) -> dict:
    """Tool outputs travel to the LLM as JSON; they must serialize cleanly."""
    return json.loads(json.dumps(result))


# ── describe_dataset ─────────────────────────────────────────────────────────

def test_describe_dataset_counts(cohort_csv):
    out = tools.describe_dataset.invoke({})
    assert out["n_patients"] == 400
    assert 0 < out["os_event_rate"] < 1
    assert sum(out["subtype_counts"].values()) == 400
    assert _is_png(out["plot_base64"])
    _json_roundtrip(out)


# ── kaplan_meier_analysis ────────────────────────────────────────────────────

@pytest.mark.parametrize("var", ["subtype", "er", "her2", "hormone_tx", "chemo", "npi_group"])
def test_km_valid_variables(cohort_csv, var):
    out = tools.kaplan_meier_analysis.invoke({"stratify_by": var})
    assert "error" not in out
    assert 0 <= out["logrank_p"] <= 1
    assert out["significant"] == (out["logrank_p"] < 0.05)
    assert sum(g["n"] for g in out["groups"].values()) + sum(
        s["n"] for s in out["skipped_groups"].values()
    ) <= 400
    assert _is_png(out["plot_base64"])
    _json_roundtrip(out)


def test_km_unknown_variable_returns_error(cohort_csv):
    out = tools.kaplan_meier_analysis.invoke({"stratify_by": "race"})
    assert "error" in out
    assert "subtype" in out["error"]


def test_km_reports_groups_too_small_to_fit(cohort_csv, tmp_path, monkeypatch):
    import pandas as pd

    df = pd.read_csv(cohort_csv)
    df.loc[df.index[:3], "subtype"] = "rare"
    path = tmp_path / "small_group.csv"
    df.to_csv(path, index=False)
    monkeypatch.setattr(tools, "DATA_PATH", str(path))

    out = tools.kaplan_meier_analysis.invoke({"stratify_by": "subtype"})
    assert "rare" not in out["groups"]
    assert out["skipped_groups"]["rare"]["n"] == 3


# ── cox_model ────────────────────────────────────────────────────────────────

def test_cox_recovers_true_risk_factors(cohort_csv):
    out = tools.cox_model.invoke({"features": ["grade", "lymph_nodes", "age"]})
    hr = out["hazard_ratios"]["exp(coef)"]
    p = out["hazard_ratios"]["p"]
    # Synthetic hazard increases with grade and lymph nodes, not with age.
    assert hr["grade"] > 1 and p["grade"] < 0.05
    assert hr["lymph_nodes"] > 1 and p["lymph_nodes"] < 0.05
    assert 0.5 < out["c_index"] <= 1
    assert out["ignored_features"] == []
    _json_roundtrip(out)


def test_cox_reports_ignored_features(cohort_csv):
    out = tools.cox_model.invoke({"features": ["grade", "subtype", "bmi"]})
    assert list(out["hazard_ratios"]["exp(coef)"]) == ["grade"]
    assert sorted(out["ignored_features"]) == ["bmi", "subtype"]


def test_cox_no_valid_features_returns_error(cohort_csv):
    out = tools.cox_model.invoke({"features": ["bmi"]})
    assert "error" in out


# ── ml_prediction ────────────────────────────────────────────────────────────

def test_ml_prediction_auc_range_and_serializable(cohort_csv):
    out = tools.ml_prediction.invoke({"cutoff_months": 60})
    assert set(out["auc_scores"]) == {"Logistic Regression", "Random Forest"}
    assert all(0 <= v <= 1 for v in out["auc_scores"].values())
    assert out["best_auc"] == max(out["auc_scores"].values())
    _json_roundtrip(out)


def test_ml_prediction_is_deterministic(cohort_csv):
    a = tools.ml_prediction.invoke({"cutoff_months": 36})
    b = tools.ml_prediction.invoke({"cutoff_months": 36})
    assert a == b


@pytest.mark.parametrize("cutoff", [0, -12])
def test_ml_prediction_rejects_nonpositive_cutoff(cohort_csv, cutoff):
    out = tools.ml_prediction.invoke({"cutoff_months": cutoff})
    assert "error" in out


def test_ml_prediction_rejects_cutoff_with_too_few_events(cohort_csv):
    out = tools.ml_prediction.invoke({"cutoff_months": 1})
    assert "error" in out


def test_ml_prediction_excludes_patients_censored_before_cutoff(cohort_csv):
    import pandas as pd

    df = pd.read_csv(cohort_csv)
    unknown = ((df["os_months"] < 60) & (df["os_event"] == 0)).sum()
    out = tools.ml_prediction.invoke({"cutoff_months": 60})
    assert unknown > 0
    assert out["n_excluded_censored_before_cutoff"] == unknown
    assert out["n_patients"] == len(df) - unknown


def test_km_does_not_put_missing_npi_in_a_risk_group(cohort_csv, tmp_path, monkeypatch):
    import pandas as pd

    df = pd.read_csv(cohort_csv)
    df.loc[df.index[:10], "npi"] = float("nan")
    path = tmp_path / "missing_npi.csv"
    df.to_csv(path, index=False)
    monkeypatch.setattr(tools, "DATA_PATH", str(path))

    out = tools.kaplan_meier_analysis.invoke({"stratify_by": "npi_group"})
    counted = sum(g["n"] for g in [*out["groups"].values(), *out["skipped_groups"].values()])
    assert counted == len(df) - 10


def test_followup_is_not_the_median_of_observed_times(cohort_csv):
    import pandas as pd

    out = tools.describe_dataset.invoke({})
    # Deaths cut observed times short, so reverse Kaplan-Meier follow-up is longer
    assert out["median_followup_months"] > pd.read_csv(cohort_csv)["os_months"].median()


def test_npi_formula_by_hand():
    import pandas as pd
    from src.get_data import nottingham_index

    # MB-0000: grade 3, 22 mm, 10 positive nodes -> 0.2 * 2.2 cm + 3 + 3 = 6.44
    out = nottingham_index(pd.Series([3, 1, 2, None]), pd.Series([22, 20, 30, 10]), pd.Series([10, 0, 3, 0]))
    assert out[:3].tolist() == [6.44, 2.4, 4.6]
    assert pd.isna(out[3])  # missing grade: no NPI


def test_cox_is_not_penalized(cohort_csv):
    from lifelines import CoxPHFitter

    df = tools.load_data()[["os_months", "os_event", "grade", "lymph_nodes"]]
    expected = CoxPHFitter().fit(df, "os_months", "os_event").hazard_ratios_["grade"]
    out = tools.cox_model.invoke({"features": ["grade", "lymph_nodes"]})
    assert out["hazard_ratios"]["exp(coef)"]["grade"] == pytest.approx(expected, abs=0.001)


def test_tools_report_patients_excluded_for_missing_data(cohort_csv, tmp_path, monkeypatch):
    import pandas as pd

    df = pd.read_csv(cohort_csv)
    df.loc[df.index[:7], "grade"] = float("nan")
    path = tmp_path / "missing_grade.csv"
    df.to_csv(path, index=False)
    monkeypatch.setattr(tools, "DATA_PATH", str(path))

    cox = tools.cox_model.invoke({"features": ["grade", "age"]})
    assert (cox["n_used"], cox["n_excluded_missing_data"]) == (len(df) - 7, 7)
    assert set(cox["proportional_hazards_test"]["p"]) == {"grade", "age"}
    assert tools.ml_prediction.invoke({"cutoff_months": 60})["n_excluded_missing_features"] == 7


def test_km_rejects_columns_that_are_not_groups(cohort_csv):
    assert "error" in tools.kaplan_meier_analysis.invoke({"stratify_by": "os_event"})


def test_km_medians_match_the_numbers_shown(cohort_csv):
    out = tools.kaplan_meier_analysis.invoke({"stratify_by": "er"})
    for g in out["groups"].values():
        assert g["median_os_months"] == round(g["median_os_months"], 1)
