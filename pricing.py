"""Risk-based pricing for Australian car insurance policies.

Question: if every driver pays the same premium, who is overcharged, who is
undercharged, and can a model price them better on policies it has never seen?
"""
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.metrics import mean_poisson_deviance
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FEATURES = ["veh_body", "veh_age", "gender", "area", "agecat", "value_band"]


def load() -> pd.DataFrame:
    df = pd.read_csv(HERE / "data" / "dataCar.csv")
    df = df.drop(columns=["rownames", "X_OBSTAT_"])  # row id and a constant column
    return df


def check_quality(df: pd.DataFrame) -> dict:
    """Checks that must pass before any modelling."""
    checks = {
        "rows": len(df),
        "missing_values": int(df.isna().sum().sum()),
        "exposure_outside_0_1": int(((df.exposure <= 0) | (df.exposure > 1)).sum()),
        "claim_flag_disagrees_with_count": int(((df.clm == 1) != (df.numclaims > 0)).sum()),
        "claim_cost_without_claim": int(((df.claimcst0 > 0) & (df.numclaims == 0)).sum()),
        "vehicle_value_is_zero": int((df.veh_value == 0).sum()),
    }
    assert checks["missing_values"] == 0
    assert checks["exposure_outside_0_1"] == 0
    assert checks["claim_flag_disagrees_with_count"] == 0
    return checks


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # A value of zero means "not recorded", so it gets its own band.
    df["value_band"] = pd.cut(df.veh_value, [-1, 0, 1, 1.5, 2, 3, 100],
                              labels=["unknown", "<=1", "1-1.5", "1.5-2", "2-3", ">3"]).astype(str)
    # Rare body types are grouped so the model does not learn from a handful of cars.
    counts = df.veh_body.value_counts()
    df.loc[df.veh_body.isin(counts[counts < 500].index), "veh_body"] = "OTHER"
    for col in FEATURES:
        df[col] = df[col].astype(str)
    return df


def segment_report(df: pd.DataFrame) -> pd.DataFrame:
    """SQL view of cross-subsidy under one flat price, by driver age group."""
    with sqlite3.connect(":memory:") as con:
        df.to_sql("policy", con, index=False)
        return pd.read_sql(
            """
            WITH flat AS (SELECT SUM(claimcst0) / SUM(exposure) AS price FROM policy)
            SELECT agecat AS driver_age_group,
                   COUNT(*) AS policies,
                   ROUND(SUM(numclaims) / SUM(exposure), 3) AS claims_per_year,
                   ROUND(SUM(claimcst0) / SUM(exposure), 0) AS cost_per_year,
                   ROUND(MAX(flat.price), 0) AS flat_price,
                   ROUND(100.0 * (SUM(claimcst0) / SUM(exposure) / MAX(flat.price) - 1), 1)
                       AS cost_vs_flat_pct
            FROM policy CROSS JOIN flat
            GROUP BY agecat
            ORDER BY agecat
            """, con)


def encoder(dense: bool = False):
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense), FEATURES)])


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Return predicted claim frequency and cost per year for each method."""
    freq = train.numclaims / train.exposure
    claimed = train[train.numclaims > 0]
    severity = claimed.claimcst0 / claimed.numclaims

    flat_freq = train.numclaims.sum() / train.exposure.sum()
    flat_cost = train.claimcst0.sum() / train.exposure.sum()
    out = {"flat": (np.full(len(test), flat_freq), np.full(len(test), flat_cost))}

    # GLM: claim frequency (Poisson) multiplied by average claim size (Gamma).
    glm_f = make_pipeline(encoder(), PoissonRegressor(alpha=1e-4, max_iter=500))
    glm_f.fit(train[FEATURES], freq, poissonregressor__sample_weight=train.exposure)
    glm_s = make_pipeline(encoder(), GammaRegressor(alpha=1e-2, max_iter=500))
    glm_s.fit(claimed[FEATURES], severity, gammaregressor__sample_weight=claimed.numclaims)
    f = glm_f.predict(test[FEATURES])
    out["glm"] = (f, f * glm_s.predict(test[FEATURES]))

    # Gradient boosting for frequency, same severity model, to see if complexity pays off.
    gbm = make_pipeline(encoder(dense=True), HistGradientBoostingRegressor(
        loss="poisson", learning_rate=0.03, max_iter=150, max_depth=3, min_samples_leaf=500, random_state=0))
    gbm.fit(train[FEATURES].copy(), freq, histgradientboostingregressor__sample_weight=train.exposure)
    g = gbm.predict(test[FEATURES])
    out["boosting"] = (g, g * glm_s.predict(test[FEATURES]))
    return out


def gini(actual_cost, predicted_rate, exposure) -> float:
    """How well predictions rank policies from cheapest to most expensive (0 = no skill)."""
    order = np.argsort(predicted_rate, kind="stable")
    x = np.concatenate([[0], np.cumsum(exposure[order]) / exposure.sum()])
    y = np.concatenate([[0], np.cumsum(actual_cost[order]) / actual_cost.sum()])
    return float(1 - 2 * np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


def cross_validate(df: pd.DataFrame, seed: int = 0):
    """Every policy is predicted by a model that did not see it."""
    preds = {m: (np.zeros(len(df)), np.zeros(len(df))) for m in ["flat", "glm", "boosting"]}
    for train_i, test_i in KFold(5, shuffle=True, random_state=seed).split(df):
        for name, (f, c) in fit_predict(df.iloc[train_i], df.iloc[test_i]).items():
            preds[name][0][test_i] = f
            preds[name][1][test_i] = c
    return preds


def main():
    RESULTS.mkdir(exist_ok=True)
    raw = load()
    checks = check_quality(raw)
    df = prepare(raw)
    exposure, cost = df.exposure.to_numpy(), df.claimcst0.to_numpy()
    freq = (df.numclaims / df.exposure).to_numpy()

    # Repeat with three different splits so one lucky split cannot decide the result.
    runs = []
    for seed in (0, 1, 2):
        preds = cross_validate(df, seed)
        runs.append({m: {"poisson_deviance": mean_poisson_deviance(freq, f, sample_weight=exposure),
                         "gini": gini(cost, c, exposure) if m != "flat" else 0.0} for m, (f, c) in preds.items()})
        if seed == 0:
            first = preds
    scores = {m: {k: round(float(np.mean([r[m][k] for r in runs])), 4) for k in runs[0][m]}
              for m in runs[0]}

    # Does a high predicted price really mean high cost? Ten equal groups, cheapest first.
    rate = first["glm"][1]
    order = np.argsort(rate, kind="stable")
    group = np.empty(len(df), dtype=int)
    group[order] = np.minimum((np.cumsum(exposure[order]) / exposure.sum() * 10).astype(int), 9)
    table = pd.DataFrame({"group": group + 1, "exposure": exposure, "actual": cost, "predicted": rate * exposure})
    lift = table.groupby("group")[["actual", "predicted", "exposure"]].sum()
    lift["actual_per_year"] = lift.actual / lift.exposure
    lift["predicted_per_year"] = lift.predicted / lift.exposure

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(lift.index, lift.actual_per_year, color="#9db8d9", label="Actual cost")
    ax.plot(lift.index, lift.predicted_per_year, color="#1f3864", marker="o", label="Model price")
    ax.axhline(cost.sum() / exposure.sum(), color="#c0392b", ls="--", label="One flat price")
    ax.set_xlabel("Policies grouped by model price (1 = cheapest 10%)")
    ax.set_ylabel("Claim cost per policy year ($)")
    ax.set_xticks(range(1, 11))
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "price_vs_actual.png", dpi=140)

    # Fairness check: how much ranking skill is lost if gender is not used at all?
    FEATURES.remove("gender")
    try:
        no_gender = gini(cost, cross_validate(df, 0)["glm"][1], exposure)
    finally:
        FEATURES.insert(2, "gender")

    seg = segment_report(df)
    seg.to_csv(RESULTS / "age_group_cross_subsidy.csv", index=False)
    lift.round(1).to_csv(RESULTS / "lift_by_group.csv")
    summary = {
        "data_checks": checks,
        "scores_mean_of_3_splits": scores,
        "scores_each_split": runs,
        "glm_gini_without_gender": round(no_gender, 4),
        "cheapest_10pct_actual_cost": round(float(lift.actual_per_year.iloc[0])),
        "dearest_10pct_actual_cost": round(float(lift.actual_per_year.iloc[-1])),
        "flat_price": round(float(cost.sum() / exposure.sum())),
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    print(seg.to_string(index=False))


if __name__ == "__main__":
    main()
