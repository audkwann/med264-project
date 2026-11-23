import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import xgboost as xgb
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.inspection import permutation_importance
from sklearn.metrics import r2_score, mean_squared_error

OUT_DIR = "all_cancers/xgboost"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# Tree models give noisier CV scores than ridge, so the tolerance is a bit larger.
TOL = 0.01
CV = KFold(n_splits=5, shuffle=True, random_state=42)
N_PERM_REPEATS = 30

# Conservative settings for a few hundred rows: shallow trees, slow learning,
# row/column subsampling and regularization to limit overfitting.
XGB_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=3,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
)

df = pd.read_csv("californiahealthmaps_alldata/californiahealthmaps_mssa_all.csv")
cancers = sorted(df["Cancer"].dropna().unique())  # every cancer type in the data
print(f"Running {len(cancers)} cancer types: {', '.join(cancers)}")

all_features = ["QNSES","PopAll","PerRural","PerUninsured","PerForeignBorn",
            "PerWhite","PerBlack","PerAsian","PerHispanic","PerDocVisit",
            "PerMenPrev","PerWomenPrev"]
race_features = ["PerWhite","PerBlack","PerAsian","PerHispanic"]
medical_features = ["PerDocVisit","PerMenPrev","PerWomenPrev"]
socioeconomic_features = ["QNSES","PerRural"]
insurance_features = ["PerUninsured"]
foreign_features = ["PerForeignBorn"]
population_features = ["PopAll"]
features = {"All": all_features,
            "Race": race_features,
            "Medical": medical_features,
            "Socioeconomic": socioeconomic_features,
            "Insurance": insurance_features,
            "Foreign": foreign_features,
            "Population Count": population_features}


def make_model():
    # No imputer or scaler: XGBoost handles missing values natively and
    # tree splits don't depend on feature scale.
    return XGBRegressor(**XGB_PARAMS)


def cv_r2(X, y, cols):
    """Mean cross-validated R² on the training data for a given feature subset."""
    return cross_val_score(make_model(), X[cols], y, cv=CV, scoring="r2").mean()


def backward_eliminate(X, y, cols, tol=TOL):
    """
    Backward elimination on training data only. Each round drops the feature
    whose removal gives the highest CV R², as long as that score stays within
    `tol` of the best score seen so far.
    """
    cols = list(cols)
    current = cv_r2(X, y, cols)
    best_seen = current
    history = [{"step": 0, "removed": None, "n_features": len(cols), "cv_r2": current}]

    while len(cols) > 1:
        scores = {c: cv_r2(X, y, [k for k in cols if k != c]) for c in cols}
        drop, score = max(scores.items(), key=lambda kv: kv[1])
        if score < best_seen - tol:
            break
        cols.remove(drop)
        current = score
        best_seen = max(best_seen, score)
        history.append({"step": len(history), "removed": drop,
                        "n_features": len(cols), "cv_r2": score})
    return cols, current, history


def shap_values(model, X):
    """SHAP values from XGBoost's built-in TreeSHAP (no `shap` package needed).
    Returns an (n_rows, n_features) array; the bias column is dropped."""
    dm = xgb.DMatrix(X, missing=np.nan)
    return model.get_booster().predict(dm, pred_contribs=True)[:, :-1]


results, histories, importances = [], [], []

for cancer in cancers:
    for sex in ["Both", "Male", "Female"]:
        for years in ["05yr", "10yr"]:
            cancer_df = df[(df.Cancer == cancer) & (df.Sex == sex) & (df.Years == years)]
            cancer_df = cancer_df.dropna(subset=["AAIR"])
            print(f"Running {cancer} | {sex} | {years}: {len(cancer_df)} rows")
            if len(cancer_df) < 100:
                continue
            assert cancer_df["AreaID"].is_unique

            for name, feature in features.items():
                if cancer == "Uterine" and name == "Medical":
                    feature = ["PerDocVisit","PerWomenPrev"]
                X, y = cancer_df[feature], cancer_df["AAIR"]
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.10, random_state=42)

                # Full model for comparison
                full_model = make_model().fit(X_train, y_train)
                full_pred = full_model.predict(X_test)
                cv_full = cv_r2(X_train, y_train, feature)

                # Iterative removal
                selected, cv_selected, history = backward_eliminate(X_train, y_train, feature)
                for h in history:
                    histories.append({"cancer": cancer, "sex": sex, "years": years,
                                      "feature_set": name, **h})

                model = make_model().fit(X_train[selected], y_train)
                pred = model.predict(X_test[selected])

                results.append({
                    "cancer": cancer,
                    "sex": sex,
                    "years": years,
                    "feature": name,
                    "n_train": len(y_train),
                    "n_test": len(y_test),
                    "n_features_full": len(feature),
                    "n_features_selected": len(selected),
                    "selected_features": ", ".join(selected),
                    "dropped_features": ", ".join(f for f in feature if f not in selected),
                    "cv_r2_full": cv_full,
                    "cv_r2_selected": cv_selected,
                    "test_r2_full": r2_score(y_test, full_pred),
                    "test_r2": r2_score(y_test, pred),
                    "test_rmse": mean_squared_error(y_test, pred) ** 0.5,
                })

                # ---- Feature contributions ----
                # 1) Mean |SHAP| on the training data: average size of each
                #    feature's push on predictions, in AAIR units.
                # 2) SHAP direction: correlation between a feature's value and its
                #    SHAP value (+ means higher feature -> higher predicted AAIR).
                #    Trees can be non-monotonic, so this is a summary, not a slope.
                # 3) Permutation importance on the test set: drop in R² when the
                #    feature is shuffled.
                # 4) XGBoost gain: how much each feature's splits reduced the loss.
                sv = shap_values(model, X_train[selected])
                perm = permutation_importance(model, X_test[selected], y_test,
                                              scoring="r2", n_repeats=N_PERM_REPEATS,
                                              random_state=42)
                gain = model.get_booster().get_score(importance_type="gain")
                total_gain = sum(gain.values()) or 1.0

                for i, f in enumerate(selected):
                    direction = pd.Series(X_train[f].values).corr(pd.Series(sv[:, i]))
                    importances.append({
                        "cancer": cancer, "sex": sex, "years": years,
                        "feature_set": name, "feature": f,
                        "mean_abs_shap": np.abs(sv[:, i]).mean(),
                        "shap_direction": direction,
                        "signed_shap_importance": np.abs(sv[:, i]).mean() * np.sign(direction)
                                                  if pd.notna(direction) else np.nan,
                        "perm_importance_mean": perm.importances_mean[i],
                        "perm_importance_std": perm.importances_std[i],
                        "gain_share": gain.get(f, 0.0) / total_gain,
                    })

results = pd.DataFrame(results)
histories = pd.DataFrame(histories)
importances = pd.DataFrame(importances)
importances["rank"] = (importances
                       .groupby(["cancer", "sex", "years", "feature_set"])["mean_abs_shap"]
                       .rank(ascending=False, method="first").astype(int))

results.to_csv(f"{OUT_DIR}/model_results.csv", index=False)
histories.to_csv(f"{OUT_DIR}/elimination_history.csv", index=False)
importances.sort_values(["cancer", "sex", "years", "feature_set", "rank"]) \
           .to_csv(f"{OUT_DIR}/feature_importance.csv", index=False)

# ---------------------------------------------------------------------------
# Printed summary
# ---------------------------------------------------------------------------
print("\nTop 3 features by mean |SHAP| (feature set = All, after elimination)")
top = importances[(importances.feature_set == "All") & (importances["rank"] <= 3)]
for (c, s, yr), g in top.groupby(["cancer", "sex", "years"]):
    items = ", ".join(
        f"{r.feature} ({r.mean_abs_shap:.2f}, {'+' if r.shap_direction >= 0 else '-'})"
        for r in g.sort_values("rank").itertuples())
    print(f"  {c} | {s} | {yr}: {items}")

# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------
order = ["All", "Race", "Medical", "Socioeconomic", "Insurance", "Foreign", "Population Count"]
results["group"] = results["cancer"] + " | " + results["sex"] + " | " + results["years"]
importances["group"] = importances["cancer"] + " | " + importances["sex"] + " | " + importances["years"]

# Scale figure height with the number of rows so labels stay readable
FIG_H = max(12, 0.3 * results["group"].nunique() + 2)


def r2_heatmap(col, title, fname):
    heat = results.pivot(index="group", columns="feature", values=col)[order]
    fig, ax = plt.subplots(figsize=(9, FIG_H))
    sns.heatmap(heat, annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=ax,
                cbar_kws={"label": "Test R²"})
    ax.set_xlabel("Feature")
    ax.set_ylabel("Cancer Type")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{fname}", dpi=200)
    plt.close(fig)


r2_heatmap("test_r2", "XGBoost Test R² (after feature elimination)", "results_heatmap.png")
r2_heatmap("test_r2_full", "XGBoost Test R² (all features in group)", "results_heatmap_full.png")

kept = results.pivot(index="group", columns="feature", values="n_features_selected")[order]
fig, ax = plt.subplots(figsize=(9, FIG_H))
sns.heatmap(kept, annot=True, fmt=".0f", cmap="Blues", ax=ax,
            cbar_kws={"label": "Features kept"})
ax.set_title("XGBoost: features kept after elimination")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/features_kept_heatmap.png", dpi=200)
plt.close(fig)

# Contribution heatmaps for each multi-feature set (gray = removed)
for name, feats in features.items():
    if len(feats) < 2:
        continue
    sub = importances[importances.feature_set == name]
    groups = sorted(results["group"].unique())

    for value, cmap, center, label, suffix in [
        ("signed_shap_importance", "RdBu_r", 0,
         "Mean |SHAP| signed by direction (AAIR units)", "shap"),
        ("perm_importance_mean", "viridis", None,
         "Permutation importance (drop in test R²)", "permutation"),
    ]:
        heat = (sub.pivot(index="group", columns="feature", values=value)
                   .reindex(index=groups, columns=feats))
        fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(feats) + 4), FIG_H))
        ax.set_facecolor("lightgray")
        sns.heatmap(heat, annot=True, fmt=".2f", cmap=cmap, center=center, ax=ax,
                    cbar_kws={"label": label})
        ax.set_xlabel("Feature")
        ax.set_ylabel("Cancer Type")
        ax.set_title(f"XGBoost {name} features: {label.split(' (')[0]}\n(gray = removed)")
        plt.tight_layout()
        safe = name.lower().replace(" ", "_")
        plt.savefig(f"{OUT_DIR}/{safe}_{suffix}_heatmap.png", dpi=200)
        plt.close(fig)