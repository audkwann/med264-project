import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.metrics import r2_score, mean_squared_error

# SHAP is optional. If the `shap` package is installed, mean |SHAP| is used to
# rank features; otherwise the script falls back to impurity importance.
try:
    import shap
    HAVE_SHAP = True
except ImportError:
    HAVE_SHAP = False
    print("`shap` not installed: ranking features by impurity importance instead. "
          "Run `python -m pip install shap` to add SHAP values.")

OUT_DIR = "all_cancers/random_forest"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
# Elimination uses the forest's out-of-bag (OOB) R² instead of k-fold CV.
# Each tree is scored on the training rows it didn't see, so one fit gives an
# honest estimate. That's about 5x faster than 5-fold CV, which matters when
# looping over every cancer type.
TOL = 0.01
N_PERM_REPEATS = 30

RF_PARAMS = dict(
    n_estimators=300,
    max_features=0.5,      # consider half the features at each split (decorrelates trees)
    min_samples_leaf=5,    # limits overfitting on a few hundred rows
    oob_score=True,
    random_state=42,
    n_jobs=-1,
)

df = pd.read_csv("/Users/ellemarsyla/Downloads/med264-project/californiahealthmaps_alldata/californiahealthmaps_mssa_all.csv")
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
    # Imputer kept for missing values; no scaler, since tree splits don't depend on scale.
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestRegressor(**RF_PARAMS),
    )


def oob_r2(X, y, cols):
    """OOB R² on the training data for a given feature subset."""
    model = make_model().fit(X[cols], y)
    return model.named_steps["randomforestregressor"].oob_score_


def backward_eliminate(X, y, cols, tol=TOL):
    """
    Backward elimination on training data only. Each round drops the feature
    whose removal gives the highest OOB R², as long as that score stays within
    `tol` of the best score seen so far.
    """
    cols = list(cols)
    current = oob_r2(X, y, cols)
    best_seen = current
    history = [{"step": 0, "removed": None, "n_features": len(cols), "oob_r2": current}]

    while len(cols) > 1:
        scores = {c: oob_r2(X, y, [k for k in cols if k != c]) for c in cols}
        drop, score = max(scores.items(), key=lambda kv: kv[1])
        if score < best_seen - tol:
            break
        cols.remove(drop)
        current = score
        best_seen = max(best_seen, score)
        history.append({"step": len(history), "removed": drop,
                        "n_features": len(cols), "oob_r2": score})
    return cols, current, history


def pd_direction(model, X, i):
    """Direction of a feature's effect from its partial dependence curve:
    +1 = predictions rise as the feature rises, -1 = they fall.
    Returned as a correlation, so values near 0 mean flat or U-shaped."""
    avg = partial_dependence(model, X, [i], kind="average", grid_resolution=20)["average"][0]
    if len(avg) < 2 or np.allclose(avg, avg[0]):
        return np.nan
    return np.corrcoef(np.arange(len(avg)), avg)[0, 1]


results, histories, importances = [], [], []

for cancer in cancers:
    for sex in ["Both", "Male", "Female"]:
        for years in ["05yr", "10yr"]:
            print(f"\n{cancer} | {sex} | {years}")
            cancer_df = df[(df.Cancer == cancer) & (df.Sex == sex) & (df.Years == years)]
            cancer_df = cancer_df.dropna(subset=["AAIR"])
            if len(cancer_df) < 100:
                continue
            assert cancer_df["AreaID"].is_unique

            for name, feature in features.items():
                if cancer == "Uterine" and name == "Medical":
                    feature = ["PerDocVisit","PerWomenPrev"]
                # Cast to float: partial_dependence refuses integer columns (e.g. QNSES quintiles)
                X, y = cancer_df[feature].astype(float), cancer_df["AAIR"]
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.10, random_state=42)

                # Full model for comparison
                full_model = make_model().fit(X_train, y_train)
                full_pred = full_model.predict(X_test)
                oob_full = full_model.named_steps["randomforestregressor"].oob_score_

                # Iterative removal
                selected, oob_selected, history = backward_eliminate(X_train, y_train, feature)
                for h in history:
                    histories.append({"cancer": cancer, "sex": sex, "years": years,
                                      "feature_set": name, **h})

                model = make_model().fit(X_train[selected], y_train)
                pred = model.predict(X_test[selected])
                rf = model.named_steps["randomforestregressor"]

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
                    "oob_r2_full": oob_full,
                    "oob_r2_selected": oob_selected,
                    "test_r2_full": r2_score(y_test, full_pred),
                    "test_r2": r2_score(y_test, pred),
                    "test_rmse": mean_squared_error(y_test, pred) ** 0.5,
                })

                # ---- Feature contributions ----
                # 1) Mean |SHAP| on training data (if shap installed): average size of
                #    each feature's push on predictions, in AAIR units.
                # 2) Impurity importance: share of variance reduction from each
                #    feature's splits. Fast, but biased toward features with many
                #    unique values (e.g. PopAll).
                # 3) Permutation importance on the test set: drop in R² when shuffled.
                # 4) Direction from partial dependence (+ = higher value -> higher AAIR).
                names = list(model[:-1].get_feature_names_out())
                impurity = dict(zip(names, rf.feature_importances_))

                if HAVE_SHAP:
                    Xt = model[:-1].transform(X_train[selected])
                    sv = shap.TreeExplainer(rf).shap_values(Xt, check_additivity=False)
                    mean_abs_shap = dict(zip(names, np.abs(sv).mean(axis=0)))
                else:
                    mean_abs_shap = {}

                perm = permutation_importance(model, X_test[selected], y_test,
                                              scoring="r2", n_repeats=N_PERM_REPEATS,
                                              random_state=42)

                for i, f in enumerate(selected):
                    direction = pd_direction(model, X_train[selected], i)
                    sign = np.sign(direction) if pd.notna(direction) else np.nan
                    rank_value = mean_abs_shap.get(f, np.nan) if HAVE_SHAP else impurity.get(f, np.nan)
                    importances.append({
                        "cancer": cancer, "sex": sex, "years": years,
                        "feature_set": name, "feature": f,
                        "mean_abs_shap": mean_abs_shap.get(f, np.nan),
                        "impurity_importance": impurity.get(f, np.nan),
                        "perm_importance_mean": perm.importances_mean[i],
                        "perm_importance_std": perm.importances_std[i],
                        "pd_direction": direction,
                        "rank_value": rank_value,
                        "signed_importance": rank_value * sign,
                    })

results = pd.DataFrame(results)
histories = pd.DataFrame(histories)
importances = pd.DataFrame(importances)
importances["rank"] = (importances
                       .groupby(["cancer", "sex", "years", "feature_set"])["rank_value"]
                       .rank(ascending=False, method="first").astype(int))
RANK_LABEL = "mean |SHAP|" if HAVE_SHAP else "impurity importance"

results.to_csv(f"{OUT_DIR}/model_results.csv", index=False)
histories.to_csv(f"{OUT_DIR}/elimination_history.csv", index=False)
importances.sort_values(["cancer", "sex", "years", "feature_set", "rank"]) \
           .to_csv(f"{OUT_DIR}/feature_importance.csv", index=False)

# ---------------------------------------------------------------------------
# Printed summary
# ---------------------------------------------------------------------------
print(f"\nTop 3 features by {RANK_LABEL} (feature set = All, after elimination)")
top = importances[(importances.feature_set == "All") & (importances["rank"] <= 3)]
for (c, s, yr), g in top.groupby(["cancer", "sex", "years"]):
    items = ", ".join(
        f"{r.feature} ({r.rank_value:.2f}, "
        f"{'?' if pd.isna(r.pd_direction) else ('+' if r.pd_direction >= 0 else '-')})"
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


r2_heatmap("test_r2", "Random Forest Test R² (after feature elimination)", "results_heatmap.png")
r2_heatmap("test_r2_full", "Random Forest Test R² (all features in group)", "results_heatmap_full.png")

kept = results.pivot(index="group", columns="feature", values="n_features_selected")[order]
fig, ax = plt.subplots(figsize=(9, FIG_H))
sns.heatmap(kept, annot=True, fmt=".0f", cmap="Blues", ax=ax,
            cbar_kws={"label": "Features kept"})
ax.set_title("Random Forest: features kept after elimination")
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
        ("signed_importance", "RdBu_r", 0,
         f"{RANK_LABEL} signed by direction", "signed_importance"),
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
        ax.set_title(f"Random Forest {name} features: {label.split(' (')[0]}\n(gray = removed)")
        plt.tight_layout()
        safe = name.lower().replace(" ", "_")
        plt.savefig(f"{OUT_DIR}/{safe}_{suffix}_heatmap.png", dpi=200)
        plt.close(fig)
