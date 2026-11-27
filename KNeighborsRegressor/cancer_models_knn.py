import os
import sys
import time

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GridSearchCV, KFold


DATA_PATH = "/home/jcloud/fall26/med264/californiahealthmaps_mssa_all.csv"
OUTPUT_DIR = "/home/jcloud/fall26/med264/knn_outs"
RANDOM_STATE = 42   
N_JOBS = -1
K_VALUES = [1, 3, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200]
WEIGHTS = ["uniform", "distance"]
CV_FOLDS = 5         #

cancers = ["Breast", "CRC", "Kidney", "Liver", "Lung", "Lymph", "Mela", "Pancreas",
           "Prostate", "Thyroid", "Urinary", "Uterine"]
df = pd.read_csv(DATA_PATH)

all_features = ["QNSES","PopAll","PerRural","PerUninsured","PerForeignBorn",
            "PerWhite","PerBlack","PerAsian","PerHispanic","PerDocVisit",
            "PerMenPrev","PerWomenPrev"]
race_features = ["PerWhite","PerBlack","PerAsian","PerHispanic"]
medical_features = {
    "Breast": ["PerDocVisit","PerWomenPrev", "PerMammo"],
    "CRC": ["PerDocVisit", "PerMenPrev","PerWomenPrev","PerFOBT"],
    "Kidney": ["PerDocVisit","PerMenPrev","PerWomenPrev"],
    "Liver": ["PerDocVisit","PerMenPrev","PerWomenPrev"],
    "Lung": ["PerDocVisit","PerMenPrev","PerWomenPrev"],
    "Lymph": ["PerDocVisit","PerMenPrev","PerWomenPrev"],
    "Mela": ["PerDocVisit","PerMenPrev","PerWomenPrev"],
    "Pancreas": ["PerDocVisit","PerMenPrev","PerWomenPrev"],
    "Prostate": ["PerDocVisit","PerMenPrev"],
    "Thyroid": ["PerDocVisit","PerMenPrev","PerWomenPrev"],
    "Urinary": ["PerDocVisit","PerMenPrev","PerWomenPrev"],
    "Uterine": ["PerDocVisit","PerWomenPrev", "PerCervical"]
}
race_and_medical_features = {}
for key, value in medical_features.items():
    copy = value.copy()
    copy.extend(race_features)
    race_and_medical_features[key] = copy
socioeconomic_features = ["QNSES"]
rural_features = ["PerRural"]
insurance_features = ["PerUninsured"]
socio_rural_and_insurance_features = socioeconomic_features.copy()
socio_rural_and_insurance_features.extend(rural_features)
socio_rural_and_insurance_features.extend(insurance_features)
foreign_features = ["PerForeignBorn"]
population_features = ["PopAll"]
features = {"All": all_features,
            "Race": race_features,
            "Medical": medical_features,
            "Socioeconomic": socioeconomic_features,
            "Rural": rural_features,
            "Insurance": insurance_features,
            "Foreign": foreign_features,
            "Population Count": population_features,
            "Race and Medical": race_and_medical_features,
            "Socio, Rural, and Insurance": socio_rural_and_insurance_features}

cancers_to_run = sys.argv[1:] if len(sys.argv) > 1 else cancers
unknown = set(cancers_to_run) - set(cancers)
if unknown:
    sys.exit(f"Unknown cancer name(s): {sorted(unknown)}. Choose from {cancers}")

os.makedirs(OUTPUT_DIR, exist_ok=True)

def build_knn():

    return make_pipeline(
        SimpleImputer(strategy="median"), 
        StandardScaler(),
        KNeighborsRegressor(
            n_neighbors=10,        
            weights="uniform",     
            p=2,
        ),
    )

K_PARAM = "kneighborsregressor__n_neighbors"
WEIGHTS_PARAM = "kneighborsregressor__weights"


cv_splitter = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

results = []       
hp_results = []    
start = time.time()

for cancer in cancers_to_run:
    for sex in ["Both", "Male", "Female"]:
        for years in ["05yr", "10yr"]:
            cancer_df = df[(df.Cancer == cancer) & (df.Sex == sex) & (df.Years == years)]
            cancer_df = cancer_df.dropna(subset=["AAIR"])
            if len(cancer_df) < 100:
                print(f"Skipping {cancer}, {sex}, {years}")
                continue

            for name, feature in features.items():
                if name == "Medical" or name == "Race and Medical":
                    feature = feature[cancer]
                X, y = cancer_df[feature], cancer_df["AAIR"]

                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.10, random_state=RANDOM_STATE)


                largest_cv_fold = len(y_train) * (CV_FOLDS - 1) // CV_FOLDS
                param_grid = {
                    K_PARAM: [k for k in K_VALUES if k <= largest_cv_fold],
                    WEIGHTS_PARAM: WEIGHTS,
                }

                search = GridSearchCV(
                    estimator=build_knn(),
                    param_grid=param_grid,
                    cv=cv_splitter,
                    scoring="r2",       
                    n_jobs=N_JOBS,      
                    refit=True,
                )
                search.fit(X_train, y_train)
                pred = search.predict(X_test)

                results.append({
                    "cancer": cancer,
                    "sex": sex,
                    "years": years,
                    "feature": name,
                    "n_features": len(feature),
                    "n_train": len(y_train),
                    "n_test": len(y_test),
                    "knn_k": search.best_params_[K_PARAM],
                    "knn_weights": search.best_params_[WEIGHTS_PARAM],
                    "cv_r2": search.best_score_,
                    "test_r2": r2_score(y_test, pred),
                    "test_rmse": mean_squared_error(y_test, pred) ** 0.5,
                })

                cv_table = pd.DataFrame(search.cv_results_)
                for _, row in cv_table.iterrows():
                    hp_results.append({
                        "cancer": cancer,
                        "sex": sex,
                        "years": years,
                        "feature": name,
                        "k": row[f"param_{K_PARAM}"],
                        "weights": row[f"param_{WEIGHTS_PARAM}"],
                        "mean_cv_r2": row["mean_test_score"],
                        "std_cv_r2": row["std_test_score"],   
                        "rank": row["rank_test_score"],     
                    })

            elapsed = (time.time() - start) / 60
            print(f"Done {cancer}, {sex}, {years}  ({elapsed:.1f} min elapsed)")

results = pd.DataFrame(results)
hp_results = pd.DataFrame(hp_results)
hp_results["k"] = hp_results["k"].astype(int)
results.to_csv(os.path.join(OUTPUT_DIR, "model_results.csv"), index=False)
hp_results.to_csv(os.path.join(OUTPUT_DIR, "hyperparameter_results.csv"), index=False)

hp_results["is_best"] = hp_results["rank"] == 1
overall = (hp_results
           .groupby(["k", "weights"])
           .agg(median_cv_r2=("mean_cv_r2", "median"),
                times_chosen=("is_best", "sum"))
           .reset_index()
           .sort_values("median_cv_r2", ascending=False))
overall.to_csv(os.path.join(OUTPUT_DIR, "hyperparameter_ranking.csv"), index=False)

order = ["All", "Race", "Medical", "Race and Medical", "Socioeconomic", "Rural",
         "Insurance", "Socio, Rural, and Insurance", "Foreign", "Population Count"]
results["group"] = results["cancer"] + " | " + results["sex"] + " | " + results["years"]

diverging = LinearSegmentedColormap.from_list(
    "red_grey_blue",
    ["#9e2a2a", "#e34948", "#f3b4b0", "#f0efec", "#9ec5f4", "#2a78d6", "#104281"])
fig_height = max(4, 0.25 * results["group"].nunique() + 2)

heat = results.pivot(index="group", columns="feature", values="test_r2")[order]
fig, ax = plt.subplots(figsize=(9, fig_height))
sns.heatmap(heat, annot=True, fmt=".2f", cmap=diverging, center=0, vmin=-1, vmax=1,
            linewidths=1, linecolor="white", ax=ax, cbar_kws={"label": "Test R²"})
ax.set_xlabel("Feature")
ax.set_ylabel("Cancer Type")
ax.set_title("Best KNN per model: Test Set R²")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "results_heatmap.png"), dpi=200)
plt.close(fig)


ink, muted, grid = "#1f1e1c", "#6b6a66", "#e8e7e4"
line_colours = {"uniform": "#2a78d6", "distance": "#eb6834"}
panels = [("'All' feature set only", hp_results[hp_results.feature == "All"]),
          ("All feature sets pooled", hp_results)]

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
for ax, (title, table) in zip(axes, panels):
    curves = table.groupby(["weights", "k"])["mean_cv_r2"].median().unstack("weights")

    end_y = curves.iloc[-1]
    y_span = curves.values.max() - curves.values.min()
    nudge = 7 if abs(end_y["distance"] - end_y["uniform"]) < 0.05 * y_span else 0
    for w in WEIGHTS:
        ax.plot(curves.index, curves[w], color=line_colours[w], lw=2,
                marker="o", ms=5, label=w)
        above = end_y[w] >= end_y.drop(w).iloc[0]
        ax.annotate(w, (curves.index[-1], end_y[w]),
                    xytext=(6, nudge if above else -nudge),
                    textcoords="offset points", va="center", fontsize=9, color=ink)
        best_k = curves[w].idxmax()
        ax.plot(best_k, curves[w].max(), marker="o", ms=9, mfc="none",
                mec=line_colours[w], mew=1.5)
    ax.set_xscale("log")   
    ticks = [k for k in [1, 3, 5, 10, 20, 50, 100, 200] if k <= curves.index.max()]
    ax.set_xticks(ticks)
    ax.set_xticklabels(ticks)
    ax.minorticks_off()
    ax.set_xlabel("k (number of neighbors, log scale)")
    ax.set_title(title, loc="left", fontsize=11, color=ink)
    ax.grid(color=grid, lw=0.6)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#bdbcb8")
    ax.tick_params(colors=muted)
axes[0].set_ylabel("Median cross-validated R²")
axes[0].legend(frameon=False, loc="lower right")
fig.suptitle("KNN: cross-validated R² against k (circled = best k for each weighting)",
             x=0.01, ha="left", fontsize=12, color=ink)
plt.savefig(os.path.join(OUTPUT_DIR, "hyperparameter_curves.png"), dpi=200)
plt.close(fig)