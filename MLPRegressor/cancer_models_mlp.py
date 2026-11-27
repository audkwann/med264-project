import os
import sys
import time
import warnings

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

from sklearn.neural_network import MLPRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.exceptions import ConvergenceWarning


DATA_PATH = "/home/jcloud/fall26/med264/californiahealthmaps_mssa_all.csv"
OUTPUT_DIR = "mlp_outs"
RANDOM_STATE = 42   
N_JOBS = -1
HIDDEN_LAYER_SIZES = [
    (4,), (8,), (16,), (32,), (64,),  
    (16, 8), (32, 16), (64, 32),       
    (32, 16, 8),                      
]
ALPHAS = [0.3, 1, 3, 10, 30]
CV_FOLDS = 5       
MAX_ITER = 500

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


def build_mlp():

    mlp_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),  
        StandardScaler(),
        MLPRegressor(
            hidden_layer_sizes=(16,),   
            activation="relu",          
            solver="lbfgs",
            alpha=10,                  
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE,
        ),
    )
    return TransformedTargetRegressor(regressor=mlp_pipeline, transformer=StandardScaler())


ARCH_PARAM = "regressor__mlpregressor__hidden_layer_sizes"
ALPHA_PARAM = "regressor__mlpregressor__alpha"
PARAM_GRID = {ARCH_PARAM: HIDDEN_LAYER_SIZES, ALPHA_PARAM: ALPHAS}


def count_weights(n_inputs, hidden_layers):

    sizes = [n_inputs, *hidden_layers, 1]
    return sum((sizes[i] + 1) * sizes[i + 1] for i in range(len(sizes) - 1))

cv_splitter = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
warnings.filterwarnings("ignore", category=ConvergenceWarning)


results = []       
arch_results = []   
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


                search = GridSearchCV(
                    estimator=build_mlp(),
                    param_grid=PARAM_GRID,
                    cv=cv_splitter,
                    scoring="r2",        
                    n_jobs=N_JOBS,       
                    refit=True,
                )
                search.fit(X_train, y_train)
                pred = search.predict(X_test)   

                best_arch = search.best_params_[ARCH_PARAM]
                best_alpha = search.best_params_[ALPHA_PARAM]

                fitted_mlp = search.best_estimator_.regressor_.named_steps["mlpregressor"]

                results.append({
                    "cancer": cancer,
                    "sex": sex,
                    "years": years,
                    "feature": name,
                    "n_features": len(feature),
                    "n_train": len(y_train),
                    "n_test": len(y_test),
                    "mlp_hidden_layers": str(best_arch),
                    "mlp_alpha": best_alpha,
                    "mlp_n_weights": count_weights(len(feature), best_arch),
                    "cv_r2": search.best_score_,
                    "test_r2": r2_score(y_test, pred),
                    "test_rmse": mean_squared_error(y_test, pred) ** 0.5,
                    "n_iter": fitted_mlp.n_iter_,
                    "converged": fitted_mlp.n_iter_ < MAX_ITER,
                })

                cv_table = pd.DataFrame(search.cv_results_)
                for _, row in cv_table.iterrows():
                    arch = row[f"param_{ARCH_PARAM}"]
                    arch_results.append({
                        "cancer": cancer,
                        "sex": sex,
                        "years": years,
                        "feature": name,
                        "hidden_layers": str(arch),
                        "n_hidden_layers": len(arch),
                        "n_weights": count_weights(len(feature), arch),
                        "alpha": row[f"param_{ALPHA_PARAM}"],
                        "mean_cv_r2": row["mean_test_score"],
                        "std_cv_r2": row["std_test_score"],   
                        "rank": row["rank_test_score"],     
                    })

            elapsed = (time.time() - start) / 60
            print(f"Done {cancer}, {sex}, {years}  ({elapsed:.1f} min elapsed)")

results = pd.DataFrame(results)
arch_results = pd.DataFrame(arch_results)
results.to_csv(os.path.join(OUTPUT_DIR, "model_results.csv"), index=False)
arch_results.to_csv(os.path.join(OUTPUT_DIR, "architecture_results.csv"), index=False)

arch_results["is_best"] = arch_results["rank"] == 1
overall = (arch_results
           .groupby(["hidden_layers", "alpha"])
           .agg(median_cv_r2=("mean_cv_r2", "median"),
                times_chosen=("is_best", "sum"))
           .reset_index()
           .sort_values("median_cv_r2", ascending=False))
overall.to_csv(os.path.join(OUTPUT_DIR, "architecture_ranking.csv"), index=False)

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
ax.set_title("Best MLP per model: Test Set R²")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "results_heatmap.png"), dpi=200)
plt.close(fig)


def summarise_architectures(table):
    return (table.groupby(["hidden_layers", "alpha"])["mean_cv_r2"].median()
                 .unstack("alpha")
                 .loc[[str(a) for a in HIDDEN_LAYER_SIZES]])

panels = [
    ("'All' feature set only", summarise_architectures(arch_results[arch_results.feature == "All"])),
    ("All feature sets pooled", summarise_architectures(arch_results)),
]
row_labels = [f"{a}  ({count_weights(len(all_features), a):,} weights*)"
              for a in HIDDEN_LAYER_SIZES]

fig, axes = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
for ax, (title, summary) in zip(axes, panels):
    summary.index = row_labels
    summary.columns = [f"{a:g}" for a in summary.columns]  

    norm = TwoSlopeNorm(vcenter=0,
                        vmin=min(summary.values.min(), -0.01),
                        vmax=max(summary.values.max(), 0.01))
    sns.heatmap(summary, annot=True, fmt=".3f", cmap=diverging, norm=norm,
                linewidths=1, linecolor="white", ax=ax,
                cbar_kws={"label": "Median cross-validated R²"})
    ax.set_title(title)
    ax.set_xlabel("alpha (L2 regularisation strength)")
    ax.set_ylabel("")
axes[0].set_ylabel("Hidden layer sizes")
fig.suptitle("MLP architecture comparison (median CV R² across cancer groups)")
fig.text(0.01, 0.01, f"*number of weights with the 'All' feature set ({len(all_features)} inputs)",
         fontsize=8, color="#52514e")
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.savefig(os.path.join(OUTPUT_DIR, "architecture_heatmap.png"), dpi=200)
plt.close(fig)
