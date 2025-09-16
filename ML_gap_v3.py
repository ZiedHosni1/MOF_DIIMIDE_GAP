#!/usr/bin/env python
import sys
from joblib import Memory
_memory = Memory(location="cache_dir", verbose=0)
try:
    # py3.7+ only
    sys.stdout.reconfigure(encoding="utf-8", errors="ignore")
except AttributeError:
    pass
from sklearn.ensemble import StackingRegressor
from sklearn.preprocessing import PowerTransformer
import plotly.express as px
import optuna
from sklearn.manifold import TSNE
from sklearn.model_selection import learning_curve
from scipy.stats import linregress
from scipy.spatial.distance import mahalanobis
from sklearn.decomposition import PCA
import argparse, json, os
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
import lightgbm as lgb
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    GradientBoostingRegressor,
    AdaBoostRegressor
)
from sklearn.base import TransformerMixin
from sklearn.model_selection import KFold, cross_validate
from sklearn.preprocessing import normalize
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import RidgeCV
from sklearn import exceptions
from sklearn.gaussian_process import GaussianProcessRegressor
from catboost import CatBoostRegressor
from sklearn.preprocessing import FunctionTransformer
from datetime import datetime
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import shap
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from re import sub
import re
from typing import Callable, Any, Dict, List, Optional, Tuple, Union
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error
from mapie.regression import MapieRegressor
from mapie.conformity_scores import AbsoluteConformityScore
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import logging
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
# Capture warnings and route them to logging.
logging.captureWarnings(True)
# Create a logger and set its overall level.
logger = logging.getLogger()
logger.setLevel(logging.INFO)
# Define a common formatter.
formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
# --- Console Handler: outputs to the console ---
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)
# --- Full Log File Handler: logs all messages at INFO and above ---
full_log_handler = logging.FileHandler("experiment_full.log", mode='w')
full_log_handler.setFormatter(formatter)
logger.addHandler(full_log_handler)
# --- Warnings File Handler: logs only messages with WARNING level ---
warnings_handler = logging.FileHandler("experiment_warnings.log", mode='w')
warnings_handler.setLevel(logging.WARNING)
warnings_handler.setFormatter(formatter)
# Define a filter that passes only WARNING-level log records.
class WarningFilter(logging.Filter):
    def filter(self, record):
        return record.levelno == logging.WARNING

warnings_handler.addFilter(WarningFilter())
logger.addHandler(warnings_handler)

# Global configuration flags
# Choose between:
#  - nested CV (outer folds + inner hyperparameter tuning)
#  - single hold‑out test set

DO_EDA = False
DO_CONFORMAL = True
DO_SHAP = True
DO_LEARNING_CURVE = True
DO_OUTLIER_ANALYSIS = False
DO_RESIDUALS_PLOTS = False
DO_PRED_VS_ACTUAL = True
DO_REPORT = True
DO_UNIT_TESTS = True
DO_STACKING = False
N_REPEATS = 3
DO_BAYESIAN_TUNING=False
USE_SAVED_HYPERPARAMS=False
# → we’ll only create OUTPUT_DIR inside main()
# OUTPUT_DIR = "model_outputs"
# os.makedirs(OUTPUT_DIR, exist_ok=True)
# Specify the features (excluding the target "Eint(kcal/mol)") that will be used for EDA
RAW_EDA_FEATURES = ["Substitution_Effect","Energy Gap (eV)","SPS","MinEStatIndex","BCUT2D_LOGPLOW","VSA_EState7","VSA_EState1"]
MAX_PAIRPLOT_FEATURES = 10
MAX_PAIRPLOT_ROWS     = 500
# -----------------------
# UTILITY FUNCTIONS & PREPROCESSING
# -----------------------
def log_progress(stage: str,
                 X: pd.DataFrame,
                 y: Optional[pd.Series],
                 output_dir: str,
                 file_name: str = "data_progress.txt") -> None:
    """
    Append to a text file:
      - timestamp
      - stage name
      - X.shape
      - y.describe()
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, file_name)
    with open(path, "a") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} — {stage}\n")
        f.write(f"    X: {X.shape[0]} samples, {X.shape[1]} features\n")
        if y is not None:
            desc = y.describe().to_dict()
            f.write(f"    y: count={desc.get('count')}, "
                    f"mean={desc.get('mean'):.3f}, "
                    f"std={desc.get('std'):.3f}, "
                    f"min={desc.get('min'):.3f}, "
                    f"max={desc.get('max'):.3f}\n")
        f.write("\n")
"""
def sanitize_filename(name: str) -> str:
    name = name.replace("\n", " ").strip()
    name = name.replace(" ", "_")
    return re.sub(r'[<>:"/\\|?*]', '', name)
"""
def convert_none_for_saving(params: dict) -> dict:
    # Returns a new dict in which None is replaced by the string "None"
    return {k: ("None" if v is None else v) for k, v in params.items()}


def load_data(file_path: str, target_column: str = "target") -> pd.DataFrame:
    try:
        data = pd.read_csv(file_path)
    except Exception as e:
        logging.error(f"Error loading {file_path}: {e}")
        sys.exit(1)
    if target_column not in data.columns:
        logging.error(f"Target column '{target_column}' not found.")
        sys.exit(1)

    # Assert that the dataset is not empty.
    assert not data.empty, "Loaded data is empty."

    # Remove duplicate samples.
    data = data.drop_duplicates().reset_index(drop=True)

    # Shuffle the dataset after loading to randomize the sample order.
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)

    logging.info(f"Data loaded, duplicates removed and shuffled with columns: {data.columns.tolist()}")
    return data

# -----------------------
# t‑SNE PLOTTING
# -----------------------
def plot_tsne_no_pca(
        X: pd.DataFrame,
        y: pd.Series,
        output_path: str,
        model_name: str = "tSNE",
        perplexity: float = 30,
        random_state: int = 42
) -> float:
    """
    Creates a 2D t‑SNE plot of X colored by y.

    Steps:
      1. Converts all columns of X to numeric (non-convertible entries become NaN).
      2. If any missing values are detected, imputes them using the mean strategy.
      3. Computes a t-SNE embedding and plots the result.

    Returns:
      The KL divergence from the TSNE model if available.

    Note: Ensure that output_path is a full file path (e.g., "model_outputs/tsne_plot.png").
    """
    # Convert all columns to numeric (non-numeric values become NaN)
    X_numeric = X.apply(pd.to_numeric, errors='coerce')

    # Check and impute missing values if any
    if X_numeric.isnull().values.any():
        logging.info(
            "Missing values detected in X (after conversion to numeric). Imputing missing values using mean strategy.")
        imputer = SimpleImputer(strategy="mean")
        X_imputed = imputer.fit_transform(X_numeric)
        X_numeric = pd.DataFrame(X_imputed, columns=X_numeric.columns, index=X_numeric.index)

    # Initialize TSNE and compute embedding
    tsne_model = TSNE(n_components=2, perplexity=perplexity, random_state=random_state)
    X_embedded = tsne_model.fit_transform(X_numeric)
    kl_div = getattr(tsne_model, "kl_divergence_", None)

    # Plot the t-SNE embedding
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(X_embedded[:, 0], X_embedded[:, 1], c=y, cmap="rainbow", alpha=0.8)
    title_str = f"t-SNE: {model_name} (KL={kl_div:.2f})" if kl_div is not None else f"t-SNE: {model_name}"
    plt.title(title_str, fontsize=14, fontweight="bold")
    plt.xlabel("t-SNE Dim 1")
    plt.ylabel("t-SNE Dim 2")
    cbar = plt.colorbar(sc)
    cbar.set_label("Target", fontsize=12)
    plt.tight_layout()

    # Ensure output_path has a valid directory; if not, use the current directory.
    output_dir = os.path.dirname(output_path)
    if output_dir == "":
        output_dir = "."
    os.makedirs(output_dir, exist_ok=True)

    plt.savefig(output_path, dpi=600)
    plt.close()

    return kl_div if kl_div is not None else float("nan")

# -----------------------
# CONFORMAL PREDICTION PLOTTING
# -----------------------
def prediction_interval_plot(
        base_model,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        output_dir: str,
        model_name: str,
        alpha: float = 0.32
        ) -> dict:
    """
    Plots MAPIE prediction intervals with error bars.
    If `base_model` is a sklearn Pipeline, pass full X through it
    (so it can do its own preprocessing). Otherwise, drop to numeric only.
    Returns dict with Coverage & Efficiency.
    """
    # decide which X to feed into Mapie
    # inside prediction_interval_plot:
    is_pipeline = (
            isinstance(base_model, Pipeline)
            or isinstance(base_model, TransformedTargetRegressor)
            or (hasattr(base_model, "regressor_")
                and isinstance(base_model.regressor_, Pipeline))
    )

    if is_pipeline:
        # let Mapie call .fit/.predict on the *full* DataFrame
        X_tr_fit = X_train
        X_te_fit = X_test
    else:
        # raw-estimator: only numeric
        numeric_cols = X_train.select_dtypes(include="number").columns
        X_tr_fit = X_train[numeric_cols]
        X_te_fit = X_test[numeric_cols]
        assert X_tr_fit.shape[1] > 0, f"{model_name}: no numeric cols!"
        assert list(X_tr_fit.columns) == list(X_te_fit.columns), \
            f"{model_name}: train/test mismatch after numeric filter"

    # --- fit Mapie ---
    mapie = MapieRegressor(
        estimator=base_model,
        cv=5,
        method="plus",  # jackknife+ style
        agg_function="mean",
        conformity_score=LooseConformityScore()
    )
    mapie.fit( X_tr_fit, y_train )

    # --- predict & reshape ---
    y_pred, y_pis = mapie.predict( X_te_fit, alpha=alpha )
    y_pred  = y_pred.ravel()
    y_pis   = y_pis.reshape(len(y_pred), 2)

    # --- build DataFrame for plotting ---
    df_plot = pd.DataFrame({
        "Actual":    y_test.values,
        "Predicted": y_pred,
        "Lower":     y_pis[:, 0],
        "Upper":     y_pis[:, 1]
    }).sort_values("Actual")

    # compute errors for errorbars
    lower_err = np.clip(df_plot["Predicted"] - df_plot["Lower"], 0, None)
    upper_err = np.clip(df_plot["Upper"]     - df_plot["Predicted"], 0, None)
    yerr = np.vstack((lower_err, upper_err))

    # --- plot ---
    plt.figure(figsize=(10, 6))
    plt.errorbar(
        df_plot["Actual"],
        df_plot["Predicted"],
        yerr=yerr,
        fmt='o',
        ecolor='gray',
        capsize=5,
        alpha=0.7,
    )
    mn = min(df_plot[["Actual","Lower"]].min().min(),
             df_plot[["Actual","Upper"]].max().max())
    mx = max(df_plot[["Actual","Lower"]].min().min(),
             df_plot[["Actual","Upper"]].max().max())
    plt.plot([mn, mx], [mn, mx], 'k--', lw=1)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")

    # compute coverage & efficiency
    cov = np.mean((df_plot["Actual"] >= df_plot["Lower"]) &
                  (df_plot["Actual"] <= df_plot["Upper"]))
    eff = np.mean(df_plot["Upper"] - df_plot["Lower"])
    plt.title(f"Prediction Intervals: {model_name}    Coverage={cov:.2f}, Efficiency={eff:.2f}")

    # save
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{model_name}_prediction_intervals.png")
    plt.savefig(out_path, bbox_inches="tight", dpi=600)
    plt.close()

    return {"Coverage": cov, "Efficiency": eff}

def plot_conformal_separate(
    base_model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str,
    model_name: str,
    alphas: list = [0.32, 0.05, 0.01]
) -> None:
    """
    Creates separate conformal prediction interval plots for each significance level,
    ensuring that the intervals are not truncated.

    We compute a common min/max across both Actual values (x-axis) and
    the prediction interval bounds (y-axis), then set the plot limits accordingly.
    This keeps the 45° line truly diagonal.

    Parameters
    ----------
    base_model : Any
        The trained base model (e.g., from RandomForestRegressor).
    X_train : pd.DataFrame
        Training features.
    y_train : pd.Series
        Training targets.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        Test targets.
    output_dir : str
        Directory where the figures will be saved.
    model_name : str
        Used in the title and output filename.
    alphas : list, optional
        Significance levels for conformal intervals (e.g. 0.05 = 95% CI).
    """

    colors = {0.32: "green", 0.05: "blue", 0.01: "purple"}
    labels = {0.32: "68% CI", 0.05: "95% CI", 0.01: "99% CI"}

    n_test = len(X_test)
    os.makedirs(output_dir, exist_ok=True)

    for alpha in alphas:
        # If alpha is small, ensure enough test samples exist
        if alpha < 0.5:
            required_n = 1 / alpha
        else:
            required_n = 1 / (1 - alpha)

        if n_test <= required_n:
            logging.warning(
                f"Skipping alpha={alpha} for {model_name} because test size ({n_test})"
                f" is not > {required_n:.1f}"
            )
            continue

        # Fit MAPIE
        try:
            #mapie = MapieRegressor(base_model,cv = 5,method = method,agg_function = agg_function,eps = eps)
            mapie = MapieRegressor(
                estimator=base_model,
                cv=5,
                method="plus",  # jackknife+ style
                agg_function="mean",
                conformity_score=LooseConformityScore()
            )
            mapie.fit(X_train, y_train)
            y_pred, y_pis = mapie.predict(X_test, alpha=alpha)
        except ValueError as e:
            logging.warning(f"Skipping alpha={alpha} for {model_name} due to MAPIE error: {e}")
            continue

        y_pred = np.array(y_pred).ravel()
        y_pis = np.array(y_pis).reshape(n_test, 2)

        df_plot = pd.DataFrame({
            "Actual": y_test.values,
            "Predicted": y_pred,
            "Lower": y_pis[:, 0],
            "Upper": y_pis[:, 1]
        }, index=X_test.index).sort_values(by="Actual")

        # Calculate coverage & efficiency
        coverage = np.mean((df_plot["Actual"] >= df_plot["Lower"]) &
                           (df_plot["Actual"] <= df_plot["Upper"]))
        efficiency = np.mean(df_plot["Upper"] - df_plot["Lower"])

        # Compute error bars ensuring non-negative values
        lower_err = np.clip(df_plot["Predicted"] - df_plot["Lower"], 0, None)
        upper_err = np.clip(df_plot["Upper"] - df_plot["Predicted"], 0, None)
        yerr = np.vstack((lower_err, upper_err))

        # Create the figure
        plt.figure(figsize=(10, 6))
        plt.errorbar(
            df_plot["Actual"],
            df_plot["Predicted"],
            yerr=yerr,
            fmt='o',
            ecolor='gray',
            capsize=4,
            color=colors.get(alpha, "blue"),
            alpha=0.6,
            label=labels.get(alpha, f"{int((1 - alpha)*100)}% CI")
        )
        # Plot the 1:1 line as reference
        # We'll compute the combined min/max so we do not cut off intervals
        min_actual = df_plot["Actual"].min()
        max_actual = df_plot["Actual"].max()
        min_pred = df_plot["Lower"].min()
        max_pred = df_plot["Upper"].max()

        # Expand the range by 5%
        combined_min = min(min_actual, min_pred)
        combined_max = max(max_actual, max_pred)
        margin = 0.05 * (combined_max - combined_min)
        scale_min = combined_min - margin
        scale_max = combined_max + margin

        # Perfect diagonal from scale_min to scale_max
        plt.plot([scale_min, scale_max], [scale_min, scale_max], 'k--', lw=1, label="Ideal")

        # Set x and y limits so intervals are fully visible
        plt.xlim(scale_min, scale_max)
        plt.ylim(scale_min, scale_max)

        plt.scatter(df_plot["Actual"], df_plot["Actual"],
                    color='red', alpha=0.7, label="True Values")

        plt.xlabel("Actual")
        plt.ylabel("Predicted")
        plt.title(f"{labels.get(alpha, 'CI')}: {model_name}\n"
                  f"Coverage={coverage:.2f}, Efficiency={efficiency:.2f}")
        plt.legend(loc="best")

        # Save figure
        file_name = f"{model_name}_conformal_alpha_{int((1 - alpha) * 100)}.png"
        save_path = os.path.join(output_dir, file_name)
        plt.savefig(save_path, bbox_inches="tight", dpi=600)
        plt.close()
        logging.info(f"Conformal plot for alpha={alpha} saved to {save_path}")

# -----------------------
# DUAL‑AXIS METRIC PLOTTING
# -----------------------
def plot_selected_metrics_dual_axis(agg_df: pd.DataFrame, output_dir: str) -> None:
    # 1) only Test‐set
    df_test = agg_df[agg_df["Dataset"] == "Test"].copy()
    models = sorted(df_test["Model"].unique())
    if "Baseline" in models:
        models.remove("Baseline")
        models.insert(0, "Baseline")
    if "Stacked" in models:
        models.remove("Stacked")
        models.append("Stacked")

    # 2) pivot
    pivot_mean = df_test.pivot(index="Model", columns="Metric", values="Mean")
    pivot_std  = df_test.pivot(index="Model", columns="Metric", values="Std")

    # 3) override *both* mean & std from the bootstrap‐mean columns
    swaps = [
        ("R2_single",    "R2_bootstrap_mean"),
        ("RMSE_single",  "RMSE_bootstrap_mean"),
        ("Coverage",     "Coverage_bootstrap_mean"),
        ("Efficiency",   "Efficiency_bootstrap_mean"),
    ]
    for single_col, boot_col in swaps:
        if boot_col in pivot_mean.columns:
            pivot_mean[single_col] = pivot_mean[boot_col]
        if boot_col in pivot_std.columns:
            pivot_std[single_col]  = pivot_std[boot_col]

    # 4) rename so legend/text is explicit
    rename_map = {
        "R2_single":    "R² (bootstrap mean)",
        "RMSE_single":  "RMSE (bootstrap mean)",
        "Coverage":     "Coverage (bootstrap mean)",
        "Efficiency":   "Efficiency (bootstrap mean)",
    }
    pivot_mean.rename(columns=rename_map, inplace=True)
    pivot_std.rename(columns=rename_map, inplace=True)

    # 5) pick your four in the order you like
    left_metrics  = ["R² (bootstrap mean)", "Coverage (bootstrap mean)"]
    right_metrics = ["RMSE (bootstrap mean)", "Efficiency (bootstrap mean)"]

    # 6) plot
    x = np.arange(len(models))
    w = 0.2
    fig, axL = plt.subplots(figsize=(12, 6))
    colors = {
        "R² (bootstrap mean)":         "C0",
        "Coverage (bootstrap mean)":   "C1",
        "RMSE (bootstrap mean)":       "C2",
        "Efficiency (bootstrap mean)": "C3"
    }

    # left axis
    for i, m in enumerate(left_metrics):
        axL.bar(
            x + i*w,
            pivot_mean.loc[models, m],
            w,
            yerr=pivot_std.loc[models, m],
            capsize=6,
            ecolor='black',
            color=colors[m],
            label=m
        )
    axL.set_ylabel("R² / Coverage", fontsize=12, fontweight="bold")
    axL.set_ylim(0, 1.15)
    axL.set_xticks(x + w)
    axL.set_xticklabels(models, rotation=45, ha="right", fontsize=9)

    # right axis
    axR = axL.twinx()
    for j, m in enumerate(right_metrics):
        axR.bar(
            x + (len(left_metrics)+j)*w,
            pivot_mean.loc[models, m],
            w,
            yerr=pivot_std.loc[models, m],
            capsize=6,
            ecolor='black',
            color=colors[m],
            label=m
        )
    axR.set_ylabel("RMSE / Efficiency", fontsize=12, fontweight="bold")

    # legend
    hL, lL = axL.get_legend_handles_labels()
    hR, lR = axR.get_legend_handles_labels()
    axL.legend(
        hL + hR,
        lL + lR,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=4,
        prop={"size":10, "weight":"bold"}
    )

    plt.tight_layout(pad=2.0)
    plt.subplots_adjust(top=0.85)

    out_path = os.path.join(output_dir, "model_comparison_metrics_dual_axis.png")
    plt.savefig(out_path, dpi=600, bbox_inches="tight")
    plt.close(fig)

    logging.info(f"Dual axis metric plot saved to {out_path}")

def _sanitize_feature_name(name: str) -> str:
    """
    Replace any character that is not alphanumeric or underscore with underscore,
    collapse repeated underscores, and strip leading/trailing underscores.
    """
    # turn everything that isn't 0-9, A-Z, a-z or _ into _
    safe = re.sub(r'[^0-9A-Za-z_]', '_', name)
    # collapse multiple underscores
    safe = re.sub(r'__+', '_', safe)
    # strip leading/trailing underscores
    return safe.strip('_')



# -----------------------------------------------------------------------------
# 1) A custom transformer to drop highly‑correlated numeric cols after variance
# -----------------------------------------------------------------------------
class CorrelationFilter(BaseEstimator, TransformerMixin):
    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold
        self.to_keep_idx_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y=None):
        df = pd.DataFrame(X)
        corr = df.corr().abs()
        upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        drop = {j for j in range(upper.shape[1]) if (upper.iloc[:, j] > self.threshold).any()}
        keep = [i for i in range(X.shape[1]) if i not in drop]
        if not keep:
            raise exceptions.NotFittedError(
                f"No features remain after correlation filtering at threshold={self.threshold}"
            )
        self.to_keep_idx_ = np.array(keep, dtype=int)
        logging.info(f"[CorrelationFilter] keeping {len(keep)}/{X.shape[1]} features")
        return self

    def transform(self, X: np.ndarray):
        return X[:, self.to_keep_idx_]

# -----------------------------------------------------------------------------
# 2) The “full pipeline” helper: numeric→cat preprocessing + regressor
# -----------------------------------------------------------------------------
def create_full_pipeline(
    model,
    numeric_features: List[str],
    categorical_features: List[str],
    corr_threshold: float = 0.95,
    var_threshold: float  = 1e-6,
    pca_components: Optional[int] = None,
    normalize_samples: bool = False
) -> Pipeline:
    """
    Returns a sklearn Pipeline that:
     1) imputes numeric & categorical separately,
     2) drops low‐variance + highly‐correlated numeric cols,
     3) scales & optionally normalizes,
     4) one‐hot encodes cats,
     5) fits the final regressor.
    """
    # numeric sub‑pipeline
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("var", VarianceThreshold(var_threshold)),
        ("scaler", StandardScaler()),
        # optional row‑norm
    ] + ( [("norm", FunctionTransformer(lambda X: normalize(X, norm='l2')))]
          if normalize_samples else [] ))

    # categorical sub‑pipeline
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    preproc = ColumnTransformer([
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features),
    ], remainder="drop")

    steps = [("preproc", preproc)]
    if pca_components is not None:
        steps.append(("pca", PCA(n_components=pca_components)))
    steps.append(("regressor", model))
    return Pipeline(steps, memory=_memory)

# -----------------------------------------------------------------------------
# 3) An updated preprocess_data_steps for users still wanting X,y,fitted_params
# -----------------------------------------------------------------------------
def preprocess_data_steps(
    data: pd.DataFrame,
    target_col: Optional[str] = None,
    remove_corr: bool = True,
    corr_threshold: float = 0.95,
    remove_low_variance: bool = True,
    var_threshold: float = 1e-6,
    log_transform_target: bool = False,
    normalize_samples: bool = False,
    is_train: bool = True,
    fitted_params: Optional[Dict[str,Any]] = None,
    output_dir: Optional[str] = None,
    prefix: str = ""
) -> Tuple[pd.DataFrame, Optional[pd.Series], Dict[str,Any]]:
    """
    Split off y, then for train:
      • Impute missing X (mean for numeric, most_frequent for object).
      • Drop low‑variance & high‑corr numeric features.
      • Scale numeric, one‑hot encode categorical.
      • Optionally L₂‑normalize rows.
      • Log1p target if requested.
      • Return (X_proc, y_proc, fitted_params).
    For test: re‑apply fitted imputer/scaler/filters/encoders from fitted_params.
    """
    def _sanitize(cols):
        return [sub(r"[^0-9A-Za-z_]", "_", c) for c in cols]

    # Delegate all progress‐logging to the central log_progress() for consistency
    def _log(stage: str, X_df: pd.DataFrame, y_ser: Optional[pd.Series]):
        """
            Call the global log_progress() so that all stages use the same logger,
            timestamp format, and file.
            """
        if output_dir:
            log_progress(f"{prefix}{stage}", X_df, y_ser, output_dir, file_name=f"{prefix}data_progress.txt")

    # 1) Split off target
    if target_col and target_col in data.columns:
        X_raw = data.drop(columns=[target_col])
        y_raw = data[target_col]
        mask = y_raw.notna()
        X_raw, y_raw = X_raw.loc[mask], y_raw.loc[mask]
    else:
        X_raw, y_raw = data.copy(), None

    # log raw input
    _log("raw input", X_raw, y_raw)

    # identify numeric vs categorical
    num_feats = X_raw.select_dtypes(include="number").columns.tolist()
    cat_feats = X_raw.select_dtypes(exclude="number").columns.tolist()

    if is_train:
        # 2) Impute + variance + correlation + scale + normalize
        num_imp = SimpleImputer(strategy="mean")
        X_num = num_imp.fit_transform(X_raw[num_feats])
        _log(f"{prefix}after numeric imputer", pd.DataFrame(X_num), y_raw)

        if remove_low_variance:
            vt = VarianceThreshold(threshold=var_threshold)
            X_num = vt.fit_transform(X_num)
            _log("after VarianceThreshold", pd.DataFrame(X_num), y_raw)
        else:
            vt = None

        if remove_corr:
            cf = CorrelationFilter(threshold=corr_threshold)
            X_num = cf.fit_transform(X_num)
            _log("after CorrelationFilter", pd.DataFrame(X_num), y_raw)
        else:
            cf = None

        scaler = StandardScaler()
        X_num = scaler.fit_transform(X_num)
        _log("after StandardScaler", pd.DataFrame(X_num), y_raw)

        if normalize_samples:
            X_num = normalize(X_num, norm="l2")
            _log("after L2 normalize", pd.DataFrame(X_num), y_raw)

        # 3) Impute + encode categorical
        if cat_feats:
            cat_imp = SimpleImputer(strategy="most_frequent")
            X_cat_i = cat_imp.fit_transform(X_raw[cat_feats])
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            X_cat = ohe.fit_transform(X_cat_i)
            _log("after OneHotEncoder", pd.DataFrame(X_cat, columns=ohe.get_feature_names_out(cat_feats)), y_raw)
        else:
            X_cat = np.empty((len(X_raw), 0))
            cat_imp = None
            ohe = None

        # 4) assemble
        X_proc = np.hstack([X_num, X_cat])

        col_names = _sanitize(num_feats[:X_num.shape[1]] + (ohe.get_feature_names_out(cat_feats).tolist() if ohe else []))
        X_df = pd.DataFrame(X_proc, columns=col_names, index=X_raw.index)
        _log("after assemble", X_df, y_raw)

        # 5) target transform
        if y_raw is not None and log_transform_target:
            shift = max(0.0, -y_raw.min() + 1e-6)
            y_raw = np.log1p(y_raw + shift)
            _log("after log1p target", X_df, y_raw)

        # 6) final sanity check
        n_const = (X_df.nunique() > 1).sum()
        assert n_const > 0, "All features constant after preprocessing!"
        logging.info(f"[preprocess] final: {X_df.shape[1]} features, {n_const} non-constant")

        fitted = {
            "num_feats": num_feats,
            "cat_feats": cat_feats,
            "imputer_num": num_imp,
            "vt": vt,
            "corr_filt": cf,
            "scaler": scaler,
            "imputer_cat": cat_imp,
            "ohe": ohe,
            "cols": col_names,
            "normalize": normalize_samples
        }
        return X_df, y_raw, fitted

    else:
        # --- TEST: reapply and log each stage similarly ---
        assert fitted_params, "Must pass fitted_params for test preprocessing"
        X_num = fitted_params["imputer_num"].transform(X_raw[fitted_params["num_feats"]])
        _log("test after numeric imputer", pd.DataFrame(X_num), None)
        if fitted_params.get("vt"):
            X_num = fitted_params["vt"].transform(X_num)
            _log("test after VarianceThreshold", pd.DataFrame(X_num), None)
        if fitted_params.get("corr_filt"):
            X_num = fitted_params["corr_filt"].transform(X_num)
            _log("test after CorrelationFilter", pd.DataFrame(X_num), None)
        X_num = fitted_params["scaler"].transform(X_num)
        _log("test after StandardScaler", pd.DataFrame(X_num), None)
        if fitted_params["normalize"]:
            X_num = normalize(X_num, norm="l2")
            _log("test after L2 normalize", pd.DataFrame(X_num), None)

        if fitted_params["cat_feats"]:
            X_cat_i = fitted_params["imputer_cat"].transform(X_raw[fitted_params["cat_feats"]])
            X_cat = fitted_params["ohe"].transform(X_cat_i)
            _log("test after OneHotEncoder", pd.DataFrame(
                X_cat, columns=fitted_params["cols"][len(X_num[0]):]
            ), None)
        else:
            X_cat = np.empty((len(X_raw), 0))

        X_proc = np.hstack([X_num, X_cat])
        X_df = pd.DataFrame(X_proc, columns=fitted_params["cols"], index=X_raw.index)
        _log("test after assemble", X_df, None)

        y = y_raw
        if y is not None and log_transform_target:
            shift = max(0.0, -y.min() + 1e-6)
            y = np.log1p(y + shift)
            _log("test after log1p target", X_df, y)

        return X_df, y, fitted_params

def get_baseline_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test:  pd.DataFrame,
    y_test:  pd.Series,
    preprocess: bool = True,
    output_dir: str = None,
    model_name: str = "Baseline"
) -> Tuple[Dict[str, float], Dict[str, float], Pipeline]:
    """
    Fits the baseline pipeline, returns train/test metrics dicts AND the fitted model.
    """
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    cat_cols = X_train.select_dtypes(exclude="number").columns.tolist()

    if preprocess:
        preproc = ColumnTransformer([
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="mean")),
                ("scale",   StandardScaler())
            ]), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), cat_cols),
        ], remainder="drop")
        model = Pipeline([
            ("pre", preproc),
            ("reg", Ridge(alpha=1.0))
        ])
        X_tr_fit, X_te_fit = X_train, X_test
    else:
        imputer = SimpleImputer(strategy="mean")
        X_tr_fit = imputer.fit_transform(X_train[num_cols])
        X_te_fit = imputer.transform(X_test[num_cols])
        model = LinearRegression()

    # fit once
    model.fit(X_tr_fit, y_train)
    y_tr_pred = model.predict(X_tr_fit)
    y_te_pred = model.predict(X_te_fit)

    # compute point‐estimate metrics
    met_tr = {
        "MAE":        mean_absolute_error(y_train, y_tr_pred),
        "RMSE":       np.sqrt(mean_squared_error(y_train, y_tr_pred)),
        "R2":         r2_score(y_train, y_tr_pred),
        "Coverage":   np.nan,
        "Efficiency": np.nan
    }
    met_te = {
        "MAE":        mean_absolute_error(y_test, y_te_pred),
        "RMSE":       np.sqrt(mean_squared_error(y_test, y_te_pred)),
        "R2":         r2_score(y_test, y_te_pred),
        "Coverage":   np.nan,
        "Efficiency": np.nan
    }

    # conformal intervals (if enabled) …
    if DO_CONFORMAL:
        cm_tr = prediction_interval_plot(model, X_train, y_train, X_train, y_train, output_dir or ".", f"{model_name}_TRAIN")
        cm_te = prediction_interval_plot(model, X_train, y_train, X_test,  y_test,  output_dir or ".", model_name)
        met_tr["Coverage"], met_tr["Efficiency"] = cm_tr["Coverage"], cm_tr["Efficiency"]
        met_te["Coverage"], met_te["Efficiency"] = cm_te["Coverage"], cm_te["Efficiency"]

    # save scatter plot …
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        plot_actual_vs_predicted(y_train, y_tr_pred, y_test, y_te_pred, output_dir, model_name)

    return met_tr, met_te, model

# ---------------------
# PLOTTING FUNCTIONS
# ---------------------
def plot_correlation_heatmap(
    data: pd.DataFrame,
    output_dir: str,
    filename: str = "correlation_heatmap.png"
) -> None:
    """
    Plot a correlation heatmap for the numeric columns in `data`.
    """
    # Keep only numeric columns
    num_df = data.select_dtypes(include=[np.number])
    if num_df.shape[1] < 2:
        logging.warning("Not enough numeric columns to plot a heatmap.")
        return

    # Scale figure size to number of features (up to a point)
    n = num_df.shape[1]
    plt.figure(figsize=(min(12, n * 0.5 + 4), min(12, n * 0.5 + 4)))

    corr = num_df.corr()
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        linewidths=0.5,
        square=True,
        cbar_kws={"shrink": 0.8}
    )
    plt.tight_layout()

    path = os.path.join(output_dir, filename)
    try:
        plt.savefig(path, dpi=600)
        logging.info(f"Heatmap saved to {path}")
    except Exception as e:
        logging.error(f"Heatmap save error: {e}")
    finally:
        plt.close()

def advanced_pairplot(data: pd.DataFrame, hue_col: str, output_dir: str, filename: str = "advanced_pairplot.png") -> None:
    """
    Creates a pairplot that shows:
      - Scatter plots in the lower triangle.
      - Histograms with KDE on the diagonal.
      - Bold, colored correlation coefficients in the upper triangle with a white bounding box.
      - Hue-based grouping as specified.
    """

    # Work on a copy of the data and ensure the hue column is string type.
    data = data.copy()
    data[hue_col] = data[hue_col].astype(str)

    # Create the PairGrid.
    g = sns.PairGrid(data, hue=hue_col, diag_sharey=False)
    g.map_lower(sns.scatterplot)
    g.map_diag(sns.histplot, kde=True)

    # Function to annotate the upper triangle with correlation.
    def corrfunc(x, y, **kws):
        r = np.corrcoef(x, y)[0, 1]
        ax = plt.gca()
        ax.annotate(f"r = {r:.2f}",
                    xy=(0.5, 0.5),
                    xycoords=ax.transAxes,
                    ha="center", va="center",
                    fontsize=14, fontweight="bold", color="darkblue",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    g.map_upper(corrfunc)
    g.add_legend()

    # Save the figure.
    path = os.path.join(output_dir, filename)
    plt.savefig(path, bbox_inches="tight", dpi=600)
    plt.close()

def perform_eda(
    data: pd.DataFrame,
    output_dir: str,
    filename_prefix: str = "EDA",
    eda_features: Optional[list] = None,
    target_col: str = "target"
) -> None:
    """
    1) Saves data.describe()
    2) Plots a correlation heatmap on only eda_features (or all numeric)
    3) Draws a seaborn pairplot with hue on 'Substitution_Effect'
    """
    eda_dir = os.path.join(output_dir, "EDA")
    os.makedirs(eda_dir, exist_ok=True)

    # 1) Descriptive stats
    try:
        data.describe().to_csv(os.path.join(eda_dir, f"{filename_prefix}_stats.csv"))
        logging.info("Descriptive stats saved.")
    except Exception as e:
        logging.error(f"Descriptive stats error: {e}")

    # Decide which features to use
    if eda_features:
        missing = set(eda_features) - set(data.columns)
        if missing:
            logging.warning(f"Missing EDA features (dropped): {missing}")
        selected = [c for c in eda_features if c in data.columns]
    else:
        selected = [c for c in data.columns if c != target_col]

    # 2) Correlation heatmap (numeric only)
    numeric = [c for c in selected if pd.api.types.is_numeric_dtype(data[c])]
    if numeric:
        plot_correlation_heatmap(
            data[numeric],
            eda_dir,
            filename=f"{filename_prefix}_heatmap.png"
        )
    else:
        logging.warning("No numeric features for heatmap.")

    # 3) Pairplot
    # Limit number of features for readability
    if len(selected) > MAX_PAIRPLOT_FEATURES:
        logging.info(f"Limiting {len(selected)} features to {MAX_PAIRPLOT_FEATURES}")
        selected = selected[:MAX_PAIRPLOT_FEATURES]

    # Ensure target is included
    if target_col not in selected:
        selected.append(target_col)

    # Prepare vars _without_ the hue column
    hue_col = "Substitution_Effect"
    vars_ = [c for c in selected if c != hue_col]

    # Build plot_data
    plot_data = data[vars_].copy()
    if hue_col in data.columns:
        plot_data[hue_col] = data[hue_col].astype(str)

    # Sample if too many rows
    if len(plot_data) > MAX_PAIRPLOT_ROWS:
        plot_data = plot_data.sample(n=MAX_PAIRPLOT_ROWS, random_state=42)

    # Draw the pairplot
    try:
        if hue_col in plot_data.columns:
            g = sns.pairplot(
                plot_data,
                vars=vars_,
                hue=hue_col,
                diag_kind="kde",
                plot_kws={"alpha": 0.6},
                diag_kws={"shade": True},
                corner=False
            )
        else:
            g = sns.pairplot(
                plot_data,
                vars=vars_,
                diag_kind="kde",
                plot_kws={"alpha": 0.6},
                diag_kws={"shade": True},
                corner=False
            )
        g.fig.suptitle(f"{filename_prefix} Pairplot", y=1.02)
        out_path = os.path.join(eda_dir, f"{filename_prefix}_pairplot.png")
        g.savefig(out_path, dpi=600, bbox_inches="tight")
        plt.close(g.fig)
        logging.info(f"Pairplot saved to {out_path}")
    except Exception as e:
        logging.error(f"Pairplot error: {e}")

def plot_learning_curve(
        estimator: Any,
        X: pd.DataFrame,
        y: pd.Series,
        output_dir: str,
        model_name: str,
        cv: int = 5,
        scoring: str = "neg_mean_squared_error",
        y_transformer: Any = None
) -> None:
    """
    Plots a learning curve (Train RMSE vs. CV RMSE) on the same axes,
    using different colours and a common y-scale.
    """
    # Wrap in TransformedTargetRegressor if needed
    if y_transformer is not None:
        estimator_to_plot = TransformedTargetRegressor(
            regressor=estimator,
            transformer=y_transformer
        )
    else:
        estimator_to_plot = estimator

    # Compute learning curves
    train_sizes, train_scores, test_scores = learning_curve(
        estimator_to_plot,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 10)
    )

    # Convert to RMSE
    train_rmse = np.sqrt(-train_scores)
    test_rmse  = np.sqrt(-test_scores)

    tr_mean = train_rmse.mean(axis=1)
    tr_std = train_rmse.std(axis=1)
    te_mean = test_rmse.mean(axis=1)
    te_std = test_rmse.std(axis=1)

    # --- drop any sizes where we got NaNs (from failed folds) ---
    mask = ~np.isnan(tr_mean) & ~np.isnan(te_mean)
    train_sizes = train_sizes[mask]
    tr_mean = tr_mean[mask]
    tr_std = tr_std[mask]
    te_mean = te_mean[mask]
    te_std = te_std[mask]

    # Single-axis plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # Train curve (blue)
    ax.plot(train_sizes, tr_mean, 'o-', label='Train RMSE', color='blue')
    ax.fill_between(train_sizes,
                    tr_mean - tr_std,
                    tr_mean + tr_std,
                    alpha=0.2,
                    color='blue')

    # CV curve (orange)
    ax.plot(train_sizes, te_mean, 'o-', label='CV RMSE', color='orange')
    ax.fill_between(train_sizes,
                    te_mean - te_std,
                    te_mean + te_std,
                    alpha=0.2,
                    color='orange')

    # Labels, title, legend
    ax.set_xlabel('Number of Training Samples', fontsize=12, fontweight='bold')
    ax.set_ylabel('RMSE', fontsize=12, fontweight='bold')
    ax.set_title(f"Learning Curve: {model_name}", fontsize=14, fontweight='bold')
    ax.legend(loc='best')

    # Compute common y‑limits with a 5% margin
    all_lows  = np.concatenate([tr_mean - tr_std, te_mean - te_std])
    all_highs = np.concatenate([tr_mean + tr_std, te_mean + te_std])
    ymin = np.nanmin(all_lows) * 0.95
    ymax = np.nanmax(all_highs) * 1.05
    ax.set_ylim(ymin, ymax)

    # Save figure
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{model_name}_learning_curve.png")
    plt.tight_layout()
    plt.savefig(path, bbox_inches='tight', dpi=600)
    plt.close(fig)

    logging.info(f"Learning curve saved to {path}")

def plot_residuals(y_true: pd.Series, y_pred: np.ndarray, output_dir: str, model_name: str) -> None:
    res = y_true - y_pred
    plt.figure(figsize=(10, 6))
    sns.histplot(res, kde=True, bins=30, color="purple")
    plt.xlabel("Residuals")
    plt.ylabel("Frequency")
    plt.title(f"Residuals: {model_name}")
    path = os.path.join(output_dir, f"{model_name}_residuals.png")
    try:
        plt.savefig(path, bbox_inches="tight", dpi=600)
        logging.info(f"Residual plot saved to {path}")
    except Exception as e:
        logging.error(f"Residual plot error: {e}")
    finally:
        plt.close()


def calibration_plot(
        model,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        output_dir: str,
        model_name: str,
        n_bins: int = 10
) -> None:
    """
    Plots a calibration curve by binning predictions into `n_bins` and computing
    the average predicted vs. average true value in each bin. Also draws:
      - The ideal diagonal (gray dashed)
      - A linear regression fit (slope, intercept, R²)
      - A text box showing slope, intercept, and R²

    Parameters
    ----------
    model : Any
        Trained model with a .predict() method.
    X_test : pd.DataFrame
        Test features.
    y_test : pd.Series
        Test target values.
    output_dir : str
        Directory to save the plot.
    model_name : str
        Name of the model (for the plot title and filename).
    n_bins : int
        Number of bins to use for averaging predicted values.
    """
    y_pred = model.predict(X_test)

    # Bin the predictions into n_bins bins.
    bins = np.linspace(y_pred.min(), y_pred.max(), n_bins + 1)
    bin_indices = np.digitize(y_pred, bins) - 1  # 0-based bin index

    avg_pred, avg_true = [], []
    for i in range(n_bins):
        mask = (bin_indices == i)
        if np.any(mask):
            avg_pred.append(np.mean(y_pred[mask]))
            avg_true.append(np.mean(y_test[mask]))

    # Convert lists to numpy arrays.
    avg_pred = np.array(avg_pred)
    avg_true = np.array(avg_true)

    plt.figure(figsize=(8, 6))
    # Plot calibration points.
    plt.plot(avg_pred, avg_true, marker='o', linestyle='-', color="orange", label="Calibration")

    # Determine the range for the ideal diagonal.
    # If calibration data is empty, fall back to y_pred range.
    if avg_pred.size == 0 or avg_true.size == 0:
        min_val = y_pred.min()
        max_val = y_pred.max()
    else:
        min_val = min(avg_pred.min(), avg_true.min())
        max_val = max(avg_pred.max(), avg_true.max())

    # Plot the ideal diagonal.
    plt.plot([min_val, max_val], [min_val, max_val], linestyle='--', color="gray", label="Ideal")

    # Fit linear regression for calibration.

    if avg_pred.size > 0 and avg_true.size > 0:
        slope, intercept, r_value, p_value, std_err = linregress(avg_pred, avg_true)
        line_x = np.array([min_val, max_val])
        line_y = intercept + slope * line_x
        plt.plot(line_x, line_y, 'r--',
                 label=f"Fit: y={slope:.2f}x+{intercept:.2f}, R²={r_value ** 2:.2f}")

        # Annotate the regression parameters.
        text_str = (f"Slope = {slope:.2f}\n"
                    f"Intercept = {intercept:.2f}\n"
                    f"R² = {r_value ** 2:.2f}")
        plt.annotate(text_str,
                     xy=(0.05, 0.95),
                     xycoords='axes fraction',
                     ha='left',
                     va='top',
                     bbox=dict(boxstyle="round", fc="white", alpha=0.7))

    plt.xlabel("Predicted")
    plt.ylabel("Average True")
    plt.title(f"Calibration: {model_name}")
    plt.legend()

    path = os.path.join(output_dir, f"{model_name}_calibration.png")
    try:
        plt.savefig(path, bbox_inches="tight", dpi=600)
        logging.info(f"Calibration plot saved to {path}")
    except Exception as e:
        logging.error(f"Calibration plot error: {e}")
    finally:
        plt.close()

def sanitize_filename(name: str) -> str:
    safe = re.sub(r'[^0-9A-Za-z_]', '_', str(name))
    safe = re.sub(r'__+', '_', safe)
    return safe.strip('_')

def generate_shap_plots(
    model: Any,
    X_train: pd.DataFrame,
    output_dir: str,
    model_name: str
) -> None:
    """
    1) Unwrap pipeline.
    2) Transform X_train → numeric array + feature names.
    3) Compute SHAP on the full feature set (interventional, raw output).
    4) Summary plot (top-20) + dependence plots (top-5 by mean(|SHAP|)).
    """

    os.makedirs(output_dir, exist_ok=True)

    # 1) unwrap
    core = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    assert hasattr(core, "named_steps"), f"{model_name}: not a sklearn Pipeline"
    preproc = core.named_steps["preproc"]
    reg     = core.named_steps["regressor"]
    assert isinstance(preproc, ColumnTransformer), f"{model_name}: missing 'preproc'"
    assert reg is not None,                      f"{model_name}: missing 'regressor'"

    # 2) transform
    X_num = preproc.transform(X_train)
    raw_feat_names = preproc.get_feature_names_out()
    feat_names = [n.split("__", 1)[-1] for n in raw_feat_names]
    assert X_num.shape[1] == len(feat_names), (
        f"{model_name}: X has {X_num.shape[1]} cols but {len(feat_names)} feature names"
    )
    assert np.isfinite(X_num).all(), f"{model_name}: non-finite values in transformed data!"

    # 3) SHAP explainer—interventional + raw output
    explainer = shap.TreeExplainer(
        reg,
        feature_perturbation="interventional",
        model_output="raw"
    )
    shap_vals = explainer.shap_values(X_num, check_additivity=False)
    shap_arr  = np.array(shap_vals)
    assert shap_arr.shape == X_num.shape, (
        f"{model_name}: SHAP shape {shap_arr.shape} != data shape {X_num.shape}"
    )

    # 4a) summary plot
    shap.summary_plot(
        shap_arr,
        pd.DataFrame(X_num, columns=feat_names),
        show=False,
        max_display=min(20, X_num.shape[1])
    )
    out_summary = os.path.join(output_dir, f"{model_name}_shap_summary.png")
    plt.gcf().savefig(out_summary, bbox_inches="tight", dpi=600)
    plt.close()
    logging.info(f"{model_name}: SHAP summary saved → {out_summary}")

    # 4b) top-5 dependence plots
    mean_abs = np.mean(np.abs(shap_arr), axis=0)
    top5_idx = np.argsort(mean_abs)[-5:][::-1]
    for i in top5_idx:
        feat = feat_names[i]
        fig, ax = plt.subplots()
        shap.dependence_plot(
            feat,
            shap_arr,
            pd.DataFrame(X_num, columns=feat_names),
            ax=ax,
            show=False
        )
        safe = sanitize_filename(feat)
        out_dp = os.path.join(output_dir, f"{model_name}_shap_dependence_{safe}.png")
        fig.savefig(out_dp, bbox_inches="tight", dpi=600)
        plt.close(fig)
        logging.info(f"{model_name}: SHAP dependence for '{feat}' saved → {out_dp}")

def bayesian_hyperparam_tuning(
    model: Any,
    param_space: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_trials: int = 5
) -> Tuple[Dict[str, Any], Any]:
    if not param_space:
        logging.info("No hyperparameter space; skipping Bayesian tuning.")
        return {}, None

    # split once
    num_feats = X_train.select_dtypes(include="number").columns.tolist()
    cat_feats = X_train.select_dtypes(exclude="number").columns.tolist()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    def objective(trial):
        # 1) sample params
        params = {}
        for k, space in param_space.items():
            if isinstance(space, list):
                params[k] = trial.suggest_categorical(k, space)
            elif isinstance(space, tuple) and len(space) == 2:
                params[k] = trial.suggest_float(k, space[0], space[1])
            else:
                params[k] = space

        # 2) build estimator
        est = model.__class__(**params)

        # 3) wrap in your create_full_pipeline
        pipe = create_full_pipeline(
            model=est,
            numeric_features=num_feats,
            categorical_features=cat_feats,
            corr_threshold=0.95,
            var_threshold=1e-6,
            pca_components=None,         # no PCA at tuning stage
            normalize_samples=False
        )

        # 4) cross‑validate
        cv_results = cross_validate(
            pipe, X_train, y_train,
            cv = cv,
            scoring = ['neg_mean_squared_error', 'r2'],
            n_jobs = -1
        )
        mse_scores = -cv_results['test_neg_mean_squared_error']
        r2_scores = cv_results['test_r2']
        mean_mse = mse_scores.mean()
        mean_r2 = r2_scores.mean()
        # record them on the trial for later
        trial.set_user_attr('mean_test_mse', mean_mse)
        trial.set_user_attr('mean_test_r2', mean_r2)

        return mean_mse  # still minimize MSE

    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5)
    )
    study.optimize(objective, n_trials=n_trials)
    logging.info(f"Best params: {study.best_params}")
    return study.best_params, study

def build_stacking_model(
    base_models: List[Any],
    meta_model: Any = None
) -> StackingRegressor:
    """
    Builds a stacking regressor that:
      - Trains each base model with 5-fold OOF (out-of-fold) predictions for the meta-learner.
      - Passes through the original features to the meta-learner.
      - Uses an L2‑penalized Ridge meta-learner by default.

    Parameters
    ----------
    base_models : List[Any]
        A list of unfitted base estimators.
    meta_model : Any, optional
        A scikit‑learn regressor to use as the final estimator. If None,
        defaults to RidgeCV with L2 regularization.

    Returns
    -------
    StackingRegressor
        A fitted stacking regressor.
    """
    # Default to an L2‑regularized Ridge meta‑learner if none provided
    if meta_model is None:
        meta_model = RidgeCV(alphas=[0.1, 1.0, 10.0], store_cv_results=True)

    # Name base models model_0, model_1, etc.
    estimators = [(f"model_{i}", m) for i, m in enumerate(base_models)]

    stack = StackingRegressor(
        estimators=estimators,
        final_estimator=meta_model,
        cv=5,                # OOF predictions for meta-learner
        passthrough=True,    # give meta-learner the original features too
        n_jobs=-1
    )
    return stack

def interactive_scatter_plot(y_true: pd.Series, y_pred: np.ndarray, model_name: str, output_dir: str) -> None:
    df = pd.DataFrame({"Actual": y_true, "Predicted": y_pred})
    fig = px.scatter(df, x="Actual", y="Predicted", title=f"Interactive Actual vs Predicted: {model_name}",
                     trendline="ols")
    path = os.path.join(output_dir, f"{model_name}_interactive_actual_vs_predicted.html")
    fig.write_html(path)
    logging.info(f"Interactive plot saved to {path}")

def generate_html_report(aggregated_metrics_df: pd.DataFrame, output_dir: str,
                         report_filename: str = "report.html") -> None:
    html = "<html><head><title>Experiment Report</title></head><body>"
    html += "<h1>Aggregated Model Metrics</h1>"
    html += aggregated_metrics_df.to_html(index=False)
    html += "</body></html>"
    path = os.path.join(output_dir, report_filename)
    try:
        with open(path, "w") as f:
            f.write(html)
        logging.info(f"HTML report generated at {path}")
    except Exception as e:
        logging.error(f"Error generating HTML report: {e}")

def save_bayesian_tuning_results(model_output_dir: str, model_name: str, best_params: dict, bayes_study: any) -> None:
    """
    Saves the full Bayesian tuning results and the best hyperparameters to CSV files
    in the model's output folder.

    Two files are written:
      - <model_name>_bayesian_trials.csv: Details of all trials during optimization.
      - <model_name>_best_params.csv: The best hyperparameters found.

    Parameters:
        model_output_dir (str): Directory where the model’s output is saved.
        model_name (str): Name of the model (e.g., 'RandomForest').
        best_params (dict): The best hyperparameters found during tuning.
        bayes_study: The Optuna study object that contains the tuning trials.
    """
    if bayes_study is not None:
        bayes_trials_df = bayes_study.trials_dataframe()
        bayes_trials_df = bayes_study.trials_dataframe(
            attrs = ('number', 'value', 'params', 'user_attrs', 'intermediate_values'))
        bayes_trials_csv = os.path.join(model_output_dir, f"{model_name}_bayesian_trials.csv")
        bayes_trials_df.to_csv(bayes_trials_csv, index=False)
        logging.info(f"Bayesian trials saved to {bayes_trials_csv}")
    else:
        logging.warning(f"No Bayesian study object available for {model_name}.")

    best_params_csv = os.path.join(model_output_dir, f"{model_name}_best_params.csv")
    pd.DataFrame([best_params]).to_csv(best_params_csv, index=False)
    logging.info(f"Best hyperparameters saved to {best_params_csv}")

def save_experiment_metadata(metadata: Dict[str, Any], output_dir: str, filename: str = "metadata.json") -> None:
    path = os.path.join(output_dir, filename)
    try:
        with open(path, "w") as f:
            json.dump(metadata, f, indent=4)
        logging.info(f"Experiment metadata saved to {path}")
    except Exception as e:
        logging.error(f"Error saving metadata: {e}")

def run_unit_tests() -> None:
    try:
        test_str = "Test\nName"
        assert sanitize_filename(test_str) == "Test_Name"
        df = pd.DataFrame({"A": [1, 2, 3], "target": [4, 5, 6]})
        _ = load_data.__doc__
        X, y, _ = preprocess_data_steps(df, "target")
        assert X.shape[0] == df.shape[0]
        logging.info("All unit tests passed.")
    except AssertionError as e:
        logging.error(f"Unit test assertion failed: {e}")

def plot_outliers_iqr(y_true: pd.Series, y_pred: np.ndarray, output_dir: str, model_name: str) -> None:
    """
    Analyzes and plots outliers in the residuals using the IQR method.

    Outliers are defined as points with residuals below Q1 - 1.5 * IQR or above Q3 + 1.5 * IQR.
    This function creates a scatter plot of actual values vs residuals,
    marking normal points in blue and outliers in red with an "x" marker.
    It also adds horizontal lines for the lower and upper bounds.

    Parameters:
      y_true (pd.Series): Actual target values.
      y_pred (np.ndarray): Predicted target values.
      output_dir (str): Folder where the plot will be saved.
      model_name (str): A name that will be included in the plot title and filename.
    """

    # Compute residuals.
    residuals = y_true - y_pred

    # Compute Q1, Q3, and IQR of residuals.
    Q1 = np.percentile(residuals, 25)
    Q3 = np.percentile(residuals, 75)
    IQR = Q3 - Q1

    # Define robust bounds for outliers.
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Identify indices for normal points and outliers.
    outlier_mask = (residuals < lower_bound) | (residuals > upper_bound)
    normal_mask = ~outlier_mask

    # Create a scatter plot.
    plt.figure(figsize=(10, 6))

    # Plot normal residuals.
    plt.scatter(y_true[normal_mask], residuals[normal_mask],
                color="blue", alpha=0.6, label="Normal")

    # Plot outliers with an 'x' marker.
    if np.any(outlier_mask):
        plt.scatter(y_true[outlier_mask], residuals[outlier_mask],
                    color="red", marker="x", s=100, alpha=0.8, label="Outlier")

    # Draw reference horizontal lines.
    plt.axhline(y=0, color="gray", linestyle="--", linewidth=1, label="Zero line")
    plt.axhline(y=lower_bound, color="purple", linestyle="--", linewidth=1, label="Lower bound")
    plt.axhline(y=upper_bound, color="purple", linestyle="--", linewidth=1, label="Upper bound")

    plt.xlabel("Actual Values")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title(f"Outlier Analysis (IQR Method): {model_name}\nOutliers: {int(np.sum(outlier_mask))}")
    plt.legend()

    # Save the plot.
    os.makedirs(output_dir, exist_ok=True)
    plot_path = os.path.join(output_dir, f"{model_name}_outliers_iqr.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

def plot_williams_plot(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, output_dir: str, model_name: str):
    # if it's a TransformedTargetRegressor, dig out the real pipeline
    if isinstance(pipeline, TransformedTargetRegressor):
        pipeline = pipeline.regressor_

    preproc = pipeline.named_steps.get("preproc")
    if preproc is None:
        logging.info(f"Skipping Williams plot for {model_name}: no 'preproc' step.")
        return

    # 1) Build the design matrix _after_ preprocessing (num + cat)
    X_design = preproc.transform(X_train)

    # 2) Compute leverage via hat matrix H = X (X^T X)^{-1} X^T
    XTX_inv = np.linalg.pinv(X_design.T.dot(X_design))
    H = X_design.dot(XTX_inv).dot(X_design.T)
    leverage = np.diag(H)

    # 3) Residuals and standardized residuals
    #    — predict through the pipeline, not directly on the regressor
    y_pred = pipeline.predict(X_train)
    residuals = y_train.values - y_pred
    std_resid = residuals / residuals.std()

    # 4) Threshold for high leverage
    p = X_design.shape[1]
    n = X_design.shape[0]
    h_star = 3 * (p + 1) / n

    # 5) Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(leverage, std_resid, alpha=0.6, label="Points")
    mask = (leverage > h_star) | (np.abs(std_resid) > 3)
    if mask.any():
        plt.scatter(leverage[mask], std_resid[mask],
                    facecolors='none', edgecolors='red', s=80,
                    label="Outliers/High leverage")
    plt.axhline(3, ls='--', c='gray')
    plt.axhline(-3, ls='--', c='gray')
    plt.axvline(h_star, ls='--', c='gray', label=f"h* = {h_star:.3f}")
    plt.xlabel("Leverage")
    plt.ylabel("Standardized Residuals")
    plt.title(f"Williams Plot: {model_name}")
    plt.legend()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, f"{model_name}_williams_plot.png"),
                dpi=300, bbox_inches="tight")
    plt.close()

def plot_mahalanobis_distance(
    X_train: pd.DataFrame,
    output_dir: str,
    model_name: str
) -> None:
    """
    Computes the Mahalanobis distance for each training sample from the training data center
    (in the numeric feature space only) and plots a histogram.
    """
    # 1) keep only the numeric columns
    X_num = X_train.select_dtypes(include=np.number)
    if X_num.shape[1] == 0:
        logging.warning(f"No numeric features found in X_train; skipping Mahalanobis plot for {model_name}")
        return

    # 2) compute distances
    X = X_num.values
    mean_X = np.mean(X, axis=0)
    cov_X  = np.cov(X, rowvar=False)
    inv_cov_X = np.linalg.pinv(cov_X)

    distances = np.array([
        mahalanobis(row, mean_X, inv_cov_X)
        for row in X
    ])

    # 3) threshold at 95th percentile
    threshold = np.percentile(distances, 95)

    # 4) plot
    plt.figure(figsize=(8, 6))
    plt.hist(distances, bins=30, alpha=0.7, edgecolor="black")
    plt.axvline(threshold, color="red", linestyle="--",
                linewidth=2, label=f"95th percentile = {threshold:.2f}")
    plt.xlabel("Mahalanobis Distance")
    plt.ylabel("Frequency")
    plt.title(f"Mahalanobis Distance Distribution: {model_name}")
    plt.legend()

    # 5) save
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, f"{model_name}_mahalanobis_distance.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    logging.info(f"Mahalanobis plot saved to {out_path}")

def plot_top20_feature_importance_with_error(feature_importances: pd.DataFrame, output_dir: str,
                                             model_name: str) -> None:
    """
    Plots a horizontal bar chart of the top 20 features (sorted by mean importance) with error bars
    representing the standard deviation of the importance scores.

    Parameters
    ----------
    feature_importances : pd.DataFrame
         DataFrame with columns ["feature", "mean_importance", "std_importance"].
    output_dir : str
         Directory where the plot will be saved.
    model_name : str
         Name of the model, used in the title and output filename.
    """

    # Sort by mean importance descending and keep the top 20.
    df_top20 = feature_importances.sort_values(by="mean_importance", ascending=False).head(20)

    plt.figure(figsize=(10, 8))
    ax = plt.gca()
    ax.barh(df_top20["feature"], df_top20["mean_importance"], xerr=df_top20["std_importance"],
            color="teal", alpha=0.8, ecolor="black", capsize=4)
    ax.invert_yaxis()  # Highest importance on top.
    plt.xlabel("Feature Importance")
    plt.title(f"Top 20 Feature Importances: {model_name}")
    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{model_name}_feature_importance_top20.png")
    plt.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close()

def plot_train_test_jointplot(
    y_train: pd.Series,
    y_train_pred: np.ndarray,
    y_test: pd.Series,
    y_test_pred: np.ndarray,
    output_dir: str,
    model_name: str = "SomeModel"
) -> None:
    """
    Uses Seaborn's jointplot to display Actual vs. Predicted for both Train & Test sets in one figure.
    We reduce the figure size, position legend differently, etc.
    """

    # Combine train and test data into one DataFrame with a "Split" column.
    df_train = pd.DataFrame({"Actual": y_train, "Predicted": y_train_pred, "Split": "Train"})
    df_test = pd.DataFrame({"Actual": y_test, "Predicted": y_test_pred, "Split": "Test"})
    df = pd.concat([df_train, df_test], ignore_index=True)

    # Compute metrics
    train_r2 = r2_score(y_train, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_r2 = r2_score(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

    # Create a jointplot
    g = sns.jointplot(
        data=df, x="Actual", y="Predicted", hue="Split",
        palette={"Train": "blue", "Test": "red"},
        height=6,  # Make it a bit smaller than default 8
        marginal_ticks=True
    )

    # Increase compactness
    g.fig.subplots_adjust(top=0.9, right=0.9)

    # Add 45-degree reference line
    min_val = min(df["Actual"].min(), df["Predicted"].min())
    max_val = max(df["Actual"].max(), df["Predicted"].max())
    g.ax_joint.plot([min_val, max_val], [min_val, max_val], "k--", lw=1)

    # Add text box with Train and Test metrics
    textstr = (
        f"Train R² = {train_r2:.2f}, RMSE = {train_rmse:.2f}\n"
        f"Test  R² = {test_r2:.2f},  RMSE = {test_rmse:.2f}"
    )
    g.ax_joint.text(
        0.05, 0.95, textstr,
        transform=g.ax_joint.transAxes,
        fontsize=10, va='top', ha='left',
        bbox=dict(boxstyle="round", fc="white", alpha=0.8)
    )

    # Optionally, reposition legend
    handles, labels = g.ax_joint.get_legend_handles_labels()
    g.ax_joint.legend(
        handles, labels,
        loc="lower left",  # Or 'lower right', etc.
        bbox_to_anchor=(1.02, 1),  # push outside the plot
        borderaxespad=0
    )

    # Title
    g.fig.suptitle(f"Actual vs Predicted (Train & Test) - {model_name}", y=1.02)
    g.fig.tight_layout()

    # Save
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{model_name}_train_test_scatter.png")
    g.fig.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close(g.fig)
    logging.info(f"Joint scatter plot saved to: {save_path}")

def compute_extra_metrics(y_true: np.ndarray, y_pred: np.ndarray, X: pd.DataFrame) -> Dict[str, float]:
    n = len(y_true)
    p = X.shape[1]
    r2 = r2_score(y_true, y_pred)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if n > p + 1 else r2
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    rmsle = np.sqrt(np.mean((np.log1p(y_true) - np.log1p(y_pred)) ** 2))
    return {"AdjustedR2": adj_r2, "MAPE": mape, "RMSLE": rmsle}

def generate_prediction_intervals_csv(trained_model, X_train, y_train, X_test, y_test, output_dir, model_name,
                                      alphas=[0.32, 0.05, 0.01]):
    """
    Generates a CSV file for the test set that includes:
      - Actual target values.
      - Model predictions.
      - Lower and upper bounds for each provided significance level (alpha),
        computed with MAPIE's "plus" method (yielding unique intervals per sample).

    Parameters:
      trained_model: The trained model (or pipeline) with a .predict() method.
      X_train: Training features (used to fit Mapie).
      y_train: Training target values.
      X_test: Test set features.
      y_test: Test set target values.
      output_dir: Directory in which to save the CSV file.
      model_name: Name of the model (used in the file name).
      alphas: List of alpha values. Default is [0.32, 0.05, 0.01].

    Returns:
      The DataFrame with the prediction interval information.
    """

    logging.info(f"Generating prediction intervals CSV for {model_name} with alphas: {alphas}")

    # Use the "plus" method.
    mapie = MapieRegressor(
        estimator=trained_model,
        cv=5,
        method="plus",  # jackknife+ style
        agg_function="mean",
        conformity_score=LooseConformityScore()
    )
    mapie.fit(X_train, y_train)

    y_pred, _ = mapie.predict(X_test, alpha=alphas[0])
    data_dict = {
        "Actual": y_test.values,
        "Predicted": np.array(y_pred).ravel()
    }

    for alpha in alphas:
        n_samples = len(X_test)
        if alpha < 0.5:
            min_samples_required = 1 / alpha
        else:
            min_samples_required = 1 / (1 - alpha)

        if n_samples <= min_samples_required:
            logging.warning(
                f"Skipping alpha={alpha} for {model_name} because test set size ({n_samples}) is not > {min_samples_required:.1f}")
            continue

        _, y_pis = mapie.predict(X_test, alpha=alpha)
        y_pis = np.array(y_pis).reshape(n_samples, 2)
        data_dict[f"Lower_{alpha}"] = y_pis[:, 0]
        data_dict[f"Upper_{alpha}"] = y_pis[:, 1]

    df = pd.DataFrame(data_dict)
    # Order columns so that 'Actual' and 'Predicted' are first.
    cols = ["Actual", "Predicted"] + sorted([col for col in df.columns if col not in ["Actual", "Predicted"]])
    df = df[cols]

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, f"{model_name}_prediction_intervals.csv")
    df.to_csv(csv_path, index=False)
    logging.info(f"Prediction intervals CSV saved to {csv_path}")
    return df

def train_test_split_data(data: pd.DataFrame, target_col: str = "target",
                          test_size: float = 0.2, random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    X = data.drop(target_col, axis=1)
    y = data[target_col]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=random_state)
    # Assert non-empty splits.
    assert not X_tr.empty, "Training set features are empty."
    assert not X_te.empty, "Test set features are empty."
    assert not y_tr.empty, "Training set target is empty."
    assert not y_te.empty, "Test set target is empty."
    # Assert that the indices of the training and testing sets are disjoint.
    assert set(X_tr.index).isdisjoint(set(X_te.index)), "Data leakage detected: Train and Test sets overlap"
    # Assert that the indices of the training and testing sets are disjoint.
    logging.info(f"Split: Train {X_tr.shape}, Test {X_te.shape}")
    return X_tr, X_te, y_tr, y_te

def plot_model_comparison_metrics(
        agg_df: pd.DataFrame,
        output_path: str,
        metrics_to_plot: Optional[List[str]] = None
) -> None:
    """
    Plot a grouped bar chart for multiple metrics (and their Std as error bars)
    across different models, using test-set results in the aggregated metrics DataFrame.

    Parameters
    ----------
    agg_df : pd.DataFrame
        The aggregated metrics DataFrame with columns:
          ['Metric', 'Mean', 'Std', 'Model', 'Dataset'].
    output_path : str
        File path (including .png, .jpg, etc.) where the figure should be saved.
    metrics_to_plot : List[str], optional
        Which metrics you want to plot. If None, auto-detect all metrics in the Test dataset portion of agg_df.
    """

    # Filter to only look at test dataset results.
    df_test = agg_df[agg_df["Dataset"] == "Test"].copy()

    # If no metrics specified, auto-detect all metrics available.
    if metrics_to_plot is None:
        metrics_to_plot = sorted(df_test["Metric"].unique())

    # Filter the data.
    df_plot = df_test[df_test["Metric"].isin(metrics_to_plot)]
    if df_plot.empty:
        logging.warning("No data found for the specified metrics. Plot will be empty.")
        return

    # Pivot so that rows are metrics and columns are models.
    pivot_mean = df_plot.pivot(index="Metric", columns="Model", values="Mean")
    pivot_std = df_plot.pivot(index="Metric", columns="Model", values="Std")

    # Create the grouped bar plot.
    fig, ax = plt.subplots(figsize=(10, 6))
    pivot_mean.plot(kind="bar", yerr=pivot_std, ax=ax, capsize=4)

    ax.set_xlabel("Metric")
    ax.set_ylabel("Value")
    ax.set_title("Comparison of Multiple Metrics (Test Set)")
    ax.legend(title="Model")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(output_path, dpi=600)
    plt.close()
    logging.info(f"Multi-metric comparison plot saved to {output_path}")

def record_hyperparam_info(model_name: str, seed: int, param_grid: dict, best_params: dict) -> dict:
    """
    Record a dictionary that includes, for each hyperparameter, its search window
    (i.e. the list of values that were navigated) and the best value found during tuning.

    Parameters:
        model_name (str): The name of the model (e.g. 'RandomForest').
        seed (int): The random seed used in the current run.
        param_grid (dict): The hyperparameter search space.
        best_params (dict): The best hyperparameters found during tuning.

    Returns:
        dict: A dictionary with keys such as:
              {"n_estimators_search_range": "[50, 100, 200]",
               "best_n_estimators": 100, ... }.
    """
    result = {"Model": model_name, "Seed": seed}
    for param, value_range in param_grid.items():
        # Save the search window as a string.
        result[param + "_search_range"] = str(value_range)
        # Check for a pipeline prefix if applicable.
        if "regressor__" + param in best_params:
            best_value = best_params["regressor__" + param]
        elif param in best_params:
            best_value = best_params[param]
        else:
            best_value = None
        result["best_" + param] = best_value
    return result

def record_and_aggregate_hyperparams(model_name: str, seed: int, param_grid: dict, best_params: dict,
                                     aggregated_best_params: list) -> None:
    """
    Records the hyperparameter tuning results for a given model and seed and
    appends this information to the aggregated hyperparameters list.

    This function should be called in your main loop immediately after you obtain
    best_params from your Bayesian tuning, and you must ensure you do not reset best_params afterward.

    Parameters:
        model_name (str): The name of the model (e.g. 'RandomForest').
        seed (int): The random seed used in the current run.
        param_grid (dict): The search space that was used in tuning.
        best_params (dict): The best hyperparameters found.
        aggregated_best_params (list): A list to which the hyperparameter info dictionaries are appended.
    """
    hp_info = record_hyperparam_info(model_name, seed, param_grid, best_params)
    aggregated_best_params.append(hp_info)
    logging.info(f"Recorded hyperparameters for {model_name} (seed {seed}): {hp_info}")

def convert_value_from_csv(val):
    if pd.isna(val) or val == "None":
        return None
    try:
        # Attempt to convert to float first.
        num = float(val)
        # If the number is integral (e.g., 4.0), return it as an int.
        if num.is_integer():
            return int(num)
        else:
            return num
    except Exception:
        # If conversion to float fails, return the original value.
        return val

def plot_actual_vs_predicted(
        y_train: pd.Series,
        y_train_pred: np.ndarray,
        y_test: pd.Series,
        y_test_pred: np.ndarray,
        output_dir: str,
        model_name: str,
        add_kde: bool = True
) -> None:
    """
    Plots Actual vs. Predicted for Train (blue) and Test (red) sets using a Seaborn JointGrid.
    Includes marginal histograms (with optional KDE curves) for the distributions.
    Places the legend in the upper-left corner (below the top histogram) to avoid overlap.

    Also prints the size (number of samples) of the training and test sets to the console
    and displays those sizes on the plot.

    Parameters
    ----------
    y_train : pd.Series
        Actual training-set target values.
    y_train_pred : np.ndarray
        Predicted values for the training set.
    y_test : pd.Series
        Actual test-set target values.
    y_test_pred : np.ndarray
        Predicted values for the test set.
    output_dir : str
        Directory where the plot will be saved.
    model_name : str
        Used in the plot title and output filename.
    add_kde : bool, optional
        If True, adds a KDE curve over the histograms; otherwise just histograms.
    """

    # 1. Prepare a combined DataFrame for train & test.
    df_train = pd.DataFrame({"Actual": y_train, "Predicted": y_train_pred, "Split": "Train"})
    df_test = pd.DataFrame({"Actual": y_test, "Predicted": y_test_pred, "Split": "Test"})
    df = pd.concat([df_train, df_test], ignore_index=True)

    # 2. Compute R² and RMSE for both sets (for the text box).
    train_r2 = r2_score(y_train, y_train_pred)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    test_r2 = r2_score(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))

    # Compute the sizes of training and test sets.
    train_size = len(y_train)
    test_size = len(y_test)

    # Print the sizes to the console.
    logging.info(f"Training set size: {train_size}, Test set size: {test_size}")

    # Prepare the metrics text, including the sizes.
    metrics_text = (
        f"Train R² = {train_r2:.2f}, RMSE = {train_rmse:.2f}\n"
        f"Test  R² = {test_r2:.2f},  RMSE = {test_rmse:.2f}\n"
        f"Train Size: {train_size}, Test Size: {test_size}"
    )

    # 3. Determine the axis limits for a 45° line.
    min_val = min(df["Actual"].min(), df["Predicted"].min())
    max_val = max(df["Actual"].max(), df["Predicted"].max())

    # 4. Create a JointGrid.
    g = sns.JointGrid(data=df, x="Actual", y="Predicted", height=6)

    # --- Main scatter plot (center) ---
    sns.scatterplot(
        data=df,
        x="Actual",
        y="Predicted",
        hue="Split",
        palette={"Train": "blue", "Test": "red"},
        ax=g.ax_joint,
        alpha=0.7
    )

    # --- Marginal histograms (or hist+KDE) on top and right ---
    sns.histplot(
        data=df[df["Split"] == "Train"],
        x="Actual",
        color="blue",
        alpha=0.3,
        kde=add_kde,
        stat="density",
        edgecolor=None,
        bins=25,
        ax=g.ax_marg_x
    )
    sns.histplot(
        data=df[df["Split"] == "Test"],
        x="Actual",
        color="red",
        alpha=0.3,
        kde=add_kde,
        stat="density",
        edgecolor=None,
        bins=25,
        ax=g.ax_marg_x
    )
    sns.histplot(
        data=df[df["Split"] == "Train"],
        y="Predicted",
        color="blue",
        alpha=0.3,
        kde=add_kde,
        stat="density",
        edgecolor=None,
        bins=25,
        ax=g.ax_marg_y
    )
    sns.histplot(
        data=df[df["Split"] == "Test"],
        y="Predicted",
        color="red",
        alpha=0.3,
        kde=add_kde,
        stat="density",
        edgecolor=None,
        bins=25,
        ax=g.ax_marg_y
    )

    # 5. Force same x-y range so the 45° line is truly diagonal.
    g.ax_joint.set_xlim(min_val, max_val)
    g.ax_joint.set_ylim(min_val, max_val)

    # Draw the 45° reference line
    g.ax_joint.plot(
        [min_val, max_val],
        [min_val, max_val],
        'k--',
        lw=1
    )

    # 6. Add the text box for metrics in bottom-right corner of the joint axis.
    g.ax_joint.text(
        0.97, 0.03,
        metrics_text,
        transform=g.ax_joint.transAxes,
        fontsize=10,
        va='bottom',
        ha='right',
        bbox=dict(boxstyle="round", fc="white", alpha=0.8)
    )

    # 7. Extract legend handles/labels and place the legend in the top-left (below the top histogram).
    handles, labels = g.ax_joint.get_legend_handles_labels()
    # Sometimes the first entry is for the scatter background; remove if blank:
    if len(handles) > 2 and labels[0] == '':
        handles = handles[1:]
        labels = labels[1:]

    # Place the legend in the upper-left corner, just below the x histogram area.
    g.ax_joint.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.98),  # Adjust as needed to move it closer/farther
        borderaxespad=0,
        frameon=True
    )

    # 8. Title and layout adjustments.
    g.fig.suptitle(f"Actual vs Predicted - {model_name}", y=1.02, fontsize=12)
    # Increase space at the top so the title & legend don't overlap.
    g.fig.subplots_adjust(top=0.90, right=0.88)

    # 9. Save the figure.
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{model_name}_actual_vs_predicted.png")
    g.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close(g.fig)
    logging.info(f"Plot saved to: {save_path}")

def get_default_hyperparameters(model_name: str, output_dir: str) -> dict:
    """
    Load the CSV of previously saved best hyperparameters for `model_name`
    from within `output_dir`.
    """
    csv_path = os.path.join(output_dir, "aggregated_best_hyperparameters.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        df_model = df[df["Model"] == model_name]
        if not df_model.empty:
            row = df_model.iloc[0].to_dict()
            valid_params = {}
            for key, value in row.items():
                # Process only keys that start with "best_"
                if key.startswith("best_"):
                    param_name = key[len("best_"):]
                    valid_params[param_name] = convert_value_from_csv(value)
            logging.info(f"Loaded saved hyperparameters for {model_name}: {valid_params}")
            # If we expect to use saved hyperparameters, ensure they are not empty.
            if USE_SAVED_HYPERPARAMS:
                assert valid_params, f"Expected saved hyperparameters for {model_name} but none found in CSV."
            return valid_params
    logging.info(f"No saved hyperparameters found for {model_name}.")
    return {}

def build_pipeline_with_hyperparameters(
    model: Any,
    model_name: str,
    X_train: Any,
    y_train: Any,
    tuned_params: Optional[Dict[str, Any]] = None,
    numeric_features: Optional[List[str]] = None,
    categorical_features: Optional[List[str]] = None,
    log_transform_target: bool = False,
    yeo_transform: bool = False,
    output_dir: Optional[str] = None,
    **full_pipe_kwargs: Any
) -> Union[Pipeline, TransformedTargetRegressor]:
    """
    Builds and fits the full sklearn Pipeline or TransformedTargetRegressor,
    applying only valid hyperparameters from tuned_params.
    """
    # 1) Construct the base pipeline
    pipeline = create_full_pipeline(
        model=model,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        **full_pipe_kwargs
    )

    # 2) Apply tuned parameters, filtering out invalid ones
    if tuned_params:
        reg = pipeline.named_steps.get("regressor")
        if reg is not None:
            valid_keys = set(reg.get_params().keys())
            # filter
            to_set = {}
            invalid = []
            for k, v in tuned_params.items():
                if k in valid_keys:
                    to_set[k] = v
                else:
                    invalid.append(k)
            if invalid:
                logging.warning(f"Ignoring invalid tuned params for {model_name}: {invalid}")
            if to_set:
                pipeline.set_params(**{f"regressor__{k}": v for k, v in to_set.items()})
                logging.info(f"{model_name}: applied tuned params: {to_set}")
        else:
            logging.warning(f"No 'regressor' step found in pipeline for {model_name}")

    # 3) Wrap with target transformer if requested
    if log_transform_target:
        transformer = FunctionTransformer(np.log1p, inverse_func=np.expm1)
        pipeline = TransformedTargetRegressor(regressor=pipeline, transformer=transformer)
    elif yeo_transform:
        pt = PowerTransformer(method="yeo-johnson", standardize=True)
        pipeline = TransformedTargetRegressor(regressor=pipeline, transformer=pt)

    # 4) Fit once on training data
    pipeline.fit(X_train, y_train)

    # 5) Log post-preprocessing data if desired
    if output_dir:
        core = pipeline.regressor_ if isinstance(pipeline, TransformedTargetRegressor) else pipeline
        X_proc = core.named_steps["preproc"].transform(X_train)
        df_proc = pd.DataFrame(X_proc, index=X_train.index)
        log_progress(f"{model_name}: after full preprocessing", df_proc, y_train, output_dir)

    return pipeline

def sanitize_col(name: str) -> str:
    # only allow letters, digits and underscore
    return re.sub(r'[^0-9A-Za-z_]', '_', str(name))

def bootstrap_predictions(
    model_factory: Callable[[int], Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    n_bootstrap: int = 100,
    random_state: int = 42,
) -> np.ndarray:
    """
    For each bootstrap sample of the TRAIN set, fit the pipeline and record
    its predictions on the FIXED test set.  Returns an array of shape
    (n_bootstrap, n_test).
    """
    all_preds = []
    for i in range(n_bootstrap):
        # resample train
        Xb = X_train.sample(frac=1.0, replace=True, random_state=random_state + i)
        yb = y_train.loc[Xb.index]

        # rebuild & fit pipeline exactly as in main()
        mdl = model_factory(seed=42)
        pipe = create_full_pipeline(
            model=mdl,
            numeric_features=X_train.select_dtypes(include=np.number).columns.tolist(),
            categorical_features=X_train.select_dtypes(exclude=np.number).columns.tolist(),
            corr_threshold=0.95,
            var_threshold=1e-6,
            pca_components=PCA_COMPONENTS if DO_PCA else None,
            normalize_samples=NORMALIZE_SAMPLES
        )
        pipe.fit(Xb, yb)

        # predict on fixed X_test
        preds = pipe.predict(X_test)
        all_preds.append(preds)

    return np.vstack(all_preds)      # shape = (n_bootstrap, n_test)

class LooseConformityScore(AbsoluteConformityScore):
    eps = 1e-3
    def check_consistency(self, y, y_pred, conformity_scores, **kwargs):
        return

def bootstrap_test_performance(
    model_factory: Callable[[int], Any],
    param_grid: Dict[str, list],  # <- re-added
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    n_bootstrap: int = 100,
    random_state: int = 42,
    model_name: str = "",  # <- re-added
    return_preds: bool = False,
    pca_components: Optional[int] = None,
    normalize_samples: bool = False,
) -> Union[Dict[str, np.ndarray], Tuple[Dict[str, np.ndarray], np.ndarray]]:
    """
    …same docstring, but param_grid removed…
    """
    r2_scores, rmse_scores = [], []
    cov_scores, eff_scores = [], []
    preds_list = []

    num_feats = X_train.select_dtypes(include=np.number).columns.tolist()
    cat_feats = X_train.select_dtypes(exclude=np.number).columns.tolist()

    for i in range(n_bootstrap):
        # 1) bootstrap sample
        Xb = X_train.sample(frac=1, replace=True, random_state=random_state + i)
        yb = y_train.loc[Xb.index]

        # 2) build or clone pipeline
        base = model_factory(seed=i)                            # ← use i, not 0
        if isinstance(base, (Pipeline, TransformedTargetRegressor)):
            pipe = clone(base)
        else:
            pipe = create_full_pipeline(
                model=base,
                numeric_features=num_feats,
                categorical_features=cat_feats,
                corr_threshold=0.95,
                var_threshold=1e-6,
                pca_components=pca_components,
                normalize_samples=normalize_samples,
            )

        # 3) fit & evaluate
        pipe.fit(Xb, yb)
        y_pred = pipe.predict(X_test)
        r2_scores.append(r2_score(y_test, y_pred))
        rmse_scores.append(np.sqrt(mean_squared_error(y_test, y_pred)))
        if return_preds:
            preds_list.append(y_pred)

        # 4) conformal intervals
        if not DO_BAYESIAN_TUNING:
            mapie = MapieRegressor(
                estimator=pipe,
                cv=5,
                method="plus",
                agg_function="mean",
                conformity_score=LooseConformityScore()
            )
            mapie.fit(Xb, yb)
            _, pis = mapie.predict(X_test, alpha=0.32)
            pis = pis.reshape(len(y_pred), 2)
            cov_scores.append(((y_test.values >= pis[:, 0]) & (y_test.values <= pis[:, 1])).mean())
            eff_scores.append((pis[:, 1] - pis[:, 0]).mean())
        else:
            # just pad with NaN so lengths stay consistent
            cov_scores.append(np.nan)
            eff_scores.append(np.nan)
    results = {
        "R2":        np.array(r2_scores),
        "RMSE":      np.array(rmse_scores),
        "Coverage":  np.array(cov_scores),
        "Efficiency":np.array(eff_scores),
    }

    if return_preds:
        return results, np.vstack(preds_list)
    return results

def plot_bootstrap_cloud(
    y_true: pd.Series,
    all_preds: np.ndarray,
    output_path: str,
    point_alpha: float = 0.03
) -> None:
    """
    all_preds: shape (n_bootstrap, n_test)
    Plots each bootstrap prediction (y_pred) against its true value (y_true)
    so you get a “cloud” showing spread.
    """
    n_boot, n_test = all_preds.shape

    # repeat each true value n_boot times
    xs = np.repeat(y_true.values, n_boot)
    ys = all_preds.flatten()

    plt.figure(figsize=(8, 8))
    plt.scatter(xs, ys,
                s=10,
                alpha=point_alpha,
                color="tab:blue",
                label=f"{n_boot} bootstraps")
    mn = min(xs.min(), ys.min())
    mx = max(xs.max(), ys.max())
    plt.plot([mn, mx], [mn, mx], 'k--', lw=1)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Bootstrap prediction cloud")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def plot_coverage_curve(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str,
    model_name: str,
    alphas: Optional[List[float]] = None
) -> None:
    """
    Interval calibration curve: miscoverage vs. alpha,
    with the ideal diagonal miscoverage = alpha overlaid.
    """

    # default sweep if not provided
    if alphas is None:
        alphas = list(np.arange(0.0, 1.0001, 0.05))

    # fit MAPIE once
    mapie = MapieRegressor(
        estimator=model,
        cv=5,
        method="plus",  # jackknife+ style
        agg_function="mean",
        conformity_score=LooseConformityScore()
    )
    mapie.fit(X_train, y_train)

    coverages = []
    for alpha in alphas:
        try:
            _, pis = mapie.predict(X_test, alpha=alpha)
            lows, highs = pis[:, 0], pis[:, 1]
            cov = np.mean((y_test.values >= lows) & (y_test.values <= highs))
        except Exception:
            cov = np.nan
        coverages.append(cov)

    miscoverage = [1 - c if not np.isnan(c) else np.nan for c in coverages]

    # plot miscoverage vs alpha
    plt.figure(figsize=(8, 6))
    plt.plot(alphas, miscoverage, marker='o', linestyle='-', label='Observed')
    # ideal diagonal
    plt.plot(alphas, alphas, 'k--', label='Ideal (miscoverage = α)')
    plt.xlabel("Significance Level (α)")
    plt.ylabel("Miscoverage (1 – coverage)")
    plt.title(f"Coverage Curve: {model_name}")
    plt.legend(loc="upper left")
    plt.grid(True)

    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, f"{model_name}_coverage_curve.png")
    plt.tight_layout()
    plt.savefig(out, dpi=600)
    plt.close()
    logging.info(f"Coverage curve saved to {out}")

def plot_top20_importance_and_corr_heatmap(
    core_pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_folder: str,
    model_name: str,
    top_k: int = 20
) -> None:
    """
    Extracts feature importances from core_pipeline, plots a top-K bar chart,
    then computes and saves a high-resolution correlation heatmap of those top features.

    Handles both pipelines with PCA and without.
    """

    # Unwrap pipeline or TransformedTargetRegressor
    pipe = core_pipeline.regressor_ if hasattr(core_pipeline, 'regressor_') else core_pipeline
    steps = pipe.named_steps
    regressor = steps.get('regressor')
    preproc = steps.get('preproc')
    pca = steps.get('pca', None)

    # Check for feature importances
    if not hasattr(regressor, 'feature_importances_'):
        logging.warning(f"{model_name}: no feature_importances_ on regressor; skipping plots.")
        return

    importances = regressor.feature_importances_

    # Determine feature names and processed data
    if pca is not None:
        # PCA was applied: features are principal components
        n_comp = pca.n_components_
        feat_names = [f"PC{i+1}" for i in range(n_comp)]
        # Get preprocessed numeric matrix before PCA
        X_pre = preproc.transform(X_train)
        # Project to PCA space
        X_proc = pca.transform(X_pre)
    else:
        # No PCA: use preprocessor feature names
        feat_names = preproc.get_feature_names_out()
        X_proc = preproc.transform(X_train)

    # Determine feature names and processed data

    if pca is not None:
        # for PCA we keep PC1..PCn naming
        n_comp = pca.n_components_
        clean_names = [f"PC{i + 1}" for i in range(n_comp)]
        X_pre = preproc.transform(X_train)
        X_proc = pca.transform(X_pre)
    else:
        # get the sklearn names, then strip off num__/cat__ prefixes
        raw_names = preproc.get_feature_names_out()
        X_proc = preproc.transform(X_train)
        clean_names = [nm.split("__", 1)[-1] for nm in raw_names]

    assert len(clean_names) == len(importances), (f"{model_name}: mismatch between {len(clean_names)} names and {len(importances)} importances")
    # Build DataFrame of importances and select top-K
    df_imp = pd.DataFrame({'feature': clean_names, 'importance': importances})
    df_topk = df_imp.sort_values('importance', ascending=False).head(top_k)

    # 1) Top-K importance barplot
    plt.figure(figsize=(8, 6))
    sns.barplot(
        x='importance', y='feature', data=df_topk,
        orient='h', color='teal', edgecolor='black'
    )
    plt.title(f"{model_name} Top-{top_k} Feature Importances")
    plt.tight_layout()
    out_bar = os.path.join(model_folder, f"{model_name}_feature_importance_top{top_k}.png")
    plt.savefig(out_bar, dpi=600, bbox_inches='tight')
    plt.close()
    logging.info(f"{model_name}: Top-{top_k} importances saved -> {out_bar}")

    # Build DataFrame for correlation
    df_proc = pd.DataFrame(X_proc, columns=clean_names)

    # *** use the series’ .name attribute rather than literal "target" ***
    target_col = y_train.name or "target"
    df_proc[target_col] = y_train.values

    # Now build your heatmap on the top-K features + actual target name
    top_feats = df_topk['feature'].tolist()
    heat_feats = top_feats + [target_col]
    corr_mat = df_proc[heat_feats].corr()

    plt.figure(figsize=(12, 10), dpi=600)
    sns.heatmap(
        corr_mat, annot=True, fmt='.2f', cmap='coolwarm',
        square=True, linewidths=0.5, cbar_kws={'shrink': 0.8}
    )
    plt.title(f"{model_name} Top-{top_k} Feature Correlation (incl. {target_col})",
              fontsize=16, fontweight='bold')
    plt.tight_layout()

    out_hm = os.path.join(model_folder, f"{model_name}_top{top_k}_corr_heatmap.png")
    plt.savefig(out_hm, dpi=600, bbox_inches='tight')
    plt.close()
    logging.info(f"{model_name}: Top-{top_k} correlation heatmap saved → {out_hm}")


# ---------------------
# MAIN FUNCTION
# ---------------------
def main() -> None:
    """
    Main function for the complete Regression Modeling Pipeline.
    Loads configuration and data, performs EDA, splits data, and then for each seed:
      - Builds a baseline model using raw data.
      - Preprocesses data using training-only transformation and applies it to test data.
      - Trains and evaluates models (with hyperparameter tuning and diagnostics as enabled).
      - Aggregates metrics, saves outputs, generates a report, and runs unit tests.
    """
    # now all your code that refers to OUTPUT_DIR will write into the new, timestamped folder
    global PCA_COMPONENTS, DO_PCA, NORMALIZE_SAMPLES, DO_EDA, DO_CONFORMAL, DO_SHAP, DO_LEARNING_CURVE, DO_OUTLIER_ANALYSIS, DO_RESIDUALS_PLOTS, DO_PRED_VS_ACTUAL, DO_BAYESIAN_TUNING, USE_SAVED_HYPERPARAMS, DO_REPORT, DO_UNIT_TESTS, DO_STACKING, N_REPEATS, OUTPUT_DIR

    # --- Parse args and optional JSON overrides ---
    parser = argparse.ArgumentParser(description="Regression Modeling Pipeline with Looped Algorithms")
    parser.add_argument("--data_file", type=str, required=True, help="CSV data file path")
    parser.add_argument("--target", type=str, default="target", help="Target column name")
    parser.add_argument("--output_dir",type = str,default = None,help = "If set, reuse this existing output folder instead of creating a new timestamped one")
    parser.add_argument("--n_repeats", type=int, default=N_REPEATS, help="…")
    parser.add_argument("--config", type=str, help="Path to configuration JSON file", default=None)
    # ─────────────── Hyperparameter flags ───────────────
    parser.add_argument("--bayesian_tuning",action = "store_true",dest = "do_bayesian_tuning",help = "Enable Bayesian (Optuna) hyperparameter tuning")
    parser.add_argument("--no_bayesian_tuning",action = "store_false",dest = "do_bayesian_tuning",help = "Disable Bayesian hyperparameter tuning")
    parser.set_defaults(do_bayesian_tuning=DO_BAYESIAN_TUNING)
    parser.set_defaults(use_saved_hyperparams=USE_SAVED_HYPERPARAMS)
    # choose hyperparameter strategy via a single flag
    parser.add_argument(
        "--tuning",
        choices=["defaults", "bayes", "reuse"],
        default="defaults",
        help="Which hyperparam strategy to use: "
             "defaults = built‑in defaults only; "
             "bayes = Optuna Bayesian tuning; "
             "reuse = load saved params"
    )
    # EDA
    parser.add_argument(
        "--eda",
        action="store_true",
        dest="do_eda",
        help="Enable exploratory data analysis (EDA)"
    )
    parser.add_argument(
        "--no_eda",
        action="store_false",
        dest="do_eda",
        help="Disable exploratory data analysis (EDA)"
    )
    parser.set_defaults(do_eda=DO_EDA)

    # Conformal
    parser.add_argument(
        "--conformal",
        action="store_true",
        dest="do_conformal",
        help="Enable conformal prediction diagnostics"
    )
    parser.add_argument(
        "--no_conformal",
        action="store_false",
        dest="do_conformal",
        help="Disable conformal prediction diagnostics"
    )
    parser.set_defaults(do_conformal=DO_CONFORMAL)

    # SHAP
    parser.add_argument(
        "--shap",
        action="store_true",
        dest="do_shap",
        help="Generate SHAP plots"
    )
    parser.add_argument(
        "--no_shap",
        action="store_false",
        dest="do_shap",
        help="Skip SHAP plotting"
    )
    parser.set_defaults(do_shap=DO_SHAP)

    # Learning curves
    parser.add_argument(
        "--learning_curve",
        action="store_true",
        dest="do_learning_curve",
        help="Plot learning curves"
    )
    parser.add_argument(
        "--no_learning_curve",
        action="store_false",
        dest="do_learning_curve",
        help="Skip learning curve plotting"
    )
    parser.set_defaults(do_learning_curve=DO_LEARNING_CURVE)

    # Outlier analysis
    parser.add_argument(
        "--outliers",
        action="store_true",
        dest="do_outlier_analysis",
        help="Enable IQR‑based outlier analysis"
    )
    parser.add_argument(
        "--no_outliers",
        action="store_false",
        dest="do_outlier_analysis",
        help="Disable outlier analysis"
    )
    parser.set_defaults(do_outlier_analysis=DO_OUTLIER_ANALYSIS)

    # Residuals
    parser.add_argument(
        "--residuals",
        action="store_true",
        dest="do_residuals_plots",
        help="Plot residual histograms"
    )
    parser.add_argument(
        "--no_residuals",
        action="store_false",
        dest="do_residuals_plots",
        help="Skip residual plots"
    )
    parser.set_defaults(do_residuals_plots=DO_RESIDUALS_PLOTS)

    # Actual vs. Predicted
    parser.add_argument(
        "--pred_vs_actual",
        action="store_true",
        dest="do_pred_vs_actual",
        help="Plot actual vs. predicted scatter"
    )
    parser.add_argument(
        "--no_pred_vs_actual",
        action="store_false",
        dest="do_pred_vs_actual",
        help="Skip actual vs. predicted plotting"
    )
    parser.set_defaults(do_pred_vs_actual=DO_PRED_VS_ACTUAL)

    # Report generation
    parser.add_argument(
        "--report",
        action="store_true",
        dest="do_report",
        help="Generate HTML report"
    )
    parser.add_argument(
        "--no_report",
        action="store_false",
        dest="do_report",
        help="Skip report generation"
    )
    parser.set_defaults(do_report=DO_REPORT)

    # Unit tests
    parser.add_argument(
        "--unit_tests",
        action="store_true",
        dest="do_unit_tests",
        help="Run internal unit tests at end"
    )
    parser.add_argument(
        "--no_unit_tests",
        action="store_false",
        dest="do_unit_tests",
        help="Skip unit tests"
    )
    parser.set_defaults(do_unit_tests=DO_UNIT_TESTS)

    # Stacking
    parser.add_argument(
        "--stacking",
        action="store_true",
        dest="do_stacking",
        help="Enable stacked‑ensemble model"
    )
    parser.add_argument(
        "--no_stacking",
        action="store_false",
        dest="do_stacking",
        help="Disable stacking"
    )
    parser.set_defaults(do_stacking=DO_STACKING)
    # Preprocessing on/off
    parser.add_argument(
        "--no_preprocess",
        action="store_true",
        dest="skip_preprocessing",
        help="Skip all feature‑engineering and use raw X/y directly"
    )
    parser.set_defaults(skip_preprocessing=False)
    parser.add_argument("--yeo", dest="do_yeo", action="store_true", help="Enable Yeo-Johnson on y")
    parser.add_argument("--no_yeo", dest="do_yeo", action="store_false")
    parser.set_defaults(do_yeo=False)

    parser.add_argument("--log_target", action="store_true", help="Log-transform the target")
    parser.set_defaults(log_target=False)
    parser.add_argument(
        "--normalize-samples",
        action="store_true",
        dest="normalize_samples",
        help="Enable L2‑normalization of rows in the numeric pipeline"
    )
    # PCA flag for final pipelines
    parser.add_argument(
        "--pca",
        action="store_true",
        dest="do_pca",
        help="Enable PCA in the modeling pipeline (default)"
    )
    parser.add_argument(
        "--no_pca",
        action="store_false",
        dest="do_pca",
        help="Disable PCA in the modeling pipeline"
    )
    parser.set_defaults(do_pca=True)

    # (Optional) allow customizing the number of components
    parser.add_argument(
        "--pca_components",
        type=int,
        default=10,
        help="Number of PCA components to use if --pca is on"
    )
    parser.set_defaults(normalize_samples=False)
    args = parser.parse_args()
    # overwrite the booleans based on the chosen strategy
    if args.tuning == "defaults":
        DO_BAYESIAN_TUNING = False
        USE_SAVED_HYPERPARAMS = False
    elif args.tuning == "bayes":
        DO_BAYESIAN_TUNING = True
        USE_SAVED_HYPERPARAMS = False
    elif args.tuning == "reuse":
        DO_BAYESIAN_TUNING = False
        USE_SAVED_HYPERPARAMS = True

    DO_EDA = args.do_eda
    DO_CONFORMAL = args.do_conformal
    DO_SHAP = args.do_shap
    DO_LEARNING_CURVE = args.do_learning_curve
    DO_OUTLIER_ANALYSIS = args.do_outlier_analysis
    DO_RESIDUALS_PLOTS = args.do_residuals_plots
    DO_PRED_VS_ACTUAL = args.do_pred_vs_actual
    DO_REPORT = args.do_report
    DO_UNIT_TESTS = args.do_unit_tests
    DO_STACKING = args.do_stacking
    DO_PCA = args.do_pca
    PCA_COMPONENTS = args.pca_components
    LOG_TARGET = args.log_target
    YEO_TRANSFORM = args.do_yeo
    NORMALIZE_SAMPLES = args.normalize_samples
    # ────────────────────────────────────────────────────────────────
    # create a timestamped output folder and dump settings
    if args.output_dir:
        OUTPUT_DIR = args.output_dir
        if not os.path.isdir(OUTPUT_DIR):
            raise ValueError(f"Specified --output_dir does not exist: {OUTPUT_DIR}")
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        OUTPUT_DIR = f"model_outputs_{ts}"
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    # gather settings
    settings = {}
    # 1) all argparse args
    settings.update(vars(args))
    # 2) your global flags
    for flag in ["DO_EDA", "DO_CONFORMAL", "DO_SHAP", "DO_LEARNING_CURVE",
        "DO_OUTLIER_ANALYSIS", "DO_RESIDUALS_PLOTS", "DO_PRED_VS_ACTUAL",
        "DO_BAYESIAN_TUNING", "USE_SAVED_HYPERPARAMS",
        "DO_REPORT", "DO_UNIT_TESTS", "DO_STACKING", "N_REPEATS"]:
            settings[flag] = globals().get(flag)

    if args.config:
        try:
            with open(args.config) as f:
                cfg = json.load(f)
            logging.info("Configuration loaded from JSON.")
            DO_EDA = bool(cfg.get("DO_EDA", DO_EDA))
            DO_CONFORMAL = bool(cfg.get("DO_CONFORMAL", DO_CONFORMAL))
            DO_SHAP = bool(cfg.get("DO_SHAP", DO_SHAP))
            DO_LEARNING_CURVE = bool(cfg.get("DO_LEARNING_CURVE", DO_LEARNING_CURVE))
            DO_OUTLIER_ANALYSIS  = cfg.get("DO_OUTLIER_ANALYSIS", DO_OUTLIER_ANALYSIS)
            DO_RESIDUALS_PLOTS   = cfg.get("DO_RESIDUALS_PLOTS", DO_RESIDUALS_PLOTS)
            DO_PRED_VS_ACTUAL    = cfg.get("DO_PRED_VS_ACTUAL", DO_PRED_VS_ACTUAL)
            DO_BAYESIAN_TUNING   = cfg.get("DO_BAYESIAN_TUNING", DO_BAYESIAN_TUNING)
            DO_STACKING       = cfg.get("DO_STACKING", DO_STACKING)
            DO_REPORT         = cfg.get("DO_REPORT", DO_REPORT)
            DO_UNIT_TESTS     = cfg.get("DO_UNIT_TESTS", DO_UNIT_TESTS)
            N_REPEATS         = cfg.get("N_REPEATS", args.n_repeats)
            DO_BAYESIAN_TUNING = args.do_bayesian_tuning
            USE_SAVED_HYPERPARAMS = args.use_saved_hyperparams
        except Exception as e:
            logging.error(f"Error loading config: {e}")
    else:
        N_REPEATS = args.n_repeats
    with open(os.path.join(OUTPUT_DIR, "run_settings.json"), "w") as f:
        json.dump(settings, f, indent=4)
    # --- Flags for which algos to run ---
    ALGO_FLAGS = {
        "RandomForest": True,
        "GradientBoosting": False,
        "CatBoost": True,
        "HistGBoost": False,
        "XGBoost": True,
        "LightGBM": True,
        "AdaBoost": False,
        "GPR": False,
        "Stacked": DO_STACKING
    }

    # --- Load data, EDA, metadata ---
    data = load_data(args.data_file, target_column=args.target)
    log_progress("after load_data", data.drop(columns=[args.target]), data[args.target], OUTPUT_DIR)
    data.columns = [sanitize_col(c) for c in data.columns]
    # ensure our EDA_FEATURES actually line up with the new names
    EDA_FEATURES = [sanitize_col(c) for c in RAW_EDA_FEATURES]
    args.target = sanitize_col(args.target)
    if DO_EDA:
        perform_eda(data, OUTPUT_DIR, filename_prefix="EDA", eda_features=EDA_FEATURES, target_col=args.target)
    save_experiment_metadata(
        {"data_file": args.data_file, "target": args.target, "n_repeats": N_REPEATS, "DO_EDA": DO_EDA},
        OUTPUT_DIR
    )

    # --- Define algorithms and hyperparameter spaces ---
    algorithms = {
        "RandomForest": {
            "model_func": lambda seed: RandomForestRegressor(random_state=seed),
            "param_grid": {
                "n_estimators": list(range(50, 2001, 50)),
                "max_depth": [None] + list(range(3, 16)),
                "min_samples_split": list(range(2, 21, 2))
            },
            "run": ALGO_FLAGS["RandomForest"]
        },
        "GradientBoosting": {
            "model_func": lambda seed: GradientBoostingRegressor(random_state=seed),
            "param_grid": {
                "n_estimators": list(range(50, 2001, 50)),
                "learning_rate": [round(x,3) for x in np.linspace(0.001,0.5,10)],
                "max_depth": list(range(1,16))
            },
            "run": ALGO_FLAGS["GradientBoosting"]
        },
        "CatBoost": {
            "model_func": lambda seed: CatBoostRegressor(random_state=seed, verbose=0),
            "param_grid": {
                "iterations": list(range(100,2001,100)),
                "depth": list(range(3,13)),
                "learning_rate": [round(x,3) for x in np.linspace(0.001,0.5,10)]
            },
            "run": ALGO_FLAGS["CatBoost"]
        },
        "HistGBoost": {
            "model_func": lambda seed: HistGradientBoostingRegressor(random_state=seed),
            "param_grid": {
                "max_iter": list(range(100,2001,100)),
                "learning_rate": [round(x,3) for x in np.linspace(0.001,0.5,10)],
                "max_depth": list(range(1,16)),
                "l2_regularization": [round(x,2) for x in np.linspace(0.0,1.0,11)]
            },
            "run": ALGO_FLAGS["HistGBoost"]
        },
        "XGBoost": {
            "model_func": lambda seed: XGBRegressor(random_state=seed, objective="reg:squarederror"),
            "param_grid": {
                "n_estimators": list(range(50,2001,50)),
                "learning_rate": [round(x,3) for x in np.linspace(0.001,0.5,10)],
                "max_depth": list(range(1,16)),
                "subsample": [round(x,2) for x in np.linspace(0.5,1.0,6)],
                "colsample_bytree": [round(x,2) for x in np.linspace(0.5,1.0,6)]
            },
            "run": ALGO_FLAGS["XGBoost"]
        },
        "LightGBM": {
            "model_func": lambda seed: lgb.LGBMRegressor(random_state=seed),
            "param_grid": {
                "num_leaves": list(range(16, 129, 8)),
                "learning_rate": [round(x, 3) for x in np.linspace(0.001, 0.5, 10)],
                "n_estimators": list(range(50, 2001, 50)),
                "max_depth": list(range(1, 16)),
                "min_child_samples": [1, 2, 5, 10, 20],
                "min_split_gain": [0.0, 1e-7, 1e-2]  # allow zero‑gain splits
            },
            "run": ALGO_FLAGS["LightGBM"]
        },

        "AdaBoost": {
            "model_func": lambda seed: AdaBoostRegressor(random_state=seed),
            "param_grid": {
                "n_estimators": list(range(50,1001,50)),
                "learning_rate": [round(x,3) for x in np.linspace(0.01,1.0,10)]
            },
            "run": ALGO_FLAGS["AdaBoost"]
        },
        "GPR": {
            # just build a vanilla GPR
            "model_func": lambda seed: GaussianProcessRegressor(
                random_state=seed
            ),
            # only tune alpha (the only simple constructor arg we’re varying)
            "param_grid": {
                "alpha": [1e-3, 1e-2, 1e-1, 1.0]
            },
            "run": ALGO_FLAGS["GPR"]
        },
        "Stacked": {
            "model_func": lambda seed: build_stacking_model(
                [
                    RandomForestRegressor(random_state=seed),
                    GradientBoostingRegressor(random_state=seed)
                ],
                meta_model=None
            ),
            "param_grid": {},
            "run": ALGO_FLAGS["Stacked"]
        }
    }
    # 1) Preprocess ONCE (no PCA) so we can feed the same data to TSNE
    X_tr_proc, _, fitted = preprocess_data_steps(data,target_col = args.target,is_train = True,output_dir = OUTPUT_DIR,log_transform_target = LOG_TARGET)

    # 2) TSNE on raw preprocessed
    tsne1 = plot_tsne_no_pca(
        X=pd.DataFrame(X_tr_proc, columns=fitted["cols"]),
        y=data[args.target].loc[X_tr_proc.index],
        output_path=os.path.join(OUTPUT_DIR, "tsne_no_pca.png"),
        model_name="Preprocessed"
    )

    # 3) PCA reduction (e.g. to 10 components)
    pca = PCA(n_components=10, random_state=42)
    X_tr_pca = pca.fit_transform(X_tr_proc)

    # 4) TSNE on PCA‑reduced
    tsne2 = plot_tsne_no_pca(
        X=pd.DataFrame(X_tr_pca, index=X_tr_proc.index),
        y=data[args.target].loc[X_tr_proc.index],
        output_path=os.path.join(OUTPUT_DIR, "tsne_after_pca.png"),
        model_name="PCA(10)"
    )

    # --- 1) SINGLE HOLD‑OUT SPLIT ---
    X_tr, X_te, y_tr, y_te = train_test_split_data(
        data,
        target_col = args.target,
        test_size = 0.2,
        random_state = 42)
    log_progress("after train_test_split (train)", X_tr, y_tr, OUTPUT_DIR)
    log_progress("after train_test_split (test)", X_te, y_te, OUTPUT_DIR)

    logging.info(f"External test set: {len(X_te)} samples; training set: {len(X_tr)} samples.")
    # Define feature lists for pipelines
    numeric_feats = X_tr.select_dtypes(include=np.number).columns.tolist()
    categorical_feats = X_tr.select_dtypes(exclude=np.number).columns.tolist()
    # --- Prepare metric collectors ---
    all_run_metrics = {
        "Baseline": {"Train": [], "Test": []},
        ** {name: {"Train": [], "Test": []} for name in algorithms.keys()}}
    aggregated_best_params = []

    # --- INSERT: Evaluate Baseline model on the hold‑out split ---
    # 1) compute the point‐estimate as before
    baseline_outdir = os.path.join(OUTPUT_DIR, "Baseline")
    os.makedirs(baseline_outdir, exist_ok=True)

    # (1) get your fitted baseline pipeline out of get_baseline_model:
    met_tr, met_te, baseline_pipe = get_baseline_model(
        X_tr, y_tr, X_te, y_te,
        preprocess=True,
        output_dir=baseline_outdir,
        model_name="Baseline"
    )

    # (2) Now bootstrap by cloning that exact pipeline each time:
    bs_metrics, bs_preds = bootstrap_test_performance(
        model_factory=lambda seed, pipe=baseline_pipe: pipe,
        param_grid={},
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        n_bootstrap=100,
        random_state=42,
        model_name="Baseline",
        return_preds=True
    )

    # 3) inject those stats into the same keys downstream expects
    met_te["R2_boot_mean"] = bs_metrics["R2"].mean()
    met_te["R2_boot_std"] = bs_metrics["R2"].std()
    met_te["RMSE_boot_mean"] = bs_metrics["RMSE"].mean()
    met_te["RMSE_boot_std"] = bs_metrics["RMSE"].std()
    met_te["Coverage_bootstrap_mean"] = bs_metrics["Coverage"].mean()
    met_te["Coverage_bootstrap_std"] = bs_metrics["Coverage"].std()
    met_te["Efficiency_bootstrap_mean"] = bs_metrics["Efficiency"].mean()
    met_te["Efficiency_bootstrap_std"] = bs_metrics["Efficiency"].std()
    if DO_CONFORMAL:# build the exact same minimal “baseline” pipeline you trained above
        # build a proper preprocessor that handles num vs. cat
        num_cols = X_tr.select_dtypes(include="number").columns.tolist()
        cat_cols = X_tr.select_dtypes(exclude="number").columns.tolist()

        preproc = ColumnTransformer([
                ("num", Pipeline([
                        ("imputer", SimpleImputer(strategy="mean")),
                        ("scaler", StandardScaler())]), num_cols),("cat", Pipeline([
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols),], remainder="drop")
        baseline_pipe = Pipeline([
                ("pre", preproc),
                ("reg", Ridge(alpha=1.0))])

        # now call prediction_interval_plot on that pipeline
        cm_baseline = prediction_interval_plot(base_model=baseline_pipe,X_train = X_tr, y_train = y_tr,X_test = X_te, y_test = y_te,output_dir = OUTPUT_DIR,model_name = "Baseline")
        met_te["Coverage"] = cm_baseline["Coverage"]
        met_te["Efficiency"] = cm_baseline["Efficiency"]
    else:
        met_te.setdefault("Coverage", np.nan)
        met_te.setdefault("Efficiency", np.nan)
    all_run_metrics["Baseline"]["Train"].append(met_tr)
    all_run_metrics["Baseline"]["Test"].append(met_te)

    # --- Loop algorithms ---
    for algo_name, algo in algorithms.items():
        if not algo["run"]:
            continue

        # Prepare model factory and folders
        model_factory = algo["model_func"]
        param_grid = algo["param_grid"]
        model_folder = os.path.join(OUTPUT_DIR, algo_name)
        os.makedirs(model_folder, exist_ok=True)

        # --- Hyperparameter selection ---
        if DO_BAYESIAN_TUNING:
            # Optuna Bayesian search
            base_model = model_factory(seed=42)
            best_params, study = bayesian_hyperparam_tuning(base_model, param_grid, X_tr, y_tr,n_trials=100)
            save_bayesian_tuning_results(model_folder, algo_name, best_params, study)
        elif USE_SAVED_HYPERPARAMS:
            # load what we saved last time
            best_params = get_default_hyperparameters(algo_name, OUTPUT_DIR)
            logging.info(f"{algo_name}: reusing saved hyperparameters {best_params}")
        else:
            # pure defaults from the constructor
            best_params = {}
            logging.info(f"{algo_name}: no tuning, using built‑in defaults")

        # 2) Retrain final model on all 80% training data
        model_instance = model_factory(seed=42)
        pipeline_model = build_pipeline_with_hyperparameters(
            model=model_instance,
            model_name=algo_name,
            X_train=X_tr,
            y_train=y_tr,
            tuned_params=best_params,
            numeric_features=numeric_feats,
            categorical_features=categorical_feats,
            log_transform_target=LOG_TARGET,
            yeo_transform=YEO_TRANSFORM,
            output_dir=model_folder,  # <<< pass the folder here
            corr_threshold = 0.95,
            var_threshold = 1e-6,
            normalize_samples = args.normalize_samples,
            pca_components = PCA_COMPONENTS if DO_PCA else None
        )

        logging.info(f"{algo_name} using hyperparameters: "
                     f"{best_params if best_params else model_instance.get_params()}")
        logging.info(f"Model parameters: {model_instance.get_params()}")

        if DO_SHAP:
            generate_shap_plots(pipeline_model, X_tr, model_folder, algo_name)

        # Record hyperparameters if they were tuned
        if best_params and (DO_BAYESIAN_TUNING or param_grid):
            record_and_aggregate_hyperparams(algo_name, 0, param_grid, best_params, aggregated_best_params)

        # 3) Evaluate on training and hold-out test set
        y_tr_pred = pipeline_model.predict(X_tr)
        y_te_pred = pipeline_model.predict(X_te)
        met_tr = {
            "MAE": mean_absolute_error(y_tr, y_tr_pred),
            "RMSE": np.sqrt(mean_squared_error(y_tr, y_tr_pred)),
            "R2": r2_score(y_tr, y_tr_pred)
        }
        # --- ensure train metrics also have these keys ---
        met_tr["Coverage"] = np.nan
        met_tr["Efficiency"] = np.nan
        met_te = {
            "MAE": mean_absolute_error(y_te, y_te_pred),
            "RMSE": np.sqrt(mean_squared_error(y_te, y_te_pred)),
            "R2": r2_score(y_te, y_te_pred)
        }

        # Conformal prediction diagnostics if enabled
        if DO_CONFORMAL:
            cm = prediction_interval_plot(pipeline_model, X_tr, y_tr, X_te, y_te, model_folder, algo_name)
            met_te["Coverage"], met_te["Efficiency"] = cm["Coverage"], cm["Efficiency"]
        else:
            met_te.setdefault("Coverage", np.nan)
            met_te.setdefault("Efficiency", np.nan)

        # 4) Bootstrap to estimate test-set variability
        bs_metrics, bs_preds = bootstrap_test_performance(
            model_factory=model_factory,
            param_grid=param_grid,
            X_train=X_tr, y_train=y_tr,
            X_test=X_te, y_test=y_te,
            n_bootstrap=10,
            random_state=42,
            model_name=algo_name,
            return_preds=True
        )
        # inject bs_metrics into met_te as before…
        plot_bootstrap_cloud(
            y_true=y_te,
            all_preds=bs_preds,
            output_path=os.path.join(model_folder, f"{algo_name}_bootstrap_cloud.png")
        )

        # Add bootstrap mean and std for R2 and RMSE
        met_te["R2_boot_mean"] = bs_metrics["R2"].mean()
        met_te["R2_boot_std"] = bs_metrics["R2"].std()
        met_te["RMSE_boot_mean"] = bs_metrics["RMSE"].mean()
        met_te["RMSE_boot_std"] = bs_metrics["RMSE"].std()
        met_te["Coverage_bootstrap_mean"] = bs_metrics["Coverage"].mean()
        met_te["Coverage_bootstrap_std"] = bs_metrics["Coverage"].std()
        met_te["Efficiency_bootstrap_mean"] = bs_metrics["Efficiency"].mean()
        met_te["Efficiency_bootstrap_std"] = bs_metrics["Efficiency"].std()

        # Store metrics
        all_run_metrics[algo_name]["Train"].append(met_tr)
        all_run_metrics[algo_name]["Test"].append(met_te)

        # 5) Diagnostics and plots
        generate_prediction_intervals_csv(pipeline_model, X_tr, y_tr, X_te, y_te, model_folder, algo_name)
        if DO_CONFORMAL:
            plot_conformal_separate(pipeline_model, X_tr, y_tr, X_te, y_te, model_folder, algo_name)
        if DO_LEARNING_CURVE:
            plot_learning_curve(pipeline_model, X_tr, y_tr, model_folder, algo_name)
        calibration_plot(pipeline_model, X_te, y_te, model_folder, algo_name, n_bins=20)
        plot_coverage_curve(
            pipeline_model,
            X_tr, y_tr,
            X_te, y_te,
            output_dir=model_folder,
            model_name=algo_name
        )
        if DO_RESIDUALS_PLOTS:
            plot_residuals(y_tr, y_tr_pred, model_folder, algo_name)
        if DO_PRED_VS_ACTUAL:
            # 1) Classic joint‐scatter+histograms of the *point* predictions
            plot_actual_vs_predicted(
                y_train=y_tr,
                y_train_pred=y_tr_pred,
                y_test=y_te,
                y_test_pred=y_te_pred,
                output_dir=model_folder,
                model_name=algo_name,
                add_kde=True
            )

            # 2) And *also* your bootstrap cloud
            plot_bootstrap_cloud(
                y_true=y_te,
                all_preds=bs_preds,
                output_path=os.path.join(model_folder, f"{algo_name}_pred_vs_actual_bootstrap_cloud.png"),
                point_alpha=0.05
            )

            # 3) (Optional) an *averaged* bootstrap scatter
            mean_bs = bs_preds.mean(axis=0)
            plot_actual_vs_predicted(
                y_train=y_tr,
                y_train_pred=y_tr_pred,
                y_test=y_te,
                y_test_pred=mean_bs,
                output_dir=model_folder,
                model_name=f"{algo_name}_bootstrap_avg",
                add_kde=True
            )

        if DO_OUTLIER_ANALYSIS:
            plot_outliers_iqr(y_tr, y_tr_pred, model_folder, algo_name)

        # --- unwrap TTR so that named_steps will exist ---
        core_pipeline = (
            pipeline_model.regressor_
            if isinstance(pipeline_model, TransformedTargetRegressor)
            else pipeline_model
        )

        plot_top20_importance_and_corr_heatmap(
            core_pipeline=core_pipeline,
            X_train=X_tr,
            y_train=y_tr,
            model_folder=model_folder,
            model_name=algo_name,
            top_k=20
        )
        interactive_scatter_plot(y_te, y_te_pred, algo_name, model_folder)
        if not args.skip_preprocessing:
            plot_williams_plot(pipeline_model, X_tr, y_tr, model_folder, algo_name)
        plot_mahalanobis_distance(X_tr, model_folder, algo_name)

    # --- After all folds: save hyperparams & metrics & report ---
    if aggregated_best_params:
        pd.DataFrame(aggregated_best_params).to_csv(
            os.path.join(OUTPUT_DIR, "aggregated_best_hyperparameters.csv"),
            index=False
        )

    aggregated_metrics = []

    for model_name, splits in all_run_metrics.items():
        for dataset in ["Train", "Test"]:
            runs = splits[dataset]
            if not runs:
                continue

            df_runs = pd.DataFrame(runs)

            # 1) single‐run metrics
            mean_r2_single = df_runs["R2"].mean()
            std_r2_single = df_runs["R2"].std(ddof=0)
            mean_rmse_single = df_runs["RMSE"].mean()
            std_rmse_single = df_runs["RMSE"].std(ddof=0)

            # 2) coverage & efficiency (same for both)
            mean_cov = df_runs["Coverage"].mean()
            std_cov = df_runs["Coverage"].std(ddof=0)
            mean_eff = df_runs["Efficiency"].mean()
            std_eff = df_runs["Efficiency"].std(ddof=0)

            # Append the single‐run rows
            for metric, mean_val, std_val in [
                ("R2_single", mean_r2_single, std_r2_single),
                ("RMSE_single", mean_rmse_single, std_rmse_single),
                ("Coverage", mean_cov, std_cov),
                ("Efficiency", mean_eff, std_eff),
            ]:
                aggregated_metrics.append({
                    "Model": model_name,
                    "Dataset": dataset,
                    "Metric": metric,
                    "Mean": mean_val,
                    "Std": std_val
                })

            # 3) **for Test only**, also append the bootstrap‐average metrics
            if dataset == "Test" and "R2_boot_mean" in df_runs:
                for metric, mean_val, std_val in [
                    ("R2_bootstrap_mean", df_runs["R2_boot_mean"].mean(), df_runs["R2_boot_std"].mean()),
                    ("RMSE_bootstrap_mean", df_runs["RMSE_boot_mean"].mean(), df_runs["RMSE_boot_std"].mean()),
                    # ← add these two:
                    ("Coverage_bootstrap_mean", df_runs["Coverage_bootstrap_mean"].mean(),
                     df_runs["Coverage_bootstrap_std"].mean()),
                    ("Efficiency_bootstrap_mean", df_runs["Efficiency_bootstrap_mean"].mean(),
                     df_runs["Efficiency_bootstrap_std"].mean()),
                ]:
                    aggregated_metrics.append({
                        "Model": model_name,
                        "Dataset": dataset,
                        "Metric": metric,
                        "Mean": mean_val,
                        "Std": std_val
                    })

    # write out
    agg_df = pd.DataFrame(aggregated_metrics)
    agg_df.to_csv(os.path.join(OUTPUT_DIR, "aggregated_metrics.csv"), index=False)

    # la suite ne change pas
    plot_selected_metrics_dual_axis(agg_df, OUTPUT_DIR)
    generate_html_report(agg_df, OUTPUT_DIR, report_filename="report.html")
    run_unit_tests()
    logging.info("All analyses complete. Check outputs and logs.")

if __name__ == "__main__":
    main()
