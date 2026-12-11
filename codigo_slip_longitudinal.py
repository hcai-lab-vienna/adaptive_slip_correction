"""
Analisis del slip longitudinal para IEE_RAL_Slip_Index_26.

Definicion usada, la misma que model_1SVconditioned.py y que la ecuacion
corregida del manuscrito. No lleva valor absoluto y no esta normalizada
por la velocidad de comando:

    SI = 100 * (v_GT - v_CMD) / v_GT

Se recorta a [-70, 70] y se suaviza con Savitzky-Golay (ventana 13, orden 3),
recorrido a recorrido. Dado el comando, la velocidad real se recupera con

    v_GT = 100 * v_CMD / (100 - SI)    si SI != 100.

Las figuras ya publicadas (HIST_KDE, MAE_WITH, MAE_WITHOUT, traj_*) salieron
de esta definicion. No hace falta recalcularlas solo porque el texto dejo
de escribir el valor absoluto. Este script si calcula lo que el texto nuevo
pide y todavia no esta en esas figuras:

  - estadistico D de Kolmogorov-Smirnov, ademas del p-valor
  - modelo de SI sin etiqueta de condicion (el que el codigo anterior entrenaba
    y no usaba en la tabla)
  - correccion algebraica, sin el segundo XGBoost
  - RPE mediano en metros (parte traslacional) y la norma que uso la tabla
  - predictor de SI entrenado solo en seco, y el residuo en lluvia y nieve
  - varianza predictiva del SI

Salida: CODE/resultados_slip_longitudinal/
No sobrescribe las figuras de la carpeta del articulo.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.signal import savgol_filter
from scipy.stats import ks_2samp
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error
from xgboost import XGBClassifier, XGBRegressor

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import adaptive_slip_correction.fomo_utils as fomo_utils
from adaptive_slip_correction.trajectory_utils import (
    compute_rpe_from_rel_pose,
    integrate_body_twists,
)
from analisis_features_utils import load_meta, load_trajectory_data2

FOMO_DIR = (CODE_DIR / ".." / "fomo-dataset").resolve()
OUT_DIR = (CODE_DIR / ".." / "resultados_slip_longitudinal").resolve()
CACHE_PATH = OUT_DIR / "muestras_si.csv"

# Misma asignacion de condicion que model_1SVconditioned.py.
DATE_TO_CONDITION = {
    "2025-04-15": 3,
    "2025-11-03": 3,
    "2024-11-28": 1,
    "2025-06-26": 2,
    "2025-09-24": 2,
    "2024-11-21": 2,
    "2025-05-28": 2,
    "2025-08-20": 2,
    "2025-10-14": 2,
}
CONDITION_NAME = {1: "snow", 2: "dry", 3: "rain"}

# Particion que produjo traj_28_11, traj_20_8 y traj_11_3.
TRAVERSALS = [
    ("2024-11-21", "red", "train"),
    ("2024-11-28", "red", "train"),
    ("2025-05-28", "red", "train"),
    ("2025-09-24", "red", "train"),
    ("2025-10-14", "red", "train"),
    ("2025-11-03", "red", "train"),
    ("2025-08-20", "red", "test"),
    ("2024-11-28", "yellow", "test"),
    ("2025-11-03", "blue", "test"),
]

PROPRIO = [
    "lin_acc_imu_x",
    "lin_acc_imu_y",
    "ang_vel_imu_z",
    "grav_x",
    "lin_vel_odom_x",
    "ang_vel_odom_z",
    "lin_vel_cmd_x",
    "ang_vel_cmd_z",
]
METEO = ["Rain_accum", "RH", "SnowDepth_Avg"]

SI_CLIP = 70.0
SAVGOL_WINDOW = 13
SAVGOL_ORDER = 3

SI_PARAMS = dict(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=1)
VEL_PARAMS = dict(
    n_estimators=1500,
    max_depth=5,
    learning_rate=0.01,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=1.0,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=1,
)

def windowed_rpe(gt_x, gt_y, gt_theta, est_x, est_y, est_theta,dt, windows_s=(1.0, 5.0)):
    """
    Compute median windowed translational RPE in mm.

    Parameters
    ----------
    gt_x, gt_y, gt_theta : arrays, ground-truth trajectory
    est_x, est_y, est_theta : arrays, estimated trajectory
    dt : float, sample interval in seconds
    windows_s : tuple of float, window durations in seconds

    Returns
    -------
    dict mapping window label to median RPE in mm
    """
    n = len(gt_x)
    results = {}

    for W in windows_s:
        step = max(1, int(round(W / dt)))
        errors = []

        for t in range(0, n - step):
            cos_t = np.cos(gt_theta[t])
            sin_t = np.sin(gt_theta[t])

            dx_gt = gt_x[t + step] - gt_x[t]
            dy_gt = gt_y[t + step] - gt_y[t]
            dx_gt_body = cos_t * dx_gt + sin_t * dy_gt
            dy_gt_body = -sin_t * dx_gt + cos_t * dy_gt

            dx_est = est_x[t + step] - est_x[t]
            dy_est = est_y[t + step] - est_y[t]
            dx_est_body = cos_t * dx_est + sin_t * dy_est
            dy_est_body = -sin_t * dx_est + cos_t * dy_est

            err_x = dx_est_body - dx_gt_body
            err_y = dy_est_body - dy_gt_body
            errors.append(np.sqrt(err_x**2 + err_y**2))

        median_mm = np.median(errors) * 1000
        results[f"{W:.0f}s"] = median_mm

    return results


def slip_index(v_gt: np.ndarray, v_cmd: np.ndarray) -> np.ndarray:
    """SI firmado. No es |v_GT - v_CMD| / |v_GT| ni (v_CMD - v_GT) / v_CMD."""
    return 100.0 * (v_gt - v_cmd) / v_gt


def velocity_from_slip_index(v_cmd: np.ndarray, si: np.ndarray) -> np.ndarray:
    """Inversion algebraica. NaN donde SI es 100."""
    out = np.full(np.shape(v_cmd), np.nan, dtype=float)
    ok = np.isfinite(si) & (si != 100.0) & np.isfinite(v_cmd)
    out[ok] = (v_cmd[ok] * 100.0) / (100.0 - si[ok])
    return out


def check_definition() -> None:
    v_gt = np.array([1.0, 0.8, 1.2])
    v_cmd = np.array([1.0, 1.0, 1.0])
    si = slip_index(v_gt, v_cmd)
    recovered = velocity_from_slip_index(v_cmd, si)
    if not np.allclose(recovered, v_gt):
        raise AssertionError("La inversion del SI no recupera v_GT.")
    if np.any(si < 0) is False and np.any(v_gt < v_cmd):
        raise AssertionError("El SI firmado debe ser negativo si v_GT < v_CMD.")


def season_of(fecha: str) -> str:
    month_day = tuple(int(x) for x in fecha[5:].split("-"))
    if month_day >= (12, 21) or month_day < (3, 20):
        return "winter"
    if month_day < (6, 21):
        return "spring"
    if month_day < (9, 23):
        return "summer"
    return "autumn"


def attach_slip_index(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    valid = (
        (work["lin_vel_cmd_x"] != 0)
        & (work["TARGET"] != 0)
        & (work["lin_vel_odom_x"] != 0)
    )
    if not valid.any():
        return work.iloc[0:0].copy()
    start = work.index[valid][0]
    end = work.index[valid][-1]
    work = work.loc[start:end].copy()
    work["SI"] = slip_index(work["TARGET"].to_numpy(), work["lin_vel_cmd_x"].to_numpy())
    work["SI"] = work["SI"].clip(-SI_CLIP, SI_CLIP)
    if len(work) >= SAVGOL_WINDOW:
        work["SI"] = savgol_filter(work["SI"].to_numpy(), SAVGOL_WINDOW, SAVGOL_ORDER)
    work = work[np.isfinite(work["SI"])].copy()
    return work


def attach_meteo(df: pd.DataFrame, fecha: str, color: str) -> pd.DataFrame:
    traj_dir = Path(fomo_utils.get_trajectory_dir(deployment=fecha, trajectory=color))
    meta = load_meta(str(traj_dir / "metadata"), season_of(fecha))
    if meta is None or meta.empty:
        return df
    meteo = meta.copy()
    meteo.index = pd.to_datetime(meteo.index)
    meteo = meteo.reset_index()
    meteo = meteo.rename(columns={meteo.columns[0]: "time_meteo"})
    meteo["time_meteo"] = pd.to_datetime(meteo["time_meteo"])
    keep = [c for c in METEO if c in meteo.columns]
    if not keep:
        return df
    left = df.sort_values("time")
    right = meteo[["time_meteo", *keep]].dropna(subset=["time_meteo"]).sort_values("time_meteo")
    merged = pd.merge_asof(
        left,
        right,
        left_on="time",
        right_on="time_meteo",
        direction="nearest",
        tolerance=pd.Timedelta("2min"),
    )
    return merged.drop(columns=["time_meteo"])


def load_traversal(fecha: str, color: str, split: str) -> pd.DataFrame:
    dataset, *_rest = load_trajectory_data2(fecha, color)
    frame = dataset.reset_index()
    time_col = frame.columns[0]
    frame = frame.rename(columns={time_col: "time"})
    frame["time"] = pd.to_datetime(frame["time"])
    frame = frame.set_index("time", drop=False)
    frame = attach_slip_index(frame)
    frame["time"] = pd.to_datetime(frame["time"])
    frame["date"] = fecha
    frame["color"] = color
    frame["split"] = split
    frame["Soil_type"] = DATE_TO_CONDITION[fecha]
    frame["condition"] = frame["Soil_type"].map(CONDITION_NAME)
    frame["traversal"] = f"{fecha}_{color}"
    try:
        frame = attach_meteo(frame, fecha, color)
    except Exception as exc:
        print(f"  meteo no unido en {fecha} {color}: {exc}")
    return frame.reset_index(drop=True)


def load_all(rebuild: bool) -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if CACHE_PATH.exists() and not rebuild:
        print(f"Leyendo cache {CACHE_PATH}")
        frame = pd.read_csv(CACHE_PATH, parse_dates=["time"])
        return frame

    fomo_utils.BASE_PATH = str(FOMO_DIR)
    pieces = []
    for fecha, color, split in TRAVERSALS:
        print(f"Cargando {fecha} {color} ({split})")
        try:
            pieces.append(load_traversal(fecha, color, split))
        except Exception:
            print(f"  fallo {fecha} {color}")
            traceback.print_exc()
    if not pieces:
        raise RuntimeError(f"No se cargo ningun recorrido desde {FOMO_DIR}")
    frame = pd.concat(pieces, ignore_index=True)
    frame.to_csv(CACHE_PATH, index=False)
    print(f"Cache escrito: {CACHE_PATH} ({len(frame)} filas)")
    return frame


def overlap_coefficient(left: np.ndarray, right: np.ndarray, bins: int = 200) -> float:
    lo = float(min(np.min(left), np.min(right)))
    hi = float(max(np.max(left), np.max(right)))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return float("nan")
    hist_l, _ = np.histogram(left, bins=bins, range=(lo, hi), density=True)
    hist_r, _ = np.histogram(right, bins=bins, range=(lo, hi), density=True)
    width = (hi - lo) / bins
    return float(np.sum(np.minimum(hist_l, hist_r)) * width)


def kolmogorov_table(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    names = ["snow", "dry", "rain"]
    for scope, subset in (
        ("train", frame[frame["split"] == "train"]),
        ("all", frame),
    ):
        groups = {name: subset.loc[subset["condition"] == name, "SI"].to_numpy() for name in names}
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                stat = ks_2samp(groups[a], groups[b])
                rows.append(
                    {
                        "scope": scope,
                        "pair": f"{a}-{b}",
                        "n_a": int(groups[a].size),
                        "n_b": int(groups[b].size),
                        "D": float(stat.statistic),
                        "p": float(stat.pvalue),
                        "overlap": overlap_coefficient(groups[a], groups[b]),
                        "mean_a": float(np.mean(groups[a])),
                        "mean_b": float(np.mean(groups[b])),
                        "median_a": float(np.median(groups[a])),
                        "median_b": float(np.median(groups[b])),
                    }
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "ks_slip_index.csv", index=False)
    return table


def plot_distributions(frame: pd.DataFrame) -> None:
    colors = {"snow": "C3", "dry": "C2", "rain": "C0"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for name, color in colors.items():
        values = frame.loc[frame["condition"] == name, "SI"]
        sns.histplot(values, bins=80, stat="density", element="step", fill=False, color=color, label=name, ax=axes[0])
        axes[0].axvline(values.mean(), color=color, linestyle="-")
        axes[0].axvline(values.median(), color=color, linestyle="--")
        sns.kdeplot(values, color=color, label=name, ax=axes[1])
    axes[0].set_title("Histogram")
    axes[0].set_xlabel("SI")
    axes[1].set_title("KDE")
    axes[1].set_xlabel("SI")
    axes[0].legend()
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(OUT_DIR / "hist_kde_si.png", dpi=150)
    plt.close(fig)


def fit_si(train: pd.DataFrame, columns: list[str]) -> XGBRegressor:
    model = XGBRegressor(**SI_PARAMS)
    model.fit(train[columns], train["SI"])
    return model


def mae_matrix(train: pd.DataFrame, test: pd.DataFrame, columns: list[str], tag: str) -> pd.DataFrame:
    names = ["snow", "dry", "rain"]
    rows = []
    for train_name in names:
        model = fit_si(train[train["condition"] == train_name], columns)
        for test_name in names:
            held = test[test["condition"] == test_name]
            pred = model.predict(held[columns])
            rows.append(
                {
                    "train": train_name,
                    "test": test_name,
                    "mae": float(mean_absolute_error(held["SI"], pred)),
                    "n_test": int(len(held)),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / f"mae_{tag}.csv", index=False)
    pivot = table.pivot(index="train", columns="test", values="mae").loc[names, names]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title(f"MAE of SI ({tag})")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"mae_{tag}.png", dpi=150)
    plt.close(fig)
    return table


def apply_si_predictions(frame: pd.DataFrame, models: dict) -> pd.DataFrame:
    """Añade las columnas SI predichas. No entrena."""
    out = frame.copy()
    for name in CONDITION_NAME.values():
        out[f"SI_{name}"] = models[name].predict(out[PROPRIO])
    out["SI_global"] = models["global"].predict(out[PROPRIO])
    out["SI_dry_only"] = models["dry_only"].predict(out[PROPRIO])
    matched = np.empty(len(out), dtype=float)
    soil = out["Soil_type"].to_numpy()
    for code, name in CONDITION_NAME.items():
        mask = soil == code
        matched[mask] = out.loc[mask, f"SI_{name}"].to_numpy()
    out["SI_matched"] = matched
    out["SI_residual_dry"] = out["SI"] - out["SI_dry_only"]
    return out


def add_si_predictions(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Predicciones de SI. matched usa la condicion real; global y dry_only no."""
    models = {}
    for code, name in CONDITION_NAME.items():
        subset = train[train["Soil_type"] == code]
        if subset.empty:
            raise ValueError(f"No hay filas de entrenamiento para {name} (Soil_type={code}).")
        models[name] = fit_si(subset, PROPRIO)
    models["global"] = fit_si(train, PROPRIO)
    dry = train[train["condition"] == "dry"]
    if dry.empty:
        raise ValueError("No hay filas dry en el entrenamiento.")
    models["dry_only"] = fit_si(dry, PROPRIO)
    return apply_si_predictions(train, models), apply_si_predictions(test, models), models


def fit_variance(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    residual2 = (train["SI"] - train["SI_global"]) ** 2
    model = XGBRegressor(**SI_PARAMS)
    model.fit(train[PROPRIO], residual2)
    predicted = np.clip(model.predict(test[PROPRIO]), 0.0, None)
    test = test.copy()
    test["si_variance"] = predicted
    test["si_std"] = np.sqrt(predicted)
    rows = []
    for condition, group in test.groupby("condition"):
        rows.append(
            {
                "condition": condition,
                "n": int(len(group)),
                "mean_std": float(group["si_std"].mean()),
                "median_std": float(group["si_std"].median()),
                "mae_global": float(mean_absolute_error(group["SI"], group["SI_global"])),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT_DIR / "varianza_si_por_condicion.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.boxplot(data=test, x="condition", y="si_std", order=["dry", "rain", "snow"], ax=ax)
    ax.set_ylabel("Predicted SI std")
    ax.set_title("Predictive std of the global SI model")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "varianza_si_por_condicion.png", dpi=150)
    plt.close(fig)
    return test


def fit_velocity(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> np.ndarray:
    target = train["TARGET"] - train["lin_vel_odom_x"]
    model = XGBRegressor(**VEL_PARAMS)
    model.fit(train[columns], target)
    return model.predict(test[columns])


def condition_classifier(train: pd.DataFrame, test: pd.DataFrame) -> None:
    """Clasificador desplegable: propiocepcion + SI predicho solo con seco, sin v_GT."""
    model = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
        n_jobs=1,
        objective="multi:softprob",
        num_class=3,
    )
    features = PROPRIO + ["SI_dry_only"]
    labels_train = train["Soil_type"].to_numpy() - 1
    labels_test = test["Soil_type"].to_numpy() - 1
    model.fit(train[features], labels_train)
    pred = model.predict(test[features])
    labels = ["snow", "dry", "rain"]
    matrix = confusion_matrix(labels_test, pred, labels=[0, 1, 2])
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(OUT_DIR / "clasificacion_condicion.csv")
    with open(OUT_DIR / "clasificacion_condicion.txt", "w", encoding="utf-8") as handle:
        handle.write(
            "Clasificador en test usando propiocepcion y el SI del modelo entrenado solo en seco.\n"
            "No usa la velocidad real. Accuracy = "
            f"{accuracy_score(labels_test, pred):.4f}\n"
        )
        proprio_only = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=1
        )
        proprio_only.fit(train[PROPRIO], labels_train)
        proprio_pred = proprio_only.predict(test[PROPRIO])
        handle.write(
            "Mismo clasificador solo con propiocepcion. Accuracy = "
            f"{accuracy_score(labels_test, proprio_pred):.4f}\n"
        )


def seconds_between(times) -> np.ndarray:
    """Paso de tiempo en segundos. times puede ser Series o array de fechas."""
    nanos = pd.to_datetime(times).to_numpy(dtype="datetime64[ns]").astype(np.int64)
    return np.diff(nanos) / 1e9


def median_rpe(times: pd.Series, v_ref: np.ndarray, v_est: np.ndarray, yaw_rate: np.ndarray) -> dict:
    order = np.argsort(pd.to_datetime(times).to_numpy())
    dt = seconds_between(pd.to_datetime(times).to_numpy()[order])
    positive = dt > 0
    if positive.sum() < 5:
        return {"n": 0, "median_m": np.nan, "median_full": np.nan}
    v_ref = v_ref[order][1:][positive]
    v_est = v_est[order][1:][positive]
    yaw = yaw_rate[order][1:][positive]
    step = dt[positive]
    rel_ref, _ = integrate_body_twists(v_ref, yaw, step)
    rel_est, _ = integrate_body_twists(v_est, yaw, step)
    rpe_m = compute_rpe_from_rel_pose(rel_ref, rel_est, "translation")
    rpe_full = compute_rpe_from_rel_pose(rel_ref, rel_est, "full")
    return {
        "n": int(rpe_m.size),
        "median_m": float(np.median(rpe_m)),
        "median_full": float(np.median(rpe_full)),
    }


def evaluate_velocities(test: pd.DataFrame, predictions: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    # groupby.indices son posiciones 0..n-1, no las etiquetas del indice.
    for traversal, pos in test.groupby("traversal", sort=False).indices.items():
        group = test.iloc[pos]
        odom = group["lin_vel_odom_x"].to_numpy()
        truth = group["TARGET"].to_numpy()
        yaw = group["ang_vel_imu_z"].to_numpy()
        ref = median_rpe(group["time"], truth, odom, yaw)
        for name, values in predictions.items():
            est = values[pos]
            got = median_rpe(group["time"], truth, est, yaw)
            rows.append(
                {
                    "traversal": traversal,
                    "condition": group["condition"].iloc[0],
                    "date": group["date"].iloc[0],
                    "method": name,
                    "median_rpe_m": got["median_m"],
                    "odom_median_rpe_m": ref["median_m"],
                    "reduction_m_pct": 100.0 * (ref["median_m"] - got["median_m"]) / ref["median_m"],
                    "median_rpe_full": got["median_full"],
                    "odom_median_rpe_full": ref["median_full"],
                    "reduction_full_pct": 100.0 * (ref["median_full"] - got["median_full"]) / ref["median_full"],
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "rpe_por_recorrido.csv", index=False)
    summary = (
        table.groupby("method", sort=False)[["reduction_m_pct", "reduction_full_pct", "median_rpe_m"]]
        .mean()
        .reset_index()
    )
    summary.to_csv(OUT_DIR / "rpe_resumen.csv", index=False)
    return table


def plot_trajectories(test: pd.DataFrame, predictions: dict[str, np.ndarray]) -> None:
    show = ["odom", "no_si", "si_global", "si_matched", "si_three", "algebraic_global", "dry_only"]
    grouped = test.groupby("traversal", sort=False).indices
    for traversal, pos in grouped.items():
        order = np.argsort(pd.to_datetime(test.iloc[pos]["time"]).to_numpy())
        pos = pos[order]
        group = test.iloc[pos]
        dt = seconds_between(group["time"])
        step = dt[dt > 0]
        yaw = group["ang_vel_imu_z"].to_numpy()[1:][dt > 0]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        truth = group["TARGET"].to_numpy()[1:][dt > 0]
        _, path_ref = integrate_body_twists(truth, yaw, step)
        xy_ref = np.array(path_ref)
        axes[0].plot(xy_ref[:, 0, 3], xy_ref[:, 1, 3], color="black", label="GT", linewidth=1.5)
        rpe_box = []
        labels = []
        for name in show:
            if name == "odom":
                speed = group["lin_vel_odom_x"].to_numpy()[1:][dt > 0]
            else:
                speed = predictions[name][pos][1:][dt > 0]
            rel, path = integrate_body_twists(speed, yaw, step)
            rel_ref, _ = integrate_body_twists(truth, yaw, step)
            xy = np.array(path)
            axes[0].plot(xy[:, 0, 3], xy[:, 1, 3], label=name, alpha=0.8)
            rpe_box.append(compute_rpe_from_rel_pose(rel_ref, rel, "translation"))
            labels.append(name)
        axes[0].set_aspect("equal", adjustable="datalim")
        axes[0].legend(fontsize=7)
        axes[0].set_title(traversal)
        axes[0].set_xlabel("x (m)")
        axes[0].set_ylabel("y (m)")
        axes[1].boxplot(rpe_box, showfliers=False)
        axes[1].set_xticklabels(labels, rotation=45, ha="right")
        axes[1].set_ylabel("RPE translation (m)")
        fig.tight_layout()
        fig.savefig(OUT_DIR / f"trayectoria_{traversal}.png", dpi=150)
        plt.close(fig)


def plot_dry_residual(test: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.boxplot(data=test, x="condition", y="SI_residual_dry", order=["dry", "rain", "snow"], ax=ax)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel("SI true - SI predicted from dry only")
    ax.set_title("Offline residual of the dry-only SI model")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "residuo_modelo_seco.png", dpi=150)
    plt.close(fig)
    test.groupby("condition")["SI_residual_dry"].agg(["count", "mean", "median", "std"]).reset_index().to_csv(
        OUT_DIR / "residuo_modelo_seco.csv", index=False
    )


def si_prediction_errors(test: pd.DataFrame) -> None:
    rows = []
    for name in ["SI_global", "SI_matched", "SI_dry_only", "SI_snow", "SI_dry", "SI_rain"]:
        rows.append(
            {
                "predictor": name,
                "mae_all": float(mean_absolute_error(test["SI"], test[name])),
                **{
                    f"mae_{cond}": float(
                        mean_absolute_error(
                            test.loc[test["condition"] == cond, "SI"],
                            test.loc[test["condition"] == cond, name],
                        )
                    )
                    for cond in ["snow", "dry", "rain"]
                },
            }
        )
    pd.DataFrame(rows).to_csv(OUT_DIR / "mae_predictores_si.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Slip longitudinal para el manuscrito RA-L.")
    parser.add_argument("--rebuild", action="store_true", help="Vuelve a leer FoMo aunque exista la cache.")
    args = parser.parse_args()

    check_definition()
    print("SI = 100 * (v_GT - v_CMD) / v_GT. Firmado, sin valor absoluto.")
    frame = load_all(rebuild=args.rebuild)
    frame = frame.dropna(subset=PROPRIO + ["SI", "TARGET", "lin_vel_odom_x", "lin_vel_cmd_x"]).copy()
    train = frame[frame["split"] == "train"].copy()
    test = frame[frame["split"] == "test"].copy()
    print(f"Train {len(train)}  Test {len(test)}")

    ks_table = kolmogorov_table(frame)
    print(ks_table.to_string(index=False))
    plot_distributions(frame)

    mae_matrix(train, test, PROPRIO, "sin_meteo")
    meteo_ok = all(col in frame.columns for col in METEO) and frame[METEO].notna().any().all()
    if meteo_ok:
        both = frame.dropna(subset=METEO)
        mae_matrix(both[both["split"] == "train"], both[both["split"] == "test"], PROPRIO + METEO, "con_meteo")
    else:
        print("Sin columnas meteorologicas completas: no se escribe mae_con_meteo.")

    train, test, _models = add_si_predictions(train, test)
    test = fit_variance(train, test)
    si_prediction_errors(test)
    plot_dry_residual(test)
    condition_classifier(train, test)

    predictions = {
        "odom": test["lin_vel_odom_x"].to_numpy(),
        "no_si": test["lin_vel_odom_x"].to_numpy() + fit_velocity(train, test, PROPRIO),
        "si_global": test["lin_vel_odom_x"].to_numpy() + fit_velocity(train, test, PROPRIO + ["SI_global"]),
        "si_matched": test["lin_vel_odom_x"].to_numpy() + fit_velocity(train, test, PROPRIO + ["SI_matched"]),
        "si_three": test["lin_vel_odom_x"].to_numpy()
        + fit_velocity(train, test, PROPRIO + ["SI_snow", "SI_rain", "SI_dry"]),
        "algebraic_global": velocity_from_slip_index(test["lin_vel_cmd_x"].to_numpy(), test["SI_global"].to_numpy()),
        "algebraic_matched": velocity_from_slip_index(
            test["lin_vel_cmd_x"].to_numpy(), test["SI_matched"].to_numpy()
        ),
        "dry_only": test["lin_vel_odom_x"].to_numpy() + fit_velocity(train, test, PROPRIO + ["SI_dry_only"]),
    }
    # La correccion algebraica puede tener NaN. Se rellena con la odometria para poder integrar.
    for key in ("algebraic_global", "algebraic_matched"):
        missing = ~np.isfinite(predictions[key])
        predictions[key][missing] = test["lin_vel_odom_x"].to_numpy()[missing]

    rpe = evaluate_velocities(test, predictions)
    print(rpe.to_string(index=False))
    plot_trajectories(test, predictions)

    notes = {
        "definicion": "SI = 100 * (v_GT - v_CMD) / v_GT",
        "valor_absoluto": False,
        "normalizado_por_comando": False,
        "clip": [-SI_CLIP, SI_CLIP],
        "savgol": [SAVGOL_WINDOW, SAVGOL_ORDER],
        "si_matched_usa_etiqueta": True,
        "si_global_usa_etiqueta": False,
        "figuras_viejas_del_articulo": "No se han sobrescrito. Corresponden a esta misma definicion.",
        "salida": str(OUT_DIR),
    }
    (OUT_DIR / "definicion_y_notas.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    print(f"Resultados en {OUT_DIR}")


if __name__ == "__main__":
    main()
