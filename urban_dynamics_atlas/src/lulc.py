"""
lulc.py
=======
Land Use / Land Cover (LULC) change detection module.

Implements:
  - Supervised classification using RandomForestClassifier
  - Accuracy assessment (OA, Kappa, confusion matrix, PA, UA)
  - Post-classification change detection
  - Transition matrix and area statistics

Classes used (IDs 1–6):
  1 = Urban
  2 = Agriculture
  3 = Dense Vegetation
  4 = Sparse Vegetation
  5 = Waterbody
  6 = Barren Land
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

CLASS_NAMES = ["Urban", "Agriculture", "Dense Vegetation", "Sparse Vegetation", "Waterbody", "Barren Land"]
CLASS_IDS = [1, 2, 3, 4, 5, 6]

# ---------------------------------------------------------------------------
# Training sample collection
# ---------------------------------------------------------------------------


def collect_training_samples(
    feature_stack_path: Path,
    label_raster_path: Path,
    n_per_class: int = 200,
    seed: int = 42,
    nodata: float = -9999.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract stratified random training samples from a feature stack and label raster.

    Parameters
    ----------
    feature_stack_path:
        Multi-band GeoTIFF (bands = classification features).
    label_raster_path:
        Single-band GeoTIFF of integer class labels.
    n_per_class:
        Minimum samples drawn per class.
    seed:
        Random seed for reproducibility.
    nodata:
        No-data value to exclude.

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
        Feature matrix.
    y : np.ndarray, shape (n_samples,)
        Label vector.
    """
    import rasterio  # type: ignore

    rng = np.random.default_rng(seed)

    with rasterio.open(feature_stack_path) as src:
        features = src.read().astype("float32")  # (bands, rows, cols)
        feature_nodata = src.nodata

    with rasterio.open(label_raster_path) as src:
        labels = src.read(1).astype("int32")  # (rows, cols)
        label_nodata = src.nodata

    # Build valid mask
    valid = np.ones(labels.shape, dtype=bool)
    if label_nodata is not None:
        valid &= labels != int(label_nodata)
    if feature_nodata is not None:
        valid &= np.all(features != feature_nodata, axis=0)
    valid &= np.all(np.isfinite(features), axis=0)

    X_list, y_list = [], []
    unique_classes = np.unique(labels[valid])

    for cls in unique_classes:
        cls_mask = valid & (labels == cls)
        idx = np.argwhere(cls_mask)
        if len(idx) == 0:
            continue
        chosen = rng.choice(len(idx), size=min(n_per_class, len(idx)), replace=False)
        rows, cols = idx[chosen, 0], idx[chosen, 1]
        X_list.append(features[:, rows, cols].T)  # (n, bands)
        y_list.append(np.full(len(chosen), cls))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    logger.info("Collected %d training samples across %d classes.", len(y), len(unique_classes))
    return X, y


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_estimators: int = 200,
    n_jobs: int = -1,
    seed: int = 42,
):
    """Train a RandomForestClassifier on the given feature/label arrays.

    Parameters
    ----------
    X_train:
        Feature matrix (n_samples, n_features).
    y_train:
        Label vector (n_samples,).
    n_estimators:
        Number of trees.
    n_jobs:
        Parallel workers (−1 = all CPUs).
    seed:
        Random state for reproducibility.

    Returns
    -------
    sklearn.ensemble.RandomForestClassifier
        Fitted classifier.
    """
    from sklearn.ensemble import RandomForestClassifier  # type: ignore

    clf = RandomForestClassifier(n_estimators=n_estimators, n_jobs=n_jobs, random_state=seed)
    clf.fit(X_train, y_train)
    logger.info(
        "RandomForest trained: %d trees, %d samples, %d features.",
        n_estimators, len(y_train), X_train.shape[1],
    )
    return clf


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


def classify_raster(
    model,
    feature_stack_path: Path,
    out_path: Path,
    nodata_val: int = 0,
) -> None:
    """Apply a trained classifier to a feature-stack raster and write the result.

    Parameters
    ----------
    model:
        Fitted sklearn classifier.
    feature_stack_path:
        Multi-band input GeoTIFF.
    out_path:
        Output classified GeoTIFF (int16).
    nodata_val:
        No-data value written to output.
    """
    import rasterio  # type: ignore

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(feature_stack_path) as src:
        features = src.read().astype("float32")  # (bands, rows, cols)
        profile = src.profile.copy()
        nodata_src = src.nodata

    bands, rows, cols = features.shape
    flat = features.reshape(bands, -1).T  # (n_pixels, bands)

    # Build valid mask
    valid = np.all(np.isfinite(flat), axis=1)
    if nodata_src is not None:
        valid &= np.all(flat != nodata_src, axis=1)

    result = np.full(flat.shape[0], nodata_val, dtype="int16")
    if valid.any():
        result[valid] = model.predict(flat[valid]).astype("int16")

    classified = result.reshape(rows, cols)

    profile.update({"count": 1, "dtype": "int16", "nodata": nodata_val})
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(classified, 1)

    logger.info("Classification written → %s", out_path.name)


# ---------------------------------------------------------------------------
# Accuracy assessment
# ---------------------------------------------------------------------------


def compute_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] | None = None,
) -> Dict:
    """Compute classification accuracy metrics.

    Parameters
    ----------
    y_true:
        Ground-truth labels.
    y_pred:
        Predicted labels.
    class_names:
        Ordered list of class name strings.

    Returns
    -------
    dict with keys:
        ``overall_accuracy``, ``kappa``, ``confusion_matrix`` (DataFrame),
        ``producers_accuracy``, ``users_accuracy``.
    """
    from sklearn.metrics import (  # type: ignore
        accuracy_score,
        cohen_kappa_score,
        confusion_matrix,
    )

    labels = sorted(np.unique(np.concatenate([y_true, y_pred])))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    oa = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)

    pa = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)  # row sums (reference)
    ua = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)  # col sums (predicted)

    names = class_names if class_names is not None else [str(l) for l in labels]
    cm_df = pd.DataFrame(cm, index=names[: len(labels)], columns=names[: len(labels)])

    result = {
        "overall_accuracy": float(oa),
        "kappa": float(kappa),
        "confusion_matrix": cm_df,
        "producers_accuracy": dict(zip(names, pa.tolist())),
        "users_accuracy": dict(zip(names, ua.tolist())),
    }
    logger.info("Accuracy — OA: %.3f, Kappa: %.3f", oa, kappa)
    return result


def save_accuracy_report(accuracy_dict: Dict, out_path: Path) -> None:
    """Write a formatted accuracy report text file.

    Parameters
    ----------
    accuracy_dict:
        Output of :func:`compute_accuracy`.
    out_path:
        Path to the output .txt file.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "=" * 60,
        "LULC CLASSIFICATION ACCURACY REPORT",
        "=" * 60,
        f"Overall Accuracy : {accuracy_dict['overall_accuracy']:.4f}",
        f"Kappa Coefficient: {accuracy_dict['kappa']:.4f}",
        "",
        "Producer's Accuracy (Recall per class):",
    ]
    for cls, val in accuracy_dict["producers_accuracy"].items():
        lines.append(f"  {cls:20s}: {val:.4f}")
    lines += ["", "User's Accuracy (Precision per class):"]
    for cls, val in accuracy_dict["users_accuracy"].items():
        lines.append(f"  {cls:20s}: {val:.4f}")
    lines += ["", "Confusion Matrix:", accuracy_dict["confusion_matrix"].to_string()]

    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Accuracy report saved → %s", out_path.name)


# ---------------------------------------------------------------------------
# Change detection
# ---------------------------------------------------------------------------


def compute_change_map(
    classified_2013_path: Path,
    classified_2023_path: Path,
    out_path: Path,
) -> None:
    """Generate a change-encoded raster: change_code = class_2013 * 10 + class_2023.

    Parameters
    ----------
    classified_2013_path:
        Classified raster for 2013.
    classified_2023_path:
        Classified raster for 2023.
    out_path:
        Output change-code raster.
    """
    import rasterio  # type: ignore

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(classified_2013_path) as src13:
        cls13 = src13.read(1).astype("int16")
        profile = src13.profile.copy()
        nd = src13.nodata or 0

    with rasterio.open(classified_2023_path) as src23:
        cls23 = src23.read(1).astype("int16")

    change = np.where((cls13 == nd) | (cls23 == nd), nd, cls13 * 10 + cls23).astype("int16")
    profile.update({"count": 1, "dtype": "int16", "nodata": nd})

    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(change, 1)

    logger.info("Change map written → %s", out_path.name)


def compute_transition_matrix(
    classified_2013_path: Path,
    classified_2023_path: Path,
    class_names: List[str] | None = None,
) -> pd.DataFrame:
    """Compute the LULC transition matrix (area in km²).

    Parameters
    ----------
    classified_2013_path:
        Classified raster for 2013.
    classified_2023_path:
        Classified raster for 2023.
    class_names:
        Ordered list of class name strings.

    Returns
    -------
    pd.DataFrame
        Rows = 2013 class, Columns = 2023 class, values = area in km².
    """
    import rasterio  # type: ignore

    names = class_names or CLASS_NAMES

    with rasterio.open(classified_2013_path) as src13:
        cls13 = src13.read(1).flatten().astype("int")
        res = src13.res  # (y_res, x_res)
        nodata13 = src13.nodata or 0

    with rasterio.open(classified_2023_path) as src23:
        cls23 = src23.read(1).flatten().astype("int")
        nodata23 = src23.nodata or 0

    pixel_area_km2 = (abs(res[0]) * abs(res[1])) / 1e6

    valid = (cls13 != int(nodata13)) & (cls23 != int(nodata23))
    cls13, cls23 = cls13[valid], cls23[valid]

    n = len(names)
    matrix = np.zeros((n, n), dtype="float64")

    for i, from_id in enumerate(CLASS_IDS[:n]):
        for j, to_id in enumerate(CLASS_IDS[:n]):
            count = np.sum((cls13 == from_id) & (cls23 == to_id))
            matrix[i, j] = count * pixel_area_km2

    df = pd.DataFrame(matrix, index=names[:n], columns=names[:n])
    logger.info("Transition matrix computed (km²).")
    return df


def compute_area_stats(
    classified_2013_path: Path,
    classified_2023_path: Path,
    class_names: List[str] | None = None,
    res_m: int = 30,
) -> pd.DataFrame:
    """Compute class areas (km²) for both years and net change.

    Parameters
    ----------
    classified_2013_path:
        Classified raster for 2013.
    classified_2023_path:
        Classified raster for 2023.
    class_names:
        Ordered class name list.
    res_m:
        Pixel resolution in metres (to override raster metadata if needed).

    Returns
    -------
    pd.DataFrame
        Columns: Class, Area_2013_km2, Area_2023_km2, Net_Change_km2.
    """
    import rasterio  # type: ignore

    names = class_names or CLASS_NAMES
    pixel_area_km2 = (res_m * res_m) / 1e6

    rows = []
    with rasterio.open(classified_2013_path) as s13, rasterio.open(classified_2023_path) as s23:
        cls13 = s13.read(1)
        cls23 = s23.read(1)
        nd13 = int(s13.nodata or 0)
        nd23 = int(s23.nodata or 0)

    for cid, cname in zip(CLASS_IDS[:len(names)], names):
        a13 = float(np.sum((cls13 == cid) & (cls13 != nd13)) * pixel_area_km2)
        a23 = float(np.sum((cls23 == cid) & (cls23 != nd23)) * pixel_area_km2)
        rows.append({"Class": cname, "Area_2013_km2": a13, "Area_2023_km2": a23, "Net_Change_km2": a23 - a13})

    df = pd.DataFrame(rows)
    logger.info("Area statistics computed for %d classes.", len(rows))
    return df
