# -*- coding: utf-8 -*-

import os
import json
import numpy as np
import matplotlib.pyplot as plt

from utils.demosaic import loadCube, get_filename, load_img
from dataset.data_info import get_data_min_max
from utils.select_util import (
    make_frequency_residual,
    adaptive_bandpass_from_diff_spectrum_with_details
)

# ---------------- Normalization (consistent with main pipeline) ----------------
def linear_norm(data, dataset_name):
    data_min, data_max = get_data_min_max(dataset_name)
    data_min = np.array(data_min, dtype=data.dtype).reshape(1, 1, -1)
    data_max = np.array(data_max, dtype=data.dtype).reshape(1, 1, -1)
    safe_den = np.maximum(data_max - data_min, 1e-10)
    return (data - data_min) / safe_den

# ---------------- Histogram helpers ----------------
def accumulate_histogram(Dfreq, bins=256, value_range=None):
    vmin = float(np.min(Dfreq))
    vmax = float(np.max(Dfreq))
    if value_range is None:
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-6
        value_range = (vmin, vmax)
    hist, bin_edges = np.histogram(Dfreq.ravel(), bins=bins, range=value_range)
    return hist.astype(np.int64), bin_edges, value_range

def merge_hist(global_hist, local_hist):
    if global_hist is None:
        return local_hist.copy()
    return (global_hist + local_hist).astype(np.int64)

def otsu_from_hist(hist, bin_edges):
    """Otsu threshold computed from a pre-binned histogram."""
    hist = hist.astype(np.float64)
    total = hist.sum()
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    if total <= 0:
        return float(np.median(centers))
    prob = hist / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(len(prob)))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega) + 1e-12
    sigma_b2 = (mu_t * omega - mu) ** 2 / denom
    sigma_b2[(omega <= 1e-12) | (omega >= 1 - 1e-12)] = 0.0
    t_idx = int(np.argmax(sigma_b2))
    return float(centers[t_idx])

# ---------------- Main warm-up per dataset & mode ----------------
def compute_dataset_band_and_Tvar(dataset_name, img1_root, img2_root, ext1, ext2,
                                  mode="fourier_first", bins=256,
                                  rmin_ratio=0.2, rmax_ratio=0.9, width_ratio=0.1,
                                  save_fig_dir=None):
    """
    For the whole dataset, collect per-image (r1_i, r2_i, r_peak_i) and pool
        band-passed pixels to build a global histogram. Return dataset-fixed
        r1,r2,r_peak (medians) and Tvar (global Otsu).
    """
    name_list = get_filename(img2_root, ext2)
    global_hist, global_edges, global_range = None, None, None
    r1_list, r2_list, rpk_list = [], [], []

    for image_name in name_list:
        if 'target' in image_name:
            continue
        image_name_GT = image_name.replace("out", "target")
        img1_path = os.path.join(img1_root, image_name_GT + ext1)
        img2_path = os.path.join(img2_root, image_name + ext2)

        # load cubes
        if ext1 in ('.tiff', '.tif'):
            img1 = load_img(img1_path).astype(np.float32)
        elif ext1 == '.mat':
            img1 = loadCube(img1_path)[0].astype(np.float32)
        else:
            continue

        if ext2 in ('.tiff', '.tif'):
            img2 = load_img(img2_path).astype(np.float32)
        elif ext2 == '.mat':
            img2 = loadCube(img2_path)[0].astype(np.float32)
        else:
            continue

        # Align shapes and normalize like main pipeline (important for consistency)
        H, W, C = img2.shape
        img1 = img1[0:H, 0:W, :]
        img2 = img2 / 255.0
        img1 = linear_norm(img1, dataset_name)
        img2 = linear_norm(img2, dataset_name)
        img1 = img1 * 255.0
        img2 = img2 * 255.0

        # frequency residual & adaptive band (per-image)
        D = make_frequency_residual(img1, img2, mode=mode)
        band, (r1_i, r2_i, rpk_i), radial, details = adaptive_bandpass_from_diff_spectrum_with_details(
            D, rmin_ratio=rmin_ratio, rmax_ratio=rmax_ratio, width_ratio=width_ratio, dc_suppress_radius=1
        )
        r1_list.append(r1_i)
        r2_list.append(r2_i)
        rpk_list.append(rpk_i)

        Dfreq = D * band
        # histogram with fixed global range
        if global_range is None:
            vmin = float(np.min(Dfreq))
            vmax = float(np.max(Dfreq))
            if np.isclose(vmin, vmax):
                vmax = vmin + 1e-6
            global_range = (vmin, vmax)
        local_hist, edges, _ = accumulate_histogram(Dfreq, bins=bins, value_range=global_range)
        global_hist = merge_hist(global_hist, local_hist)
        global_edges = edges

    # dataset-fixed band = medians (robust to outliers)
    r1 = int(np.median(r1_list)) if len(r1_list) else 0
    r2 = int(np.median(r2_list)) if len(r2_list) else 0
    r_peak = int(np.median(rpk_list)) if len(rpk_list) else 0

    # dataset-fixed Tvar by Otsu on pooled histogram
    if global_hist is None or global_edges is None:
        Tvar = 0.0
    else:
        Tvar = otsu_from_hist(global_hist, global_edges)

    # optional figure of pooled histogram
    if save_fig_dir is not None and (global_hist is not None):
        os.makedirs(save_fig_dir, exist_ok=True)
        centers = 0.5 * (global_edges[:-1] + global_edges[1:])
        plt.figure()
        plt.plot(centers, global_hist)
        plt.axvline(Tvar, linestyle='--', label=f"Otsu T={Tvar:.4f}")
        plt.legend()
        plt.title(f"{dataset_name}: global hist ({mode})")
        plt.tight_layout()
        plt.savefig(os.path.join(save_fig_dir, f"{dataset_name}_hist_{mode}.png"))
        plt.close()

    return {
        "dataset": dataset_name,
        "mode": mode,
        "r1": r1,
        "r2": r2,
        "r_peak": r_peak,
        "Tvar": float(Tvar)
    }

def build_band_Tvar_for_datasets(dataset_specs, mode="fourier_first",
                                 bins=256, rmin_ratio=0.2, rmax_ratio=0.9, width_ratio=0.1,
                                 save_json_path=None, save_fig_root=None):
    """
    Run compute_dataset_band_and_Tvar for multiple datasets.
    dataset_specs: list of dicts with keys {dataset_name,img1_root,img2_root,ext1,ext2}
    Return: dict {dataset_name: {r1,r2,r_peak,Tvar}}
    """
    tmap = {}
    for spec in dataset_specs:
        ds = spec["dataset_name"]
        fig_dir = os.path.join(save_fig_root, ds) if save_fig_root else None
        stats = compute_dataset_band_and_Tvar(
            ds, spec["img1_root"], spec["img2_root"], spec["ext1"], spec["ext2"],
            mode=mode, bins=bins, rmin_ratio=rmin_ratio, rmax_ratio=rmax_ratio,
            width_ratio=width_ratio, save_fig_dir=fig_dir
        )
        tmap[ds] = stats
    if save_json_path:
        os.makedirs(os.path.dirname(save_json_path), exist_ok=True)
        with open(save_json_path, "w", encoding="utf-8") as f:
            json.dump(tmap, f, indent=2, ensure_ascii=False)
    return tmap


# ---------------- Custom addition for global Tvar ----------------
def compute_global_Tvar_from_Dfreq_list(Dfreq_list, percentile=99.9):
    """
    Compute global Tvar using percentile of all Dfreq values in dataset.
    """
    all_vals = [D.ravel() for D in Dfreq_list if D is not None and D.size > 0]
    if not all_vals:
        return 0.0
    all_vals = np.concatenate(all_vals)
    return float(np.percentile(all_vals, percentile))
