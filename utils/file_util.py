# -*- coding: utf-8 -*-
"""
utils/file_util.py
Common filesystem & logging & plotting utilities used across detect scripts.
This file defines:
- ensure_dir
- setup_logger
- save_array_image (1D -> line plot; 2D -> image)
- append_csv_row
- dump_json
- parse_patch_name
- safe_copy
- save_gt_out_pair (GT/OUT pair visualization)
- save_raps_with_fit (RAPS and power-law fit on the same figure)
"""

import os
import re
import csv
import json
import shutil
import logging
import numpy as np
import matplotlib.pyplot as plt


# ---------------- FS helpers ----------------
def ensure_dir(path):
    """Create directory if not exists."""
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def safe_copy(src_path, dst_dir):
    """Copy a file into a directory, creating the directory if needed."""
    ensure_dir(dst_dir)
    if os.path.isfile(src_path):
        shutil.copy2(src_path, os.path.join(dst_dir, os.path.basename(src_path)))


# ---------------- Logging ----------------
def setup_logger(log_root, dataset_name, level=logging.INFO):
    """
    Create a logger that writes both to console and to a rotating file under log_root.
    """
    ensure_dir(log_root)
    logger = logging.getLogger(f"detect_{dataset_name}")
    logger.setLevel(level)
    # avoid duplicate handlers in interactive runs
    if logger.handlers:
        return logger

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    # console
    sh = logging.StreamHandler()
    sh.setLevel(level); sh.setFormatter(fmt)
    logger.addHandler(sh)
    # file
    log_path = os.path.join(log_root, f"{dataset_name}.log")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(level); fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


# ---------------- CSV / JSON ----------------
def append_csv_row(csv_path, header, row):
    """
    Append one row to a csv file. If file not exists, write header first.
    """
    ensure_dir(os.path.dirname(csv_path))
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, 'a', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header)
        w.writerow(row)

def dump_json(json_path, obj):
    """Dump obj to json_path with UTF-8 encoding."""
    ensure_dir(os.path.dirname(json_path))
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ---------------- Name parsing ----------------
def parse_patch_name(name_stem):
    """
    Try to parse a patch name into (base, kind, row, col).
    Assumptions:
      - 'out' or 'target' appears as a token
      - last two integer-like tokens correspond to row/col
    Examples:
      foo_bar_out_12_34  -> base='foo_bar', kind='out', row=12, col=34
      sceneA_target_3_7  -> base='sceneA', kind='target', row=3,  col=7
    Returns:
      (base, kind, row, col) or (None, None, None, None) if not parsable
    """
    stem = os.path.basename(name_stem)
    tokens = re.split(r'[_\-\.]+', stem)
    # find kind
    kind = None
    if 'out' in tokens:
        kind = 'out'
    elif 'target' in tokens:
        kind = 'target'
    # find last two ints
    ints = [int(t) for t in tokens if t.isdigit()]
    if kind is None or len(ints) < 2:
        return None, None, None, None
    row, col = ints[-2], ints[-1]
    # base = tokens up to 'out'/'target'
    try:
        kpos = tokens.index(kind)
        base_tokens = tokens[:kpos]
    except Exception:
        # fallback: remove trailing numbers
        base_tokens = [t for t in tokens if not t.isdigit()]
        if kind in base_tokens:
            base_tokens.remove(kind)
    base = "_".join(base_tokens) if base_tokens else None
    return base, kind, row, col


# ---------------- Simple image saving ----------------
def save_array_image(dst_path, arr):
    """
    Save array to image:
      - 1D: line plot
      - 2D: gray image
      - 3D: RGB image (assume [H,W,3] in 0..1 or 0..255)
    """
    ensure_dir(os.path.dirname(dst_path))
    plt.figure(figsize=(6, 4))
    if arr.ndim == 1:
        plt.plot(arr)
        plt.xlabel("Index"); plt.ylabel("Value")
        plt.tight_layout()
        plt.savefig(dst_path); plt.close()
        return
    if arr.ndim == 2:
        vmin, vmax = float(np.min(arr)), float(np.max(arr))
        if np.isclose(vmin, vmax):
            vmax = vmin + 1e-6
        plt.imshow(arr, cmap='gray', vmin=vmin, vmax=vmax)
        plt.axis('off'); plt.tight_layout()
        plt.savefig(dst_path); plt.close()
        return
    if arr.ndim == 3 and arr.shape[2] == 3:
        # auto-scale if needed
        a = arr.astype(np.float32)
        if a.max() > 1.0:
            a = a / 255.0
        plt.imshow(np.clip(a, 0, 1))
        plt.axis('off'); plt.tight_layout()
        plt.savefig(dst_path); plt.close()
        return
    # fallback: save 2D via first channel
    a2 = arr[..., 0] if arr.ndim >= 2 else np.asarray(arr)
    plt.imshow(a2, cmap='gray'); plt.axis('off'); plt.tight_layout()
    plt.savefig(dst_path); plt.close()


# ---------------- GT/OUT pair figure ----------------
def save_gt_out_pair(dst_dir, image_stem, gt_rgb, out_rgb):
    """
    Save GT and OUT RGB images side by side for visual comparison.
    """
    ensure_dir(dst_dir)
    fig, axs = plt.subplots(1, 2, figsize=(8, 4))
    axs[0].imshow(np.clip(gt_rgb.astype(np.float32) / (255.0 if gt_rgb.max() > 1.0 else 1.0), 0, 1))
    axs[0].set_title("GT");  axs[0].axis('off')
    axs[1].imshow(np.clip(out_rgb.astype(np.float32) / (255.0 if out_rgb.max() > 1.0 else 1.0), 0, 1))
    axs[1].set_title("OUT"); axs[1].axis('off')
    fig.tight_layout()
    fig.savefig(os.path.join(dst_dir, f"{image_stem}_gt_out.png"))
    plt.close(fig)


# ---------------- RAPS + fitted baseline in one figure ----------------
def save_raps_with_fit(dst_path, r_vec, RAPS, i0, i1, yhat, r1=None, r2=None, r_peak=None, logy=True):
    """
    Plot radially averaged power spectrum (RAPS) and power-law fit on the same figure.
    - r_vec: 1D radii indices
    - RAPS:  1D mean power per radius (linear domain)
    - i0,i1: fit window [i0, i1) in r_vec indices
    - yhat:  fitted log-baseline on r_vec[i0:i1]
    - r1,r2,r_peak: optional vertical markers
    """
    ensure_dir(os.path.dirname(dst_path))
    plt.figure(figsize=(6, 4))
    if logy:
        plt.semilogy(r_vec, np.maximum(RAPS, 1e-12), label="RAPS");
        plt.semilogy(r_vec[i0:i1], np.exp(yhat), label="Power-law fit", linestyle="--")
    else:
        plt.plot(r_vec, RAPS, label="RAPS")
        plt.plot(r_vec[i0:i1], np.exp(yhat), label="Power-law fit", linestyle="--")
    if r_peak is not None:
        plt.axvline(r_peak, color='k', linestyle=':', label="r_peak")
    if r1 is not None:
        plt.axvline(r1, color='g', linestyle=':', label="r1")
    if r2 is not None:
        plt.axvline(r2, color='r', linestyle=':', label="r2")
    plt.xlabel("Radius (frequency index)")
    plt.ylabel("Mean power (log)" if logy else "Mean power")
    plt.legend()
    plt.tight_layout()
    plt.savefig(dst_path)
    plt.close()
