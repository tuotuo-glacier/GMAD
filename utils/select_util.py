# -*- coding: utf-8 -*-
"""
utils/select_util.py
- Unified frequency residual construction (fftshift aligned)
- Adaptive band-pass with r_peak by maximum positive residual (not min diff)
- Optional DC suppression near origin in frequency plane
- Fixed-band ring mask builder
- Patch scoring and quota-based selection
"""

import numpy as np
from numpy.fft import fft2, fftshift

# ---------------- step1： two kinds of Ddiff for compare ----------------
def make_frequency_residual(img1, img2, mode="fourier_first", eps=1e-8):
    """
    EN: Build a log-magnitude residual spectrum (fftshift aligned).
        mode:
          - residual_first:  residual in space -> FFT -> log|.| (2D)
          - fourier_first:   per-band FFTs, subtract in frequency, accumulate -> log|.|
    CN: 构造对数幅度频谱残差（统一做 fftshift）。
        mode:
          - residual_first:  空间残差 -> FFT -> 对数幅度
          - fourier_first:   逐通道做 FFT 相减，累加幅度后取对数
    """
    if img1.ndim == 2:
        img1 = img1[..., None]
    if img2.ndim == 2:
        img2 = img2[..., None]

    if mode == "residual_first":
        diff2d = np.max(np.abs(img1 - img2), axis=2)
        F = fft2(diff2d)
        F = fftshift(F)  # DC on the center
        D = np.log(np.abs(F) + eps)
        return D


    C = img1.shape[2]
    acc = None
    for c in range(C):
        F1 = fftshift(fft2(img1[..., c]))
        F2 = fftshift(fft2(img2[..., c]))
        R = F1 - F2
        mag = np.abs(R)
        acc = mag if acc is None else (acc + mag)
    D = np.log(acc + eps)
    return D


# ---------------- step 2: calculate RAPS, r_peak and get band mask ----------------
def adaptive_bandpass_from_diff_spectrum_with_details(
    D, rmin_ratio=0.2, rmax_ratio=0.9, width_ratio=0.1, dc_suppress_radius=1
):
    """
    EN:
    - Compute RAPS in linear domain from exp(D).
    - Fit power-law baseline in log-log on [i0:i1).
    - r_peak is argmax of positive residual (Rs - baseline).
    - Build ring band [r1, r2] around r_peak with width_ratio.
    - Suppress DC neighborhood by zeroing radius < dc_suppress_radius.
    Return: band, (r1, r2, r_peak), radial_mean_curve(Rs), details
    details: i0,i1,xr,yr,yhat,r_vec,Rs,k_peak,r1,r2,center

    CN:
    - RAPS 用线性域平均（对 exp(D)），拟合在 log-log 空间。
    - r_peak 取正残差最大点（非差值最小）。
    - 以 width_ratio 确定环带宽度，抑制 DC 邻域。
    """
    H, W = D.shape
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    y, x = np.indices((H, W))
    rr = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)

    # RAPS in linear domain
    P = np.exp(D)
    r_int = rr.astype(np.int32)
    radial_sum = np.bincount(r_int.ravel(), P.ravel())
    radial_cnt = np.bincount(r_int.ravel())
    Rs = radial_sum / np.maximum(radial_cnt, 1)
    n = len(Rs)
    r_vec = np.arange(n) + 1.0  # avoid log(0)

    # fit window in mid-high freq
    i0 = max(int(n * rmin_ratio), 1)
    i1 = min(int(n * rmax_ratio), n - 1)

    # power-law fit: log(Rs) ~ a + b*log(r)
    xr = np.log(r_vec[i0:i1])
    yr = np.log(np.maximum(Rs[i0:i1], 1e-12))
    A = np.vstack([np.ones_like(xr), xr]).T
    beta, *_ = np.linalg.lstsq(A, yr, rcond=None)
    yhat = beta[0] + beta[1] * xr  # log baseline
    baseline = np.exp(yhat)        # linear baseline

    # r_peak by maximum positive residual
    resid = np.maximum(Rs[i0:i1] - baseline, 0.0)
    k_peak_local = int(np.argmax(resid))
    k_peak = i0 + k_peak_local
    r_peak = int(k_peak)

    # ring width
    delta = max(int(r_peak * width_ratio), 1)
    r1 = int(max(r_peak - delta, i0))
    r2 = int(min(r_peak + delta, i1))

    # band mask + DC suppression
    band = ((rr >= r1) & (rr <= r2)).astype(np.float32)
    if dc_suppress_radius > 0:
        band[rr < dc_suppress_radius] = 0.0

    details = {
        "i0": i0, "i1": i1, "xr": xr, "yr": yr, "yhat": yhat,
        "r_vec": r_vec, "Rs": Rs, "k_peak": k_peak, "r1": r1, "r2": r2,
        "center": (cy, cx)
    }
    return band, (r1, r2, r_peak), Rs, details

# ---------------- step 2: calculate RAPS, r_peak and get band mask ----------------

# =========================
# Fixed ring mask builder
# =========================
def build_ring_mask_fixed(shape, r1, r2):
    """
    EN: Build a ring mask for a spectrum of given shape, centered at fftshift center.
    CN: 根据给定 r1 r2 为频谱构建环带掩模（中心为 fftshift 中心）。
    """
    H, W = shape
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    y, x = np.indices((H, W))
    rr = np.sqrt((y - cy) ** 2 + (x - cx) ** 2)
    return ((rr >= r1) & (rr <= r2)).astype(np.float32)

# ---------------- step 3: Score a patch given Dfreq and threshold Tvar ----------------
def score_patch_map(Dfreq_patch, Tvar, mode='sum'):
    m = (Dfreq_patch > Tvar)
    if mode == 'sum':
        return float(m.sum())
    return float(m.mean())

# ---------------- step 4: Quota-based selection ----------------
def select_items_by_quota(scores, image_ids, Q=0, q_min_per_image=1):
    """
    EN:
    - scores: 1D array of float
    - image_ids: 1D array of hashables (same length)
    - q_min_per_image: minimum items per image
    - Q: global cap (0 => no cap)
    Return: list of selected indices
    CN:
    - 名额制选择：先保证每张图像至少 q_min_per_image，再按全局分数降序补齐到 Q；
      若 Q=0，则仅执行“每图最少名额”策略。
    """
    scores = np.asarray(scores, dtype=float)
    image_ids = np.asarray(image_ids)
    N = len(scores)
    idx_all = np.arange(N)

    selected = []
    # per-image floor
    for uid in np.unique(image_ids):
        mask = (image_ids == uid)
        cand = idx_all[mask]
        ord_local = cand[np.argsort(-scores[mask])]
        take = ord_local[:min(q_min_per_image, len(ord_local))]
        selected.extend(take.tolist())

    if Q > 0:
        remain = np.setdiff1d(idx_all, np.asarray(selected), assume_unique=False)
        order_remain = remain[np.argsort(-scores[remain])]
        need = max(0, Q - len(selected))
        selected.extend(order_remain[:need].tolist())

    return selected
