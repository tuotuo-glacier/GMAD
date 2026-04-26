# -*- coding: utf-8 -*-


import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========== Project-specific imports ===========
from utils.demosaic import loadCube, get_filename, load_img
from dataset.data_info import get_data_min_max, selectBand2RGB
from utils.reckon import multi_psnr, multi_ssim

from utils.select_util import (
    make_frequency_residual,
    adaptive_bandpass_from_diff_spectrum_with_details,  # per-image adaptive ring
    build_ring_mask_fixed,
    score_patch_map, select_items_by_quota
)
from utils.file_util import (
    ensure_dir, setup_logger, dump_json,
    parse_patch_name, safe_copy, save_gt_out_pair, save_raps_with_fit
)


from utils.global_threshold import compute_global_Tvar_from_Dfreq_list  # global percentile Tvar


# ==================== Config ====================
ABLATION_MODE = "both"        # "both" | "residual_first" | "fourier_first"
MODES_TO_RUN  = ["residual_first", "fourier_first"] if ABLATION_MODE=="both" else [ABLATION_MODE]

PER_IMAGE_MIN = 4
GLOBAL_Q      = 320             # 0 => no global cap
DO_WARMUP     = True           # Warm-up 中计算 Tvar_global 与每图环带


FIXED_PARAMS = {
    "residual_first": {"r1": None, "r2": None, "r_peak": None, "Tvar": None},
    "fourier_first":  {"r1": None, "r2": None, "r_peak": None, "Tvar": None}
}

# 自适应频带拟合参数
R_RATIO_MIN = 0.05
R_RATIO_MAX = 0.95
WIDTH_RATIO = 0.35  # 环带半宽比例 / band half-width ratio

# Paths (edit to your environment)
img1_root = "/home/homesdb/jhluo/COMPARE/resubmit_result/MCAN+_pseudo_all_patches/"
img2_root = img1_root                                         
save_root = "/home/homesdb/jhluo/COMPARE/resubmit_detect/USD_MCAN_CATT/FIG/"
move_root = "/home/homesdb/jhluo/COMPARE/resubmit_detect/USD_MCAN_CATT/hardpatches/"
dataset_name = "CAVE_dip"
ext1 = ".mat"; ext2 = ".mat"


# ==================== Utilities ====================
def linear_norm(data, dataset_name):
    data_min, data_max = get_data_min_max(dataset_name)
    data_min = np.array(data_min, dtype=data.dtype).reshape(1, 1, -1)
    data_max = np.array(data_max, dtype=data.dtype).reshape(1, 1, -1)
    safe_den = np.maximum(data_max - data_min, 1e-10)
    return (data - data_min) / safe_den



def load_pair_and_normalize(image_name, img1_root, img2_root, ext1, ext2, dataset_name):
    """
    Read one GT/OUT pair, align shapes and normalize exactly as in the main pipeline.
        - Replace 'out' with 'target' to derive the GT name
        - Use loadCube for .mat else load_img
        - Follow pipeline: img2/255 -> linear_norm -> *255
    """
    # derive paths
    image_name_GT = image_name.replace("out", "target")
    img1_path = os.path.join(img1_root, image_name_GT + ext1)  # GT
    img2_path = os.path.join(img2_root, image_name + ext2)     # OUT

    # read GT
    if ext1 in ('.tiff', '.tif'):
        img1 = load_img(img1_path).astype(np.float32)
    elif ext1 == '.mat':
        img1 = loadCube(img1_path)[0].astype(np.float32)
    else:
        raise ValueError(f"Unsupported ext1: {ext1}")

    # read OUT
    if ext2 in ('.tiff', '.tif'):
        img2 = load_img(img2_path).astype(np.float32)
    elif ext2 == '.mat':
        img2 = loadCube(img2_path)[0].astype(np.float32)
    else:
        raise ValueError(f"Unsupported ext2: {ext2}")

    # if read 'CHW', convert to HWC
    print("img1.shape, img2.shape:", img1.shape, img2.shape)
    if img1.ndim == 3 and img1.shape[0] <= img1.shape[1] and img1.shape[0] < img1.shape[2]:
        img1 = np.transpose(img1, (1, 2, 0))
    if img2.ndim == 3 and img2.shape[0] <= img2.shape[1] and img2.shape[0] < img2.shape[2]:
        img2 = np.transpose(img2, (1, 2, 0))
        
    # shape align
    H, W, C = img2.shape
    img1 = img1[0:H, 0:W, :]

    # normalize exactly as pipeline
    img2 = img2 / 255.0
    img1 = linear_norm(img1, dataset_name)
    img2 = linear_norm(img2, dataset_name)
    img1 = img1 * 255.0
    img2 = img2 * 255.0

    return img1, img2, img1_path, img2_path


# ==================== Logger & Dirs ====================
ensure_dir(save_root); ensure_dir(move_root)
logger = setup_logger(os.path.join(save_root, "logs"), dataset_name)


# ==================== Warm-up ====================
name_list = get_filename(img2_root, ext2)

# 缓存：每图环带与全局阈值计算所需 Dfreq
per_image_band = {m: {} for m in MODES_TO_RUN}    # image_name -> (r1,r2,r_peak) per mode
Dfreq_for_global = {m: [] for m in MODES_TO_RUN}  # list of Dfreq per mode
Tvar_global_map = {m: 0.0 for m in MODES_TO_RUN}  # Tvar_global per mode

if DO_WARMUP:
    logger.info("[WARM-UP] Start computing per-image bands and collecting Dfreq for global Tvar ...")
    for image_name in name_list:
        if 'target' in image_name:
            continue

        #  parse tokens
        base, kind, r_idx, c_idx = parse_patch_name(image_name)
        if base is None or kind != 'out':
            logger.warning(f"[WARM-UP] Skip unmatched name: {image_name}")
            continue

        # ===== remove duplicate I/O code paths =====
        try:
            img1, img2, img1_path, img2_path = load_pair_and_normalize(
                image_name, img1_root, img2_root, ext1, ext2, dataset_name
            )
        except Exception as e:
            logger.error(f"[WARM-UP] load error for {image_name}: {e}")
            continue

        for mode in MODES_TO_RUN:
            D = make_frequency_residual(img1, img2, mode=mode)

            band, (r1_i, r2_i, rpk_i), _, _ = adaptive_bandpass_from_diff_spectrum_with_details(
                D, rmin_ratio=R_RATIO_MIN, rmax_ratio=R_RATIO_MAX, width_ratio=WIDTH_RATIO, dc_suppress_radius=1
            )
            per_image_band[mode][image_name] = (int(r1_i), int(r2_i), int(rpk_i))

            Dfreq = D * band
            Dfreq_for_global[mode].append(Dfreq)

    for mode in MODES_TO_RUN:
        Tvar_global_map[mode] = compute_global_Tvar_from_Dfreq_list(Dfreq_for_global[mode], percentile=99.9)
        logger.info(f"[WARM-UP] mode={mode} | Tvar_global={Tvar_global_map[mode]:.6f}")
else:
    for mode in MODES_TO_RUN:
        Tvar_global_map[mode] = float(FIXED_PARAMS[mode]["Tvar"] or 0.0)


dataset_fixed = {m: {"dataset": dataset_name, "mode": m, "Tvar_global": float(Tvar_global_map[m])}
                 for m in MODES_TO_RUN}
dump_json(os.path.join(save_root, "logs", f"{dataset_name}_global_tvar_and_notes.json"), dataset_fixed)


# ==================== Collectors & CSV definitions ====================
csv_header = ["image_name","base_id","row","col","mode","score","is_hard","Tvar","r1","r2","r_peak"]
csv_paths  = {m: os.path.join(save_root, f"{dataset_name}_artifact_scores_{m}.csv") for m in MODES_TO_RUN}
rows_per_mode = {m: [] for m in MODES_TO_RUN}

# Summary table
results = {'image_name': [], 'count': [], 'max': [], 'mean': [], 'psnr': [], 'ssim': []}

# Selection pools
records_per_mode   = {m: [] for m in MODES_TO_RUN}
scores_per_mode    = {m: [] for m in MODES_TO_RUN}
image_ids_per_mode = {m: [] for m in MODES_TO_RUN}


# ==================== Main pass ====================
logger.info("[MAIN] Start scoring patches with per-image bands and global Tvar ...")
for image_name in name_list:
    if 'target' in image_name:
        continue
    base, kind, r_idx, c_idx = parse_patch_name(image_name)
    if base is None or kind != 'out':
        logger.warning(f"[MAIN] Skip unmatched name: {image_name}")
        continue


    try:
        img1, img2, img1_path, img2_path = load_pair_and_normalize(
            image_name, img1_root, img2_root, ext1, ext2, dataset_name
        )
    except Exception as e:
        logger.error(f"[MAIN] load error for {image_name}: {e}")
        continue


    psnr = float(multi_psnr(img1/255.0, img2/255.0))
    ssim = float(multi_ssim(img1/255.0, img2/255.0))

    per_patch_score = {}  # mode -> (score,Dfreq,Tvar,r1,r2,r_peak,D_raw)
    for mode in MODES_TO_RUN:
        if image_name not in per_image_band[mode]:
            logger.warning(f"[MAIN] Missing band for {image_name} in mode={mode}; recompute adaptively.")
            D_tmp = make_frequency_residual(img1, img2, mode=mode)
            band_tmp, (r1_i, r2_i, rpk_i), _, _ = adaptive_bandpass_from_diff_spectrum_with_details(
                D_tmp, rmin_ratio=R_RATIO_MIN, rmax_ratio=R_RATIO_MAX, width_ratio=WIDTH_RATIO, dc_suppress_radius=1
            )
            per_image_band[mode][image_name] = (int(r1_i), int(r2_i), int(rpk_i))

        r1_i, r2_i, rpk_i = per_image_band[mode][image_name]

        D = make_frequency_residual(img1, img2, mode=mode)
        band = build_ring_mask_fixed(D.shape, r1_i, r2_i)
        Dfreq = D * band

        Tvar_g = float(Tvar_global_map[mode])
        score = float(score_patch_map(Dfreq, Tvar_g, mode='ratio'))
        per_patch_score[mode] = (score, Dfreq, Tvar_g, r1_i, r2_i, rpk_i, D)

        records_per_mode[mode].append({
            "image_name": image_name, "base": base, "row": int(r_idx), "col": int(c_idx),
            "img1_path": img1_path, "img2_path": img2_path, "score": score, "mode": mode
        })
        scores_per_mode[mode].append(score)
        image_ids_per_mode[mode].append(base)

        vis_dir = os.path.join(save_root, "vis", base, mode)
        ensure_dir(vis_dir)

        gt_rgb  = selectBand2RGB(img1, dataset_name)
        out_rgb = selectBand2RGB(img2, dataset_name)
        save_gt_out_pair(vis_dir, image_name, gt_rgb, out_rgb)

        D_raw = D.copy()
        Dvis = D_raw - np.percentile(D_raw, 50)  # center by median
        Dvis = np.clip(Dvis, 0, None)
        vmax = np.percentile(Dvis, 99.5)
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = Dvis.max() if (np.isfinite(Dvis.max()) and Dvis.max() > 0) else 1.0
        plt.imsave(os.path.join(vis_dir, f"{image_name}_D_raw.png"), Dvis, cmap='gray', vmin=0, vmax=vmax)
        plt.imsave(os.path.join(vis_dir, f"{image_name}_Dfreq.png"), Dfreq, cmap='gray')

        _, (_,_,_), raps, details = adaptive_bandpass_from_diff_spectrum_with_details(
            D_raw, R_RATIO_MIN, R_RATIO_MAX, WIDTH_RATIO
        )
        save_raps_with_fit(
            os.path.join(vis_dir, f"{image_name}_RAPS_fit.png"),
            details["r_vec"], details["Rs"], details["i0"], details["i1"], details["yhat"],
            r1=r1_i, r2=r2_i, r_peak=rpk_i, logy=True
        )

    for mode in MODES_TO_RUN:
        s, Df, Tv, r1m, r2m, rpkm, _ = per_patch_score[mode]
        rows_per_mode[mode].append([image_name, base, r_idx, c_idx, mode,
                                    f"{s:.8f}", None, f"{Tv:.8f}", r1m, r2m, rpkm])


    if "fourier_first" in per_patch_score:
        s, Df, Tv, r1f, r2f, rpkf, _ = per_patch_score["fourier_first"]
        mask = (Df > Tv)
        results['image_name'].append(image_name)
        results['count'].append(int(mask.sum()))
        results['max'].append(float(Df.max()))
        results['mean'].append(float(Df[mask].mean() if mask.any() else 0.0))
        results['psnr'].append(psnr)
        results['ssim'].append(ssim)


# ==================== Selection & moving ====================
selected_sets = {}
for mode in MODES_TO_RUN:
    scores = np.array(scores_per_mode[mode], dtype=float)
    ids    = np.array(image_ids_per_mode[mode])
    sel_idx = select_items_by_quota(
        scores=scores, image_ids=ids, Q=GLOBAL_Q, q_min_per_image=PER_IMAGE_MIN
    )
    selected_sets[mode] = set(sel_idx)
    logger.info(f"[SELECTION | {mode}] total={len(scores)}, selected={len(sel_idx)}")

    for k in sel_idx:
        rec = records_per_mode[mode][k]
        dst_dir = os.path.join(move_root, mode)
        ensure_dir(dst_dir)
        safe_copy(rec["img1_path"], dst_dir)


import csv
for mode in MODES_TO_RUN:
    rows = rows_per_mode[mode]
    sel  = selected_sets.get(mode, set())
    for i in range(len(rows)):
        rows[i][6] = 1 if i in sel else 0  # is_hard
    out_csv = csv_paths[mode]
    ensure_dir(os.path.dirname(out_csv))
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(csv_header); w.writerows(rows)
    logger.info(f"[WRITE] CSV saved: {out_csv}")


# ==================== Summary ====================
if len(results['image_name']) > 0:
    df = pd.DataFrame(data=results, index=range(1, len(results['image_name']) + 1))
    df.to_csv(os.path.join(save_root, '1_freqency_results.csv'))
logger.info(f"[DONE] Dataset={dataset_name}, rows={len(results['image_name'])}")
