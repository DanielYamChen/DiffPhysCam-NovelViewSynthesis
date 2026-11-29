#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Paired comparisons between configurations, from the per-image CSVs written by calc_metrics.py

Every configuration is scored on the same test images, so a difference between two configurations is judged from
the per-image difference d_k = m_A,k - m_B,k on the same image, not by comparing two separate CI half-widths.

For each contrast A - B and each metric (PSNR, SSIM, LPIPS) the 95% CI of the mean difference mean(d) over the n
images is computed twice:
  1. images independent: t-interval over the n per-image differences (df = n - 1)
  2. pose-clustered: cluster-robust SE with the images grouped by camera pose (pose ID from calc_metrics.py: the
     nominal viewpoint (polar, azi) from the image name), P poses,
       SE = (1 / n) * sqrt( P / (P - 1) * sum_g ( sum_{k in g} (d_k - mean(d)) )^2 ),  half-width = t_{0.975, P-1} * SE;
     optionally (--n_boot > 0) also a cluster bootstrap: the P poses are resampled with replacement, all images of a
     drawn pose are kept, and mean(d) over the drawn images is recomputed (percentile interval)
Both CIs are centered on the same mean(d) over the images.

Default contrasts:
  full - wo_defocus, full - wo_camera (NVDiffRecMC), wo_defocus - wo_camera (the exposure layers alone),
  full - wo_expsr, and for real scenes also full (Gaussian) - full (Uniform).
For real scenes "full" and "wo_expsr" mean the Gaussian defocus kernel.

@author: Bo-Hsun Chen
"""

import argparse
import csv
import os
import numpy as np
from scipy import stats

parser = argparse.ArgumentParser(description='paired_metrics')
parser.add_argument('--scene', required=True, type=str,
                    help="RealScene01, RealScene02, SimScene01, SimScene02, SimScene03")
parser.add_argument('--csv_dir', type=str, default="../../DiffPhysCam_Data/NovelViewSynthesis_Output/metrics_csv/",
                    help="folder of the per-image CSVs from calc_metrics.py")
parser.add_argument('--contrasts', type=str, nargs='+', default=None,
                    help="contrasts as A:B with configuration names as in the CSV file names, "
                         "e.g. full_defocus_gaussian:wo_defocus (default: the list in the docstring)")
parser.add_argument('--n_boot', type=int, default=0,
                    help="number of cluster-bootstrap resamples over poses (0 = off)")
parser.add_argument('--seed', type=int, default=1234)
parser.add_argument('--out_csv', type=str, default=None,
                    help="write the results table to this CSV (default: <csv_dir>/<scene>_paired.csv)")
args = parser.parse_args()

scene = args.scene
metrics = ["PSNR", "SSIM", "LPIPS"]

if (args.contrasts is not None):
    contrasts = [tuple(c.split(':')) for c in args.contrasts]
elif (scene[:9] == "RealScene"):
    contrasts = [
        ("full_defocus_gaussian", "wo_defocus"),
        ("full_defocus_gaussian", "wo_camera"),
        ("wo_defocus", "wo_camera"),
        ("full_defocus_gaussian", "wo_expsr_defocus_gaussian"),
        ("full_defocus_gaussian", "full_defocus_uniform"),
    ]
else:
    contrasts = [
        ("full", "wo_defocus"),
        ("full", "wo_camera"),
        ("wo_defocus", "wo_camera"),
        ("full", "wo_expsr"),
    ]


def load_csv(config):
    path = os.path.join(args.csv_dir, f"{scene}_{config}.csv")
    with open(path, newline='') as csv_file:
        rows = list(csv.DictReader(csv_file))
    return {row["img_name"]: row for row in rows}


def cluster_robust_ci_95(values, groups):
    data = np.asarray(values, dtype=np.float64)
    unique_groups = np.unique(groups)
    G = unique_groups.size
    mean = float(np.mean(data))
    if G < 2:
        return mean, np.nan, G
    group_sums = np.array([np.sum(data[groups == g] - mean) for g in unique_groups])
    se = np.sqrt(G / (G - 1) * np.sum(group_sums ** 2)) / data.size
    return mean, float(stats.t.ppf(0.975, df=G - 1) * se), G


def t_ci_95(values):
    data = np.asarray(values, dtype=np.float64)
    n = data.size
    mean = float(np.mean(data))
    half = float(stats.t.ppf(0.975, df=n - 1) * np.std(data, ddof=1) / np.sqrt(n)) if n >= 2 else np.nan
    return mean, half, n


rng = np.random.default_rng(args.seed)
results = []
for A, B in contrasts:
    rows_A, rows_B = load_csv(A), load_csv(B)
    names = sorted(set(rows_A) & set(rows_B))
    assert len(names) == len(rows_A) == len(rows_B), \
        f"{A} and {B} were not scored on the same images ({len(rows_A)}, {len(rows_B)}, {len(names)} shared)"
    poses = np.array([int(rows_A[nm]["pose_id"]) for nm in names])
    assert all(int(rows_B[nm]["pose_id"]) == p for nm, p in zip(names, poses)), "pose IDs differ between the CSVs"
    unique_poses = np.unique(poses)

    print(f"\n{scene}: {A} - {B}   (n = {len(names)} images, P = {unique_poses.size} poses)")
    for metric in metrics:
        d = np.array([float(rows_A[nm][metric]) - float(rows_B[nm][metric]) for nm in names])
        if not np.all(np.isfinite(d)):
            print(f"  {metric}: non-finite differences, skipped")
            continue
        mean, half, n = t_ci_95(d)
        _, pose_half, P = cluster_robust_ci_95(d, poses)

        line = (f"  {metric:<6} mean d = {mean:+.4f}; images indep.: [{mean - half:+.4f}, {mean + half:+.4f}]; "
                f"pose-clustered (cluster-robust): [{mean - pose_half:+.4f}, {mean + pose_half:+.4f}]")
        result = {
            "scene": scene, "A": A, "B": B, "metric": metric, "n_images": n, "n_poses": P,
            "mean_d": mean, "ci_indep_lo": mean - half, "ci_indep_hi": mean + half,
            "ci_pose_cr_lo": mean - pose_half, "ci_pose_cr_hi": mean + pose_half,
            "frac_images_A_greater": float(np.mean(d > 0)),
        }
        if (args.n_boot > 0):
            ## cluster bootstrap: resample poses, keep all images of each drawn pose, mean over the drawn images
            pose_sums = np.array([np.sum(d[poses == p]) for p in unique_poses])
            pose_counts = np.array([np.sum(poses == p) for p in unique_poses])
            draws = rng.integers(0, P, size=(args.n_boot, P))
            boot = pose_sums[draws].sum(axis=1) / pose_counts[draws].sum(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            line += f"; pose bootstrap: [{lo:+.4f}, {hi:+.4f}]"
            result.update({"ci_pose_boot_lo": lo, "ci_pose_boot_hi": hi})
        print(line)
        results.append(result)

out_csv = args.out_csv if args.out_csv is not None else os.path.join(args.csv_dir, f"{scene}_paired.csv")
fieldnames = list(dict.fromkeys(k for r in results for k in r))
with open(out_csv, 'w', newline='') as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)
print(f"\nresults: {os.path.abspath(out_csv)}")
print("d = A - B: higher is better for PSNR and SSIM, lower is better for LPIPS.")
