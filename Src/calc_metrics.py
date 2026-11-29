#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Calculate PSNR, SSIM, and LPIPS metrics

PSNR follows Eq. 11 of the paper:
  1. both alpha channels are binarized with ONE threshold tau (--alpha_thresh, default 0.5)
  2. one evaluation mask Omega per image pair (--omega): the union of the predicted and the ground-truth
     foregrounds (default), or the ground-truth foreground only
  3. RGB is set to zero outside Omega in BOTH images and the alpha channel is dropped
  4. MSE = sum_{(i,j) in Omega} sum_{c in {R,G,B}} (y_ijc - y^_ijc)^2 / (3 |Omega|),  PSNR = -10 log10(MSE), peak = 1
  5. the reported value is the mean of the per-image PSNR over the test set

SSIM and LPIPS are computed on the full frame, on the same RGB images as PSNR: both images are set to zero
outside the same Omega. (The original submission set each image's background from its own alpha < 0.9; for the
mostly binary alpha of these data the two give identical images.)

The 95% CI of each mean (the mean of the per-image values) is printed twice:
  1. images independent: Student-t, SE = s / sqrt(n), df = n - 1
  2. pose-clustered: cluster-robust SE with the images grouped by camera pose (P poses),
       SE = (1 / n) * sqrt( P / (P - 1) * sum_g ( sum_{k in g} (x_k - mean) )^2 ),  half-width = t_{0.975, P-1} * SE
     The center is the same mean of the per-image values; only the half-width accounts for images of one pose being
     correlated. With equal numbers of images per pose this equals a t-interval over the pose means.
A pose is the nominal viewpoint (polar, azi) from the image name
"sun_<s>_polar_<p>_azi_<a>_U_<focus>_t_<time>.png": images at one camera position, which differ only in exposure,
focus or sun azimuth, are grouped together. (In the real scenes such images can have slightly different estimated
camera-to-world matrices, because they were captured in separate sessions.)

A per-image CSV (scene, configuration, image name, viewpoint, pose ID, PSNR, SSIM, LPIPS, |Omega|) is written for the paired
comparisons in paired_metrics.py.

@author: Bo-Hsun Chen
"""

from skimage.metrics import structural_similarity as ssim
import lpips
import json
import csv
import cv2
import os
import numpy as np
import torch
import argparse
from scipy import stats

############################
######## Parameters ########
############################

#### Parse arguments ####

parser = argparse.ArgumentParser(description='calc_metrics')
parser.add_argument(
    '--scene', required=True, type=str, default=None,
    help="for which scene: RealScene01, RealScene02, SimScene01, SimScene02, SimScene03",
)
parser.add_argument(
    '--cond', required=True, type=str, default=None,
    help="which condition of the scene: full, wo_expsr, wo_defocus, wo_camera",
)
parser.add_argument(
    '--defocus_type', type=str, default=None,
    help="which defocus type to run: gaussian, uniform"
)
parser.add_argument(
    '--alpha_thresh', type=float, default=0.5,
    help="one threshold tau that binarizes both alpha channels"
)
parser.add_argument(
    '--omega', type=str, default='union', choices=['union', 'gt'],
    help="evaluation mask Omega: union of predicted and ground-truth foregrounds, or ground truth only"
)
parser.add_argument(
    '--csv_dir', type=str, default="../../DiffPhysCam_Data/NovelViewSynthesis_Output/metrics_csv/",
    help="folder of the per-image CSV"
)

args = parser.parse_args()
scene = args.scene
cond = args.cond
defocus_type = args.defocus_type
alpha_thresh = args.alpha_thresh

#### Derived parameters ####
if (scene[:9] == "RealScene"):
    test_json_path = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{scene}/trnsfrms_and_configs_test_wo_ground.json"
elif (scene[:8] == "SimScene"):
    test_json_path = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{scene}/trnsfrms_and_configs_test.json"
elif (scene[:12] == "SimRealScene"):
    test_json_path = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{scene[3:]}/trnsfrms_and_configs_test_wo_ground.json"

if (scene[:12] == "SimRealScene"):
    gt_imgs_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{scene[3:]}/imgs_wo_ground/"
else:    
    gt_imgs_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{scene}/imgs_wo_ground/"

if ((scene[:9] == "RealScene") and (cond in ["full", "wo_expsr"])):
    synth_imgs_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Output/{scene}_{cond}_defocus_{defocus_type}/validate/"
elif (scene[:12] == "SimRealScene"):
    synth_imgs_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Data/{scene}/test_imgs_wo_ground_{cond}/"
else:
    synth_imgs_dir = f"../../DiffPhysCam_Data/NovelViewSynthesis_Output/{scene}_{cond}/validate/"

## configuration label, used only to name the per-image CSV
config = f"{cond}_defocus_{defocus_type}" if ((scene[:9] == "RealScene") and (cond in ["full", "wo_expsr"])) else cond
csv_path = os.path.join(args.csv_dir, f"{scene}_{config}.csv")

######################
######## MAIN ########
######################

LPIPS_loss_fn_vgg = lpips.LPIPS(net='vgg')
LPIPS_loss_fn_vgg.cuda()

with open(test_json_path) as json_file:
    test_json = json.load(json_file)

num_test_imgs = len(test_json["frames"])

## Pose ID: nominal viewpoint (polar, azi) from the image name, numbered by first appearance
pose_ids = dict()
def get_viewpoint(img_name):
    return "_".join(img_name.split('_')[2:6]) # sun_<s>_polar_<p>_azi_<a>_... -> polar_<p>_azi_<a>

def get_pose_id(img_name):
    key = get_viewpoint(img_name)
    if key not in pose_ids:
        pose_ids[key] = len(pose_ids)
    return pose_ids[key]


def load_rgba(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    assert img is not None and img.ndim == 3 and img.shape[2] == 4, f"expected an RGBA image: {path}"
    img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return img.astype(float) / np.iinfo(img.dtype).max


print(f"\nsynth_imgs_dir: {synth_imgs_dir}")
print(f"gt_imgs_dir: {gt_imgs_dir}\n")

rows = [] # per-image results
num_skipped_imgs = 0
for img_idx in range(num_test_imgs):
# for img_idx in [5]: # debug
    frame = test_json["frames"][str(img_idx)]
    img_name = frame["img_name"]

    ## Skip some images in RealScene02 that are just for defocus-blur effect visualization
    if (scene == "RealScene02" and img_name.startswith("sun_No")):
        num_skipped_imgs += 1
        print(f"[{num_skipped_imgs}] Skipped {img_name}")
        continue

    else:
        if (scene[:12] == "SimRealScene"):
            synth_img_name = img_name
        else:
            synth_img_name = f"val_opt_{str(img_idx).zfill(6)}.png"

        synth_img = load_rgba(os.path.join(synth_imgs_dir, synth_img_name))
        gt_img = load_rgba(os.path.join(gt_imgs_dir, img_name))
        assert synth_img.shape == gt_img.shape, f"image sizes differ: {synth_img_name} vs {img_name}"

        ### Calculate PSNR (Eq. 11): one mask Omega, RGB only, divided by 3 |Omega|
        synth_fg = synth_img[:, :, 3] >= alpha_thresh
        gt_fg = gt_img[:, :, 3] >= alpha_thresh
        omega = (synth_fg | gt_fg) if (args.omega == 'union') else gt_fg
        num_omega = int(np.sum(omega))

        synth_rgb = np.where(omega[:, :, np.newaxis], synth_img[:, :, 0 : 3], 0.)
        gt_rgb = np.where(omega[:, :, np.newaxis], gt_img[:, :, 0 : 3], 0.)

        mse = np.sum((synth_rgb - gt_rgb)**2) / (3 * num_omega)
        if (mse == 0.):
            psnr_value = np.inf
        else:
            psnr_value = -10. * np.log10(mse)

        ### images for SSIM and LPIPS: full frame, the same Omega-masked RGB images as PSNR
        synth_sl, gt_sl = synth_rgb, gt_rgb

        ### calculate SSIM
        ssim_value = ssim(synth_sl, gt_sl, channel_axis=2, data_range=1.0)

        ### calculate LPIPS
        lpips_value = LPIPS_loss_fn_vgg(
            torch.Tensor((synth_sl * 2 - 1.0)[:, :, :, np.newaxis].transpose((3, 2, 0, 1))).cuda(),
            torch.Tensor((gt_sl * 2 - 1.0)[:, :, :, np.newaxis].transpose((3, 2, 0, 1))).cuda()
        ).item()

        rows.append({
            "scene": scene, "configuration": config, "img_idx": img_idx, "img_name": img_name,
            "viewpoint": get_viewpoint(img_name), "pose_id": get_pose_id(img_name), "num_omega_px": num_omega,
            "MSE": mse, "PSNR": psnr_value, "SSIM": ssim_value, "LPIPS": lpips_value,
        })

        ### Print log ###
        if ((img_idx + 1) % 100 == 0):
            print(f"Img [{img_idx + 1}/{num_test_imgs}] addressed")
            
    
def t_ci_95(values):
    """
    Two-sided 95-percent Student-t CI of the arithmetic mean of `values`, which are treated as independent.

    Returns mean, half_width, n. half_width is NaN when n < 2 or a value is not finite.
    """
    data = np.asarray(values, dtype=np.float64)
    num_data = data.size
    if num_data == 0:
        return np.nan, np.nan, 0
    mean = float(np.mean(data))
    if num_data < 2 or not np.all(np.isfinite(data)):
        return mean, np.nan, num_data
    half_width = float(stats.t.ppf(0.975, df=num_data - 1) * np.std(data, ddof=1) / np.sqrt(num_data))
    return mean, half_width, num_data


def cluster_robust_ci_95(values, groups):
    """
    Two-sided 95-percent CI of the arithmetic mean of `values`, with a cluster-robust standard error over `groups`:
    SE = (1 / n) * sqrt( G / (G - 1) * sum_g ( sum_{k in g} (x_k - mean) )^2 ), half_width = t_{0.975, G-1} * SE.

    Returns mean, half_width, G. half_width is NaN when G < 2 or a value is not finite.
    """
    data = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    num_groups = unique_groups.size
    mean = float(np.mean(data)) if data.size > 0 else np.nan
    if num_groups < 2 or not np.all(np.isfinite(data)):
        return mean, np.nan, num_groups
    group_sums = np.array([np.sum(data[groups == g] - mean) for g in unique_groups])
    se = np.sqrt(num_groups / (num_groups - 1) * np.sum(group_sums ** 2)) / data.size
    half_width = float(stats.t.ppf(0.975, df=num_groups - 1) * se)
    return mean, half_width, num_groups


def print_metric_summary(name, values, poses, precision=6):
    fmt = f".{precision}f"
    mean, half_width, num_data = t_ci_95(values)
    _, pose_half_width, num_poses = cluster_robust_ci_95(values, poses)
    print(f"{name}: {mean:{fmt}}  (mean of per-image values, n = {num_data} images)")
    print(f"  95% CI half-width, images independent: {half_width:{fmt}} (df = {num_data - 1})")
    print(f"  95% CI half-width, pose-clustered:     {pose_half_width:{fmt}} "
          f"(cluster-robust SE, df = {num_poses - 1}, P = {num_poses} poses)")
    if not np.all(np.isfinite(values)):
        print("  WARNING: CI unavailable (non-finite values).")


## Write the per-image CSV
os.makedirs(args.csv_dir, exist_ok=True)
with open(csv_path, 'w', newline='') as csv_file:
    writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)

poses = [row["pose_id"] for row in rows]
print()
print(f"scene: {scene}, configuration: {config}, images: {len(rows)}, skipped: {num_skipped_imgs}, poses: {len(set(poses))}")
print(f"synth: {os.path.abspath(synth_imgs_dir)}")
print(f"mask Omega (PSNR, SSIM, LPIPS): {args.omega}, alpha threshold = {alpha_thresh}")
print(f"per-image CSV: {os.path.abspath(csv_path)}")
print()
print_metric_summary("PSNR", [row["PSNR"] for row in rows], poses, precision=3)
print_metric_summary("SSIM", [row["SSIM"] for row in rows], poses, precision=4)
print_metric_summary("LPIPS", [row["LPIPS"] for row in rows], poses, precision=4)
print()
