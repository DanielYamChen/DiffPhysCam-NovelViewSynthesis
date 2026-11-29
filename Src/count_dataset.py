#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Count camera poses and photos in each scene, from the transforms JSONs

Two counts of camera positions are printed:
  - distinct poses: identical camera-to-world matrices (rounded to 1e-6), the grouping calc_metrics.py uses
  - viewpoints: from the image name "sun_<azimuth>_polar_<p>_azi_<a>_U_<focus>_t_<time>.png", one viewpoint per
    (sun, polar, azi) by default, or (polar, azi) with --ignore_sun; the focus label (U_far, U_near, ...) and the
    exposure time are settings at the same viewpoint. In the real scenes the far and near shots were captured
    separately, so their matrices differ slightly although the viewpoint is the same. By default different sun
    azimuths count as different viewpoints; --ignore_sun counts the same camera position under different sun
    azimuths as one viewpoint.
For every scene and split the script prints the number of images, the number of distinct poses and viewpoints, and
the breakdown of the images by aperture number, exposure time,
ISO, focus distance and sun azimuth (from the image name, "sun_<azimuth>_..."), plus how many images each pose has.

Images named "sun_No_..." (RealScene02, captured only to visualize the defocus blur, with the spotlight off) are
excluded from every count, as in calc_metrics.py; the number excluded is printed.

@author: Bo-Hsun Chen
"""

import argparse
import glob
import json
import os
from collections import Counter

import numpy as np

parser = argparse.ArgumentParser(description='count_dataset')
parser.add_argument('--data_dir', type=str, default="../../DiffPhysCam_Data/NovelViewSynthesis_Data/")
parser.add_argument('--scenes', type=str, nargs='+',
                    default=["RealScene01", "RealScene02", "SimScene01", "SimScene02", "SimScene03"])
parser.add_argument('--ignore_sun', action='store_true',
                    help="viewpoint = (polar, azi), the sun azimuth is ignored "
                         "(default: viewpoint = (sun, polar, azi), different sun azimuths are different viewpoints)")
args = parser.parse_args()


def pose_key(trnsfrm):
    return tuple(np.round(np.asarray(trnsfrm, dtype=np.float64), 6).reshape(-1))


def viewpoint_key(img_name):
    parts = img_name.split('_') # sun_<s>_polar_<p>_azi_<a>_U_<focus>_t_<time>.png
    return "_".join(parts[2:6]) if args.ignore_sun else "_".join(parts[0:6])


def fmt_counter(counter):
    return ", ".join(f"{k}: {v}" for k, v in sorted(counter.items(), key=lambda kv: str(kv[0])))


vp_def = "polar, azi" if args.ignore_sun else "sun, polar, azi"
print(f"viewpoint definition: ({vp_def})")

for scene in args.scenes:
    json_paths = sorted(glob.glob(os.path.join(args.data_dir, scene, "trnsfrms_and_configs_*.json")))
    print(f"\n==================== {scene} ====================")
    all_poses = set()
    all_viewpoints = set()
    all_imgs = set()
    all_excluded = set()
    for json_path in json_paths:
        with open(json_path) as json_file:
            frames = list(json.load(json_file)["frames"].values())
        split = os.path.basename(json_path)[len("trnsfrms_and_configs_"):-len(".json")]

        ## exclude the defocus-visualization shots (spotlight off), as in calc_metrics.py
        excluded = [f for f in frames if f["img_name"].startswith("sun_No")]
        frames = [f for f in frames if not f["img_name"].startswith("sun_No")]
        all_excluded |= {f["img_name"] for f in excluded}
        if (len(frames) == 0):
            print()
            print(f"[{split}] all {len(excluded)} images are sun_No (defocus visualization), excluded")
            continue

        poses = Counter(pose_key(f["trnsfrm"]) for f in frames)
        all_poses |= set(poses)
        viewpoints = Counter(viewpoint_key(f["img_name"]) for f in frames)
        all_viewpoints |= set(viewpoints)
        all_imgs |= {f["img_name"] for f in frames}
        # cam_ctrl_params = [aperture number, exposure time [s], ISO, focal length [m], focus distance [m]]
        aprtrs = Counter(f["cam_ctrl_params"][0] for f in frames)
        times = Counter(round(f["cam_ctrl_params"][1] * 1000, 3) for f in frames)
        ISOs = Counter(f["cam_ctrl_params"][2] for f in frames)
        focus = Counter(round(f["cam_ctrl_params"][4], 4) for f in frames)
        suns = Counter(f["img_name"].split('_')[1] for f in frames)
        per_pose = Counter(poses.values())

        print()
        print(f"[{split}] images: {len(frames)} ({len(excluded)} sun_No excluded), distinct poses (matrix): {len(poses)}, "
              f"viewpoints ({vp_def} from the name): {len(viewpoints)}")
        print(f"  aperture number: {fmt_counter(aprtrs)}")
        print(f"  exposure time [ms]: {fmt_counter(times)}")
        print(f"  ISO: {fmt_counter(ISOs)}")
        print(f"  focus distance [m] ({len(focus)} values): {fmt_counter(focus)}")
        print(f"  sun azimuth (from image name): {fmt_counter(suns)}")
        print(f"  images per pose -> number of poses: {fmt_counter(per_pose)}")
        print(f"  images per viewpoint -> number of viewpoints: {fmt_counter(Counter(viewpoints.values()))}")

    print()
    print(f"[all splits] distinct images: {len(all_imgs)}, distinct poses (matrix): {len(all_poses)}, "
          f"viewpoints: {len(all_viewpoints)} (sun_No excluded: {len(all_excluded)} images, "
          f"{len({viewpoint_key(n) for n in all_excluded})} viewpoints)")
    img_dir = os.path.join(args.data_dir, scene, "imgs_wo_ground")
    if os.path.isdir(img_dir):
        pngs = [os.path.basename(p) for p in glob.glob(os.path.join(img_dir, '*.png'))]
        print(f"  PNG files in imgs_wo_ground/: {len(pngs)} ({sum(n.startswith('sun_No') for n in pngs)} sun_No)")
