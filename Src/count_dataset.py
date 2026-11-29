#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Count camera poses and photos in each scene, from the transforms JSONs

A pose is an identical camera-to-world matrix (rounded to 1e-6). For every scene and split the script prints the
number of images, the number of distinct poses, and the breakdown of the images by aperture number, exposure time,
ISO, focus distance and sun azimuth (from the image name, "sun_<azimuth>_..."), plus how many images each pose has.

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
args = parser.parse_args()


def pose_key(trnsfrm):
    return tuple(np.round(np.asarray(trnsfrm, dtype=np.float64), 6).reshape(-1))


def fmt_counter(counter):
    return ", ".join(f"{k}: {v}" for k, v in sorted(counter.items(), key=lambda kv: str(kv[0])))


for scene in args.scenes:
    json_paths = sorted(glob.glob(os.path.join(args.data_dir, scene, "trnsfrms_and_configs_*.json")))
    print(f"\n==================== {scene} ====================")
    all_poses = set()
    all_imgs = set()
    for json_path in json_paths:
        with open(json_path) as json_file:
            frames = list(json.load(json_file)["frames"].values())
        split = os.path.basename(json_path)[len("trnsfrms_and_configs_"):-len(".json")]

        poses = Counter(pose_key(f["trnsfrm"]) for f in frames)
        all_poses |= set(poses)
        all_imgs |= {f["img_name"] for f in frames}
        # cam_ctrl_params = [aperture number, exposure time [s], ISO, focal length [m], focus distance [m]]
        aprtrs = Counter(f["cam_ctrl_params"][0] for f in frames)
        times = Counter(round(f["cam_ctrl_params"][1] * 1000, 3) for f in frames)
        ISOs = Counter(f["cam_ctrl_params"][2] for f in frames)
        focus = Counter(round(f["cam_ctrl_params"][4], 4) for f in frames)
        suns = Counter(f["img_name"].split('_')[1] for f in frames)
        per_pose = Counter(poses.values())

        print()
        print(f"[{split}] images: {len(frames)}, distinct poses: {len(poses)}")
        print(f"  aperture number: {fmt_counter(aprtrs)}")
        print(f"  exposure time [ms]: {fmt_counter(times)}")
        print(f"  ISO: {fmt_counter(ISOs)}")
        print(f"  focus distance [m] ({len(focus)} values): {fmt_counter(focus)}")
        print(f"  sun azimuth (from image name): {fmt_counter(suns)}")
        print(f"  images per pose -> number of poses: {fmt_counter(per_pose)}")

    print()
    print(f"[all splits] distinct images: {len(all_imgs)}, distinct poses: {len(all_poses)}")
    img_dir = os.path.join(args.data_dir, scene, "imgs_wo_ground")
    if os.path.isdir(img_dir):
        print(f"  PNG files in imgs_wo_ground/: {len(glob.glob(os.path.join(img_dir, '*.png')))}")
