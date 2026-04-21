"""
MMFi 预处理 V2：保存紧凑 CSI 特征（非图像）

V1 问题：CSI (114,100) → resize 224x224 图像 → 信息严重丢失
V2 改进：直接保存 (T, 3, 114, 4) 原始特征，文件从 ~40MB 降到 ~0.5MB

特征通道:
  0: 归一化振幅 (per-frame)
  1: unwrap 相位
  2: 子载波相位差 (Doppler 近似)
  3: 实部 (amp × cos(phase))

用法:
    python tools/preprocess_mmfi_v2.py \\
        --mmfi_root /path/to/MMFi \\
        --out_root data/preprocessed_v2 \\
        --envs E01 E02 E03 E04
"""

import argparse
import glob
import json
import logging
import os

import numpy as np
import scipy.io as sio
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

ENV_TO_LABEL = {"E01": 0, "E02": 1, "E03": 2, "E04": 3}


def load_and_process_frame(mat_path):
    """
    加载单帧 .mat，返回 (3, 114, 4) 特征。
    10 个 packets 取均值得到稳定测量。
    """
    mat = sio.loadmat(mat_path)
    amp = np.nan_to_num(mat["CSIamp"].astype(np.float32))      # (3, 114, 10)
    phase = np.nan_to_num(mat["CSIphase"].astype(np.float32))   # (3, 114, 10)

    # Packet 均值
    amp = amp.mean(axis=2)      # (3, 114)
    phase_raw = phase.mean(axis=2)  # (3, 114)

    # Per-frame 幅度归一化
    mu = amp.mean()
    std = max(float(amp.std()), 1e-6)
    amp_norm = (amp - mu) / std

    # Phase unwrap (沿子载波方向)
    phase_uw = np.unwrap(phase_raw, axis=1)

    # 子载波相位差
    phase_diff = np.diff(phase_uw, axis=1)
    phase_diff = np.concatenate([phase_diff, phase_diff[:, -1:]], axis=1)  # (3, 114)

    # 实部
    real = amp_norm * np.cos(phase_uw)

    # Stack: (3, 114, 4)
    feat = np.stack([amp_norm, phase_uw, phase_diff, real], axis=-1)
    return feat.astype(np.float32)


def process_action(csi_dir, gt_path, stride=3, max_seq_len=120):
    """
    处理一个 (env, subject, action)。
    每 stride 帧取一帧，保持 T <= max_seq_len。
    """
    mat_files = sorted(glob.glob(os.path.join(csi_dir, "*.mat")))
    if not mat_files:
        return None

    gt = np.load(gt_path)  # (F, 17, 3)
    n_frames = min(len(mat_files), gt.shape[0])
    if n_frames < stride * 2:
        return None

    # 按 stride 采样
    indices = list(range(0, n_frames, stride))
    if len(indices) > max_seq_len:
        indices = indices[:max_seq_len]

    csi_feats = []
    keypoints = []
    for idx in indices:
        feat = load_and_process_frame(mat_files[idx])  # (3, 114, 4)
        csi_feats.append(feat)
        keypoints.append(gt[idx])  # (17, 3)

    csi_feats = np.stack(csi_feats, axis=0)   # (T, 3, 114, 4)
    keypoints = np.stack(keypoints, axis=0)   # (T, 17, 3)

    # 根节点中心化
    root = keypoints[0, 0, :].copy()
    keypoints = keypoints - root[np.newaxis, np.newaxis, :]

    return {
        "csi_feat": torch.from_numpy(csi_feats),
        "keypoints": torch.from_numpy(keypoints.astype(np.float32)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mmfi_root", type=str, required=True)
    parser.add_argument("--out_root", type=str, required=True)
    parser.add_argument("--envs", nargs="+", default=["E01", "E02", "E03", "E04"])
    parser.add_argument("--stride", type=int, default=3,
                        help="帧采样步长 (default: 3, 297帧→99帧)")
    parser.add_argument("--max_seq_len", type=int, default=120)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    mmfi_root = os.path.abspath(args.mmfi_root)
    out_root = os.path.abspath(args.out_root)
    pt_dir = os.path.join(out_root, "MMFi_v2", "pt")
    os.makedirs(pt_dir, exist_ok=True)
    manifest_path = os.path.join(out_root, "manifest.json")

    manifest_items = []
    saved, skipped = 0, 0

    for env in args.envs:
        env_path = os.path.join(mmfi_root, env)
        if not os.path.exists(env_path):
            logging.warning("Not found: %s", env_path)
            continue

        for subj in sorted(os.listdir(env_path)):
            subj_path = os.path.join(env_path, subj)
            if not os.path.isdir(subj_path):
                continue
            for act in sorted(os.listdir(subj_path)):
                act_path = os.path.join(subj_path, act)
                csi_dir = os.path.join(act_path, "wifi-csi")
                gt_path = os.path.join(act_path, "ground_truth.npy")
                if not os.path.exists(csi_dir) or not os.path.exists(gt_path):
                    skipped += 1
                    continue

                pt_name = "%s_%s_%s.pt" % (env, subj, act)
                pt_path = os.path.join(pt_dir, pt_name)

                if os.path.exists(pt_path) and not args.overwrite:
                    manifest_items.append({
                        "scene": "MMFi", "user": subj, "action": act,
                        "instance": "0", "layout": env,
                        "pt_relpath": os.path.join("MMFi_v2", "pt", pt_name),
                    })
                    saved += 1
                    continue

                try:
                    result = process_action(csi_dir, gt_path,
                                           stride=args.stride,
                                           max_seq_len=args.max_seq_len)
                except Exception as e:
                    logging.warning("[skip] %s/%s/%s: %s", env, subj, act, e)
                    skipped += 1
                    continue

                if result is None:
                    skipped += 1
                    continue

                result["env_label"] = ENV_TO_LABEL.get(env, 0)
                result["scene"] = "MMFi"
                result["user"] = subj
                result["action"] = act
                result["layout"] = env

                torch.save(result, pt_path)
                manifest_items.append({
                    "scene": "MMFi", "user": subj, "action": act,
                    "instance": "0", "layout": env,
                    "pt_relpath": os.path.join("MMFi_v2", "pt", pt_name),
                })
                saved += 1

                if saved % 100 == 0:
                    logging.info("[progress] saved=%d skipped=%d  %s/%s/%s  T=%d",
                                saved, skipped, env, subj, act,
                                result["csi_feat"].shape[0])

    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(manifest_items, f, indent=2)

    logging.info("[done] saved=%d skipped=%d manifest=%s", saved, skipped, manifest_path)
    layout_counts = {}
    for item in manifest_items:
        l = item["layout"]
        layout_counts[l] = layout_counts.get(l, 0) + 1
    logging.info("[stats] %s", layout_counts)

    # 打印文件大小对比
    sample_files = glob.glob(os.path.join(pt_dir, "*.pt"))[:1]
    if sample_files:
        sz = os.path.getsize(sample_files[0])
        logging.info("[size] 单个 .pt: %.2f MB (V1 图像版 ~40MB, 缩小 %.0f 倍)",
                    sz / 1e6, 40e6 / max(sz, 1))


if __name__ == "__main__":
    main()