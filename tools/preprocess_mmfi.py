"""
将 MMFi 数据集转换为 PerceptAlign 的 .pt 格式。

MMFi 数据结构:
  MMFi/E01/S01/A01/wifi-csi/frame_000001.mat  (CSIamp, CSIphase: each (3,114,10))
  MMFi/E01/S01/A01/ground_truth.npy           (F, 17, 3)

PerceptAlign 期望:
  .pt 文件包含:
    csi_data:  [T_out, Nr=3, 3, H, W]   # 3个接收天线, 3通道图像
    keypoints: [T_out, 17, 3]            # 根节点中心化的3D关节坐标

转换方法:
  1. 将连续 seg_len 帧的CSI拼接,得到每天线 (114 subcarrier, seg_len*10 packet)
  2. 构造3通道图像:
     - Channel 0: 归一化幅度
     - Channel 1: unwrap后的相位
     - Channel 2: 子载波方向相位差 (Doppler 近似)
  3. Bilinear resize 到 (H, W) = (224, 224)
  4. Keypoint 取中间帧的 GT, 根节点中心化

用法:
    python tools/preprocess_mmfi.py \\
        --mmfi_root /path/to/MMFi \\
        --out_root data/preprocessed_actions \\
        --envs E01 E02 E03 E04

    # 完成后直接用 PerceptAlign 训练:
    python tools/train.py --config configs/cross_env_mmfi_E04.yaml
"""

import argparse
import glob
import json
import logging
import os

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

FINAL_SIZE = (224, 224)


def normalize_tensor(t):
    """Min-max 归一化到 [0, 1]"""
    mn, mx = t.min(), t.max()
    if mx - mn < 1e-8:
        return torch.zeros_like(t)
    return (t - mn) / (mx - mn)


def load_csi_frame(mat_path):
    """
    加载单帧 MMFi .mat 文件。
    返回: amp (3,114,10), phase (3,114,10) — numpy float32
    """
    mat = sio.loadmat(mat_path)
    amp = mat["CSIamp"].astype(np.float32)
    phase = mat["CSIphase"].astype(np.float32)
    amp = np.nan_to_num(amp, nan=0.0, posinf=0.0, neginf=0.0)
    phase = np.nan_to_num(phase, nan=0.0, posinf=0.0, neginf=0.0)
    return amp, phase


def make_csi_image(amp_seg, phase_seg, final_size):
    """
    从一个时间段的CSI数据构造3通道图像。

    输入:
      amp_seg:   (S, P) — S=114 子载波, P=seg_len*10 packets
      phase_seg: (S, P) — 同上

    输出:
      img: (3, H, W) — 3通道归一化图像

    3个通道:
      0: 归一化振幅 — 反映信号强度和人体遮挡
      1: unwrap 相位 — 携带距离/运动信息
      2: 子载波相位差 — 近似 Doppler, 对运动敏感
    """
    # 转 torch
    amp_t = torch.from_numpy(amp_seg)       # (S, P)
    phase_t = torch.from_numpy(phase_seg)   # (S, P)

    # Channel 0: 归一化振幅
    ch_amp = normalize_tensor(amp_t)

    # Channel 1: unwrap 相位 (沿子载波方向)
    phase_uw = torch.from_numpy(np.unwrap(phase_seg, axis=0).astype(np.float32))
    ch_phase = normalize_tensor(phase_uw)

    # Channel 2: 子载波方向相位差 (Doppler 近似)
    phase_diff = torch.from_numpy(np.diff(
        np.unwrap(phase_seg, axis=0), axis=0
    ).astype(np.float32))  # (S-1, P)
    # 补齐到 (S, P)
    phase_diff = torch.cat([phase_diff, phase_diff[-1:, :]], dim=0)
    ch_phdiff = normalize_tensor(phase_diff)

    # 堆叠 → (3, S, P)
    img = torch.stack([ch_amp, ch_phase, ch_phdiff], dim=0)

    # Resize → (3, H, W)
    img = img.unsqueeze(0)  # (1, 3, S, P)
    img = F.interpolate(img, size=final_size, mode="bilinear", align_corners=False)
    img = img.squeeze(0)    # (3, H, W)

    return img


def process_action(csi_dir, gt_path, seg_len, final_size):
    """
    处理一个 (env, subject, action) 的全部数据。

    步骤:
      1. 加载所有帧的 CSI 和 GT
      2. 每 seg_len 帧分组, 拼接 CSI packets
      3. 每组每天线生成 3-channel 224x224 图像
      4. GT 取中间帧, 根节点中心化

    返回: dict 或 None
    """
    # 加载帧文件列表
    mat_files = sorted(glob.glob(os.path.join(csi_dir, "*.mat")))
    if not mat_files:
        return None

    gt = np.load(gt_path)  # (F, 17, 3)
    n_frames = min(len(mat_files), gt.shape[0])
    if n_frames < seg_len:
        return None

    # 加载所有帧 CSI → per-antenna arrays
    # all_amp[ant]: list of (114, 10) arrays
    all_amp = [[] for _ in range(3)]
    all_phase = [[] for _ in range(3)]

    for fi in range(n_frames):
        amp, phase = load_csi_frame(mat_files[fi])  # each (3, 114, 10)
        for ant in range(3):
            all_amp[ant].append(amp[ant])      # (114, 10)
            all_phase[ant].append(phase[ant])  # (114, 10)

    # 分组: 每 seg_len 帧一组
    n_groups = n_frames // seg_len
    if n_groups == 0:
        return None

    csi_images = []     # list of (3, 3, H, W)
    keypoints = []      # list of (17, 3)

    for g in range(n_groups):
        start = g * seg_len
        end = start + seg_len
        mid = start + seg_len // 2

        receivers = []
        for ant in range(3):
            # 拼接 seg_len 帧的 packets: (114, seg_len*10)
            amp_cat = np.concatenate(all_amp[ant][start:end], axis=1)   # (114, seg_len*10)
            phase_cat = np.concatenate(all_phase[ant][start:end], axis=1)

            img = make_csi_image(amp_cat, phase_cat, final_size)  # (3, H, W)
            receivers.append(img)

        # (Nr=3, 3, H, W)
        csi_frame = torch.stack(receivers, dim=0)
        csi_images.append(csi_frame)

        # 中间帧的 GT (根节点中心化)
        kp = gt[mid].copy()  # (17, 3)
        keypoints.append(kp)

    # Stack
    csi_data = torch.stack(csi_images, dim=0)                # (T_out, 3, 3, H, W)
    kp_tensor = torch.from_numpy(np.stack(keypoints, axis=0))  # (T_out, 17, 3)

    # 根节点中心化 (第一帧 hip = joint 0)
    root_offset = kp_tensor[0, 0, :].clone()  # (3,)
    kp_tensor = kp_tensor - root_offset.unsqueeze(0).unsqueeze(0)

    return {
        "csi_data": csi_data.to(torch.float32),
        "keypoints": kp_tensor.to(torch.float32),
    }


def main():
    parser = argparse.ArgumentParser(description="MMFi → PerceptAlign .pt 格式转换")
    parser.add_argument("--mmfi_root", type=str, required=True,
                        help="MMFi 数据集根目录 (包含 E01, E02, ...)")
    parser.add_argument("--out_root", type=str, required=True,
                        help="输出目录 (如 data/preprocessed_actions)")
    parser.add_argument("--envs", nargs="+", default=["E01", "E02", "E03", "E04"],
                        help="要处理的环境列表")
    parser.add_argument("--seg_len", type=int, default=10,
                        help="每个输出帧聚合的原始帧数 (default: 10, 产生 ~29 帧/序列)")
    parser.add_argument("--image_size", type=int, default=224,
                        help="输出图像尺寸 (default: 224)")
    parser.add_argument("--manifest", type=str, default=None,
                        help="Manifest 输出路径 (default: <out_root>/manifest.json)")
    parser.add_argument("--overwrite", action="store_true",
                        help="覆盖已存在的 .pt 文件")
    args = parser.parse_args()

    mmfi_root = os.path.abspath(args.mmfi_root)
    out_root = os.path.abspath(args.out_root)
    final_size = (args.image_size, args.image_size)
    manifest_path = args.manifest or os.path.join(out_root, "manifest.json")

    pt_dir = os.path.join(out_root, "MMFi", "pt")
    os.makedirs(pt_dir, exist_ok=True)

    manifest_items = []
    saved, skipped = 0, 0

    for env in args.envs:
        env_path = os.path.join(mmfi_root, env)
        if not os.path.exists(env_path):
            logging.warning("Environment not found: %s", env_path)
            continue

        subjects = sorted([d for d in os.listdir(env_path)
                          if os.path.isdir(os.path.join(env_path, d))])

        for subj in subjects:
            subj_path = os.path.join(env_path, subj)
            actions = sorted([d for d in os.listdir(subj_path)
                             if os.path.isdir(os.path.join(subj_path, d))])

            for act in actions:
                act_path = os.path.join(subj_path, act)
                csi_dir = os.path.join(act_path, "wifi-csi")
                gt_path = os.path.join(act_path, "ground_truth.npy")

                if not os.path.exists(csi_dir) or not os.path.exists(gt_path):
                    skipped += 1
                    continue

                pt_name = "%s_%s_%s.pt" % (env, subj, act)
                pt_path = os.path.join(pt_dir, pt_name)

                if os.path.exists(pt_path) and not args.overwrite:
                    # 已存在则仅添加 manifest 条目
                    manifest_items.append({
                        "scene": "MMFi",
                        "user": subj,
                        "action": act,
                        "instance": "0",
                        "layout": env,
                        "pt_relpath": os.path.join("MMFi", "pt", pt_name),
                    })
                    saved += 1
                    continue

                try:
                    result = process_action(csi_dir, gt_path,
                                           seg_len=args.seg_len,
                                           final_size=final_size)
                except Exception as e:
                    logging.warning("[skip] %s/%s/%s: %s", env, subj, act, e)
                    skipped += 1
                    continue

                if result is None:
                    skipped += 1
                    continue

                # 添加元数据
                result["scene"] = "MMFi"
                result["user"] = subj
                result["action"] = act
                result["layout"] = env

                torch.save(result, pt_path)

                manifest_items.append({
                    "scene": "MMFi",
                    "user": subj,
                    "action": act,
                    "instance": "0",
                    "layout": env,
                    "pt_relpath": os.path.join("MMFi", "pt", pt_name),
                })
                saved += 1

                if saved % 50 == 0:
                    logging.info("[progress] saved=%d skipped=%d current=%s/%s/%s T_out=%d",
                                saved, skipped, env, subj, act,
                                result["csi_data"].shape[0])

    # 写 manifest
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    with open(manifest_path, "w") as f:
        json.dump(manifest_items, f, indent=2)

    # 同时写 JSONL 版本
    jsonl_path = manifest_path.replace(".json", ".jsonl")
    with open(jsonl_path, "w") as f:
        for item in manifest_items:
            f.write(json.dumps(item) + "\n")

    logging.info("[done] saved=%d skipped=%d manifest=%s", saved, skipped, manifest_path)

    # 打印数据统计
    layout_counts = {}
    for item in manifest_items:
        l = item["layout"]
        layout_counts[l] = layout_counts.get(l, 0) + 1
    logging.info("[stats] per-environment: %s", layout_counts)


if __name__ == "__main__":
    main()