"""
PerceptAlign-MMFi V2 单样本可视化测试

用法:
    # 指定环境/被试/动作
    PYTHONPATH=. python tools/test_single_mmfi.py \\
        --config configs/cross_env_mmfi_E04_v2.yaml \\
        --checkpoint weights/cross_env_mmfi_E04_v2_best.pth \\
        --env E04 --subject S34 --action A06

    # 指定时间帧偏移 (默认取中间帧)
    PYTHONPATH=. python tools/test_single_mmfi.py \\
        --checkpoint weights/cross_env_mmfi_E04_v2_best.pth \\
        --env E04 --subject S34 --action A13 --frame 10

    # 随机选一个目标域样本
    PYTHONPATH=. python tools/test_single_mmfi.py \\
        --checkpoint weights/cross_env_mmfi_E04_v2_best.pth \\
        --env E04 --random

输出:
    single_pose_E04_S34_A06.png   — GT vs Prediction 3D 骨架对比
    控制台打印 MPJPE / PA-MPJPE / PCK
"""

import argparse
import glob
import os
import random
import sys

import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d import Axes3D

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perceptalign.models.perceptalign_mmfi import PoseNetMMFi


# ═══════════════════════════════════════════════════════════════
#  H36M 17 关节定义
# ═══════════════════════════════════════════════════════════════

JOINT_NAMES = [
    "Hip", "R-Hip", "R-Knee", "R-Ankle",
    "L-Hip", "L-Knee", "L-Ankle",
    "Spine", "Thorax", "Neck/Nose", "Head",
    "L-Shoulder", "L-Elbow", "L-Wrist",
    "R-Shoulder", "R-Elbow", "R-Wrist",
]

EDGES = [
    (0,1),(1,2),(2,3),(0,4),(4,5),(5,6),
    (0,7),(7,8),(8,9),(9,10),
    (8,11),(11,12),(12,13),
    (8,14),(14,15),(15,16),
]


# ═══════════════════════════════════════════════════════════════
#  指标计算
# ═══════════════════════════════════════════════════════════════

def mpjpe(pred, gt):
    """pred, gt: (J, 3) → scalar (m)"""
    return torch.norm(pred - gt, dim=-1).mean().item()


def pa_mpjpe(pred, gt):
    """Procrustes 对齐后的 MPJPE"""
    mu_p = pred.mean(0)
    mu_g = gt.mean(0)
    p0 = pred - mu_p
    g0 = gt - mu_g
    norm_p = torch.norm(p0)
    norm_g = torch.norm(g0)
    p0 = p0 / (norm_p + 1e-8)
    g0 = g0 / (norm_g + 1e-8)
    H = p0.T @ g0
    U, S, Vh = torch.linalg.svd(H)
    d = torch.det(U @ Vh)
    sign = torch.diag(torch.tensor(
        [1.0] * (S.shape[0] - 1) + [d.sign().item()],
        device=pred.device))
    R = U @ sign @ Vh
    s = S.sum() * norm_g / (norm_p + 1e-8)
    aligned = s * (pred - mu_p) @ R + mu_g
    return torch.norm(aligned - gt, dim=-1).mean().item()


def pck(pred, gt, threshold=0.05):
    """关节距离 < threshold 的比例"""
    dist = torch.norm(pred - gt, dim=-1)
    return (dist < threshold).float().mean().item()


# ═══════════════════════════════════════════════════════════════
#  3D 可视化
# ═══════════════════════════════════════════════════════════════

def convert_coords(pose):
    """物理坐标 → 绘图坐标 (修正朝向)"""
    p = np.zeros_like(pose)
    p[:, 0] = pose[:, 0]
    p[:, 1] = pose[:, 2]
    p[:, 2] = -pose[:, 1]
    return p


def set_equal_axes(ax, points):
    max_range = np.ptp(points, axis=0).max() / 2.0
    mid = points.mean(axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)


def plot_pose(gt_np, pred_np, errors, save_path, title_extra=""):
    """
    GT vs Prediction 3D 骨架对比图。
    Prediction 的关节按误差着色 (绿→红)。
    """
    gt_p = convert_coords(gt_np)
    pred_p = convert_coords(pred_np)

    cmap = plt.get_cmap("RdYlGn_r")
    norm = mcolors.Normalize(vmin=0, vmax=max(errors.max(), 0.01))

    fig = plt.figure(figsize=(16, 7))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 1, 0.06], wspace=0.05)

    for col, (data, title, color, ls) in enumerate([
        (gt_p, "Ground Truth", "#27AE60", "-"),
        (pred_p, "Prediction", "#E74C3C", "--"),
    ]):
        ax = fig.add_subplot(gs[col], projection="3d")
        ax.set_title(title, fontsize=13, fontweight="bold", pad=10)

        for i, j in EDGES:
            ax.plot([data[i,0], data[j,0]],
                    [data[i,1], data[j,1]],
                    [data[i,2], data[j,2]],
                    c=color, alpha=0.7, linewidth=2, linestyle=ls)

        if col == 1:
            sc = ax.scatter(data[:,0], data[:,1], data[:,2],
                           c=errors, cmap=cmap, norm=norm, s=60, zorder=5,
                           edgecolors="white", linewidths=0.5)
        else:
            ax.scatter(data[:,0], data[:,1], data[:,2],
                      c=color, s=60, zorder=5,
                      edgecolors="white", linewidths=0.5)

        set_equal_axes(ax, np.vstack([gt_p, pred_p]))
        ax.set_xlabel("X", fontsize=9)
        ax.set_ylabel("Y (depth)", fontsize=9)
        ax.set_zlabel("Z (up)", fontsize=9)
        ax.view_init(elev=15, azim=45)
        ax.tick_params(labelsize=7)

    # 色条
    ax_cb = fig.add_subplot(gs[2])
    ax_cb.axis("off")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_cb, fraction=0.8, pad=0.05)
    cbar.set_label("Joint error (m)", fontsize=10)

    mpjpe_val = errors.mean() * 1000
    fig.text(0.5, 0.02,
             "MPJPE = %.1f mm%s" % (mpjpe_val, title_extra),
             ha="center", fontsize=12, color="#555555")

    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    print("  Saved: %s" % save_path)


def plot_per_joint_errors(errors, save_path):
    """逐关节误差条形图"""
    errors_mm = errors * 1000
    sorted_idx = np.argsort(errors_mm)[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))
    names = [JOINT_NAMES[i] for i in sorted_idx]
    vals = errors_mm[sorted_idx]

    cmap = plt.get_cmap("RdYlGn_r")
    norm_c = mcolors.Normalize(vmin=vals.min(), vmax=vals.max())
    colors = [cmap(norm_c(v)) for v in vals]

    bars = ax.barh(names, vals, color=colors, height=0.7)
    ax.bar_label(bars, fmt="%.1f mm", padding=4, fontsize=9)
    ax.set_xlabel("Per-joint MPJPE (mm)", fontsize=11)
    ax.set_title("Per-joint error breakdown", fontsize=13, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3, linestyle="--")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: %s" % save_path)


def plot_sequence(gt_seq, pred_seq, n_show=6, save_path="pose_sequence.png"):
    """多帧序列对比 (均匀抽取 n_show 帧)"""
    T = min(len(gt_seq), len(pred_seq))
    indices = np.linspace(0, T - 1, min(n_show, T), dtype=int)
    n = len(indices)

    fig = plt.figure(figsize=(3.5 * n, 6))
    gs = gridspec.GridSpec(1, n, wspace=0.02)
    fig.suptitle("Pose sequence: GT (green) vs Pred (red)",
                 fontsize=13, fontweight="bold", y=1.02)

    for col, fi in enumerate(indices):
        ax = fig.add_subplot(gs[col], projection="3d")
        ax.set_title("Frame %d" % fi, fontsize=9)
        gt_p = convert_coords(gt_seq[fi])
        pred_p = convert_coords(pred_seq[fi])

        for data, color, ls in [(gt_p, "#27AE60", "-"), (pred_p, "#E74C3C", "--")]:
            for i, j in EDGES:
                ax.plot([data[i,0], data[j,0]],
                        [data[i,1], data[j,1]],
                        [data[i,2], data[j,2]],
                        c=color, alpha=0.7, linewidth=1.5, linestyle=ls)
            ax.scatter(data[:,0], data[:,1], data[:,2],
                      c=color, s=20, zorder=5)
        set_equal_axes(ax, np.vstack([gt_p, pred_p]))
        ax.view_init(elev=15, azim=45)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: %s" % save_path)


# ═══════════════════════════════════════════════════════════════
#  主函数
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="PerceptAlign-MMFi V2 单样本可视化测试")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="模型权重路径")
    parser.add_argument("--config", type=str, default=None,
                        help="配置文件 (可选, 用于读取模型参数)")
    parser.add_argument("--pt_dir", type=str, default=None,
                        help="V2 预处理 .pt 文件目录 (默认自动检测)")
    parser.add_argument("--env", type=str, default="E04",
                        help="环境 (E01/E02/E03/E04)")
    parser.add_argument("--subject", type=str, default="S34",
                        help="被试 (如 S34)")
    parser.add_argument("--action", type=str, default="A06",
                        help="动作 (如 A06)")
    parser.add_argument("--frame", type=int, default=-1,
                        help="指定帧索引 (-1=中间帧)")
    parser.add_argument("--random", action="store_true",
                        help="随机选一个样本")
    parser.add_argument("--save_dir", type=str, default=".",
                        help="输出保存目录")
    parser.add_argument("--sequence", action="store_true",
                        help="同时生成序列对比图")

    # 模型参数 (如果不提供 config)
    parser.add_argument("--num_keypoints", type=int, default=17)
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=4)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--max_seq_len", type=int, default=120)

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── 读取配置 (可选) ───────────────────────────────────
    if args.config and os.path.exists(args.config):
        import yaml
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        mcfg = cfg["model"]
        args.num_keypoints = int(mcfg.get("num_keypoints", 17))
        args.d_model = int(mcfg.get("d_model", 512))
        args.num_layers = int(mcfg.get("num_layers", 4))
        args.num_heads = int(mcfg.get("num_heads", 8))
        args.max_seq_len = int(mcfg.get("max_seq_len", 120))

        if args.pt_dir is None:
            pre_root = cfg["paths"]["preprocessed_root"]
            args.pt_dir = os.path.join(pre_root, "MMFi_v2", "pt")

    if args.pt_dir is None:
        args.pt_dir = "data/preprocessed_v2/MMFi_v2/pt"

    # ── 查找样本 .pt 文件 ────────────────────────────────
    all_pts = sorted(glob.glob(os.path.join(args.pt_dir, "*.pt")))
    if not all_pts:
        print("[ERROR] No .pt files in: %s" % args.pt_dir)
        return

    if args.random:
        pt_path = random.choice(all_pts)
        # 从文件名解析信息
        bn = os.path.basename(pt_path).replace(".pt", "")
        parts = bn.split("_")
        if len(parts) >= 3:
            args.env, args.subject, args.action = parts[0], parts[1], parts[2]
        print("  Random sample: %s" % bn)
    else:
        # 搜索匹配的文件
        pattern = "%s_%s_%s.pt" % (args.env, args.subject, args.action)
        pt_path = os.path.join(args.pt_dir, pattern)
        if not os.path.exists(pt_path):
            # 尝试模糊匹配
            candidates = [p for p in all_pts
                         if args.env in os.path.basename(p)
                         and args.subject in os.path.basename(p)
                         and args.action in os.path.basename(p)]
            if candidates:
                pt_path = candidates[0]
            else:
                print("[ERROR] Sample not found: %s" % pattern)
                print("  Available in %s: %d files" % (args.pt_dir, len(all_pts)))
                # 显示同环境的前几个
                env_pts = [os.path.basename(p) for p in all_pts
                          if args.env in os.path.basename(p)][:5]
                print("  Examples: %s" % env_pts)
                return

    print("\n" + "=" * 50)
    print("  PerceptAlign-MMFi V2 Single Sample Test")
    print("  Sample: %s / %s / %s" % (args.env, args.subject, args.action))
    print("  Checkpoint: %s" % args.checkpoint)
    print("=" * 50)

    # ── 加载数据 ──────────────────────────────────────────
    data = torch.load(pt_path, map_location="cpu")
    csi = data["csi_feat"]     # (T, 3, 114, 4)
    gt_all = data["keypoints"] # (T, 17, 3)
    T = csi.shape[0]

    print("  CSI shape: %s" % str(tuple(csi.shape)))
    print("  Keypoints shape: %s" % str(tuple(gt_all.shape)))
    print("  Sequence length: %d frames" % T)

    # 选择可视化帧
    if args.frame < 0:
        frame_idx = T // 2
    else:
        frame_idx = min(args.frame, T - 1)
    print("  Visualize frame: %d / %d" % (frame_idx, T))

    # ── 加载模型 ──────────────────────────────────────────
    model = PoseNetMMFi(
        num_keypoints=args.num_keypoints,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        max_seq_len=args.max_seq_len,
    ).to(device)

    state = torch.load(args.checkpoint, map_location=device)
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys:
        print("  Missing keys: %d" % len(result.missing_keys))
    if result.unexpected_keys:
        print("  Unexpected keys: %d" % len(result.unexpected_keys))
    if not result.missing_keys and not result.unexpected_keys:
        print("  All keys matched.")
    model.eval()

    # ── 推理 ──────────────────────────────────────────────
    csi_input = csi.unsqueeze(0).to(device)  # (1, T, 3, 114, 4)
    mask = torch.ones(1, T, dtype=torch.bool, device=device)

    with torch.no_grad():
        pred_all = model(csi_input, mask=mask)  # (1, T, 17, 3)
    pred_all = pred_all[0].cpu()  # (T, 17, 3)

    # ── 指定帧的指标 ──────────────────────────────────────
    gt_frame = gt_all[frame_idx]     # (17, 3)
    pred_frame = pred_all[frame_idx] # (17, 3)

    m = mpjpe(pred_frame, gt_frame)
    pa = pa_mpjpe(pred_frame, gt_frame)
    p50 = pck(pred_frame, gt_frame, 0.05)
    p20 = pck(pred_frame, gt_frame, 0.02)

    print("\n  ── Frame %d metrics ──" % frame_idx)
    print("  MPJPE:    %.1f mm" % (m * 1000))
    print("  PA-MPJPE: %.1f mm" % (pa * 1000))
    print("  PCK@50mm: %.4f" % p50)
    print("  PCK@20mm: %.4f" % p20)

    # ── 全序列指标 ────────────────────────────────────────
    seq_mpjpe = mpjpe(pred_all, gt_all)
    seq_pa = 0.0
    for t in range(T):
        seq_pa += pa_mpjpe(pred_all[t], gt_all[t])
    seq_pa /= T
    seq_pck50 = pck(pred_all, gt_all, 0.05)

    print("\n  ── Sequence average (%d frames) ──" % T)
    print("  MPJPE:    %.1f mm" % (seq_mpjpe * 1000))
    print("  PA-MPJPE: %.1f mm" % (seq_pa * 1000))
    print("  PCK@50mm: %.4f" % seq_pck50)

    # ── 逐关节误差 ────────────────────────────────────────
    per_joint = torch.norm(pred_frame - gt_frame, dim=-1).numpy()  # (17,)
    print("\n  ── Per-joint error (frame %d) ──" % frame_idx)
    for ji, (name, err) in enumerate(zip(JOINT_NAMES, per_joint)):
        bar = "#" * int(err * 1000 / 10)
        print("  %12s: %6.1f mm  %s" % (name, err * 1000, bar))

    # ── 可视化 ────────────────────────────────────────────
    os.makedirs(args.save_dir, exist_ok=True)

    # 1. 单帧 GT vs Pred
    save_name = "single_pose_%s_%s_%s_f%d.png" % (
        args.env, args.subject, args.action, frame_idx)
    save_path = os.path.join(args.save_dir, save_name)
    plot_pose(gt_frame.numpy(), pred_frame.numpy(), per_joint,
              save_path,
              title_extra="  (frame %d)" % frame_idx)

    # 2. 逐关节误差条形图
    err_save = os.path.join(args.save_dir,
        "joint_errors_%s_%s_%s.png" % (args.env, args.subject, args.action))
    plot_per_joint_errors(per_joint, err_save)

    # 3. 序列对比 (可选)
    if args.sequence:
        seq_save = os.path.join(args.save_dir,
            "sequence_%s_%s_%s.png" % (args.env, args.subject, args.action))
        plot_sequence(gt_all.numpy(), pred_all.numpy(),
                     n_show=6, save_path=seq_save)

    # ── 塌陷检测 ──────────────────────────────────────────
    pred_std = pred_all.std(dim=0).mean().item() * 1000
    gt_std = gt_all.std(dim=0).mean().item() * 1000
    ratio = pred_std / (gt_std + 1e-8)
    tag = "OK" if ratio > 0.6 else ("warn" if ratio > 0.3 else "COLLAPSE")
    print("\n  ── Collapse check ──")
    print("  pred_std=%.1fmm  gt_std=%.1fmm  ratio=%.3f  %s" % (
        pred_std, gt_std, ratio, tag))

    print("\n  Done.")


if __name__ == "__main__":
    main()