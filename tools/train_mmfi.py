"""
PerceptAlign-MMFi V2 训练脚本

改进:
  1. CSI 直接编码 (不走图像化 + ResNet)
  2. 域泛化: MixStyle + 环境对抗 + 天线 CORAL
  3. L1 + 骨长 + 速度损失 (参考 v11.1 的成功经验)
  4. CosineAnnealing 学习率 (避免 ReduceLROnPlateau 衰减过快)

用法:
    PYTHONPATH=. python tools/train_mmfi.py \\
        --config configs/cross_env_mmfi_E04_v2.yaml

    # 不使用域泛化 (消融)
    PYTHONPATH=. python tools/train_mmfi.py \\
        --config configs/cross_env_mmfi_E04_v2.yaml --no_dg
"""

import argparse
import contextlib
import json
import os
import random
import time

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
import yaml

# 直接 import 新模型
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from perceptalign.models.perceptalign_mmfi import PoseNetMMFi, deep_coral_loss

EDGES = [
    (0,1),(1,2),(2,3),(0,4),(4,5),(5,6),
    (0,7),(7,8),(8,9),(9,10),
    (8,11),(11,12),(12,13),(8,14),(14,15),(15,16),
]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ═══════════════════════════════════════════════════════════════
#  数据集
# ═══════════════════════════════════════════════════════════════

class MMFiV2Dataset(Dataset):
    """加载 V2 预处理的 .pt 文件"""
    def __init__(self, pt_paths, max_seq_len=120):
        self.pt_paths = list(pt_paths)
        self.max_seq_len = max_seq_len

    def __len__(self):
        return len(self.pt_paths)

    def __getitem__(self, idx):
        data = torch.load(self.pt_paths[idx], map_location="cpu")
        csi = torch.nan_to_num(data["csi_feat"], nan=0.0, posinf=0.0, neginf=0.0)       # (T, 3, 114, 4)
        kp = data["keypoints"]       # (T, 17, 3)
        env = data.get("env_label", 0)

        if csi.shape[0] > self.max_seq_len:
            csi = csi[:self.max_seq_len]
            kp = kp[:self.max_seq_len]

        return csi, kp, env


def collate_fn(batch):
    csi_list, kp_list, env_list, act_list = zip(*batch)
    lengths = torch.tensor([x.shape[0] for x in csi_list], dtype=torch.long)
    csi_pad = pad_sequence(csi_list, batch_first=True, padding_value=0.0)
    kp_pad = pad_sequence(kp_list, batch_first=True, padding_value=0.0)
    mask = torch.arange(int(lengths.max()))[None, :] < lengths[:, None]
    env = torch.tensor(env_list, dtype=torch.long)
    act = torch.tensor(act_list, dtype=torch.long)
    return {
        "csi": csi_pad,      # (B, T, 3, 114, 4)
        "kp": kp_pad,        # (B, T, 17, 3)
        "mask": mask,        # (B, T)
        "env": env,          # (B,)
        "act": act,          # (B,)
    }


# ═══════════════════════════════════════════════════════════════
#  损失函数
# ═══════════════════════════════════════════════════════════════

def supervised_loss(pred, gt, mask):
    """
    L1 姿态损失 + 骨长一致性 + 时序平滑
    参考 v11.1 的成功经验: L1 比 MSE 更抗均值塌陷

    pred, gt: (B, T, 17, 3)
    mask: (B, T) bool
    """
    valid = mask.unsqueeze(-1).unsqueeze(-1).float()  # (B, T, 1, 1)

    # L1 姿态损失
    pose_loss = (F.l1_loss(pred, gt, reduction='none') * valid).sum()
    denom = valid.sum() * 17 * 3
    pose_loss = pose_loss / denom.clamp(min=1)

    # 骨长一致性
    bone_loss = torch.tensor(0.0, device=pred.device)
    for i, j in EDGES:
        pred_len = torch.norm(pred[:, :, i] - pred[:, :, j], dim=-1)  # (B, T)
        gt_len = torch.norm(gt[:, :, i] - gt[:, :, j], dim=-1)
        diff = (F.l1_loss(pred_len, gt_len, reduction='none') *
                mask.float()).sum()
        bone_loss = bone_loss + diff / mask.float().sum().clamp(min=1)
    bone_loss = bone_loss / len(EDGES)

    # 时序平滑 (相邻帧姿态变化应一致)
    if pred.shape[1] > 1:
        pred_vel = pred[:, 1:] - pred[:, :-1]
        gt_vel = gt[:, 1:] - gt[:, :-1]
        vel_mask = (mask[:, 1:] & mask[:, :-1]).unsqueeze(-1).unsqueeze(-1).float()
        vel_loss = (F.l1_loss(pred_vel, gt_vel, reduction='none') * vel_mask).sum()
        vel_denom = vel_mask.sum() * 17 * 3
        vel_loss = vel_loss / vel_denom.clamp(min=1)
    else:
        vel_loss = torch.tensor(0.0, device=pred.device)

    total = pose_loss + 0.2 * bone_loss + 0.1 * vel_loss
    return total, {
        "pose": pose_loss.item(),
        "bone": bone_loss.item(),
        "vel": vel_loss.item(),
    }


def dg_losses(outputs, env_labels, alpha=1.0):
    """
    域泛化损失:
      1. 环境对抗 (GRL): 特征不应能区分来自哪个环境
      2. 天线 CORAL: 不同环境的天线特征统计量应一致
    """
    losses = {}

    # ── 环境对抗损失 ──────────────────────────────────────
    env_logits = outputs["env_logits"]  # (B, n_envs)
    loss_env = F.cross_entropy(env_logits, env_labels)
    losses["env"] = loss_env

    # ── 天线 CORAL (跨环境一致性) ─────────────────────────
    ant_feats = outputs["ant_feats"]  # (B, Nr, D)
    B, Nr, D = ant_feats.shape

    # 按环境分组
    unique_envs = torch.unique(env_labels)
    if len(unique_envs) >= 2:
        # 对每根天线独立计算 CORAL
        coral_total = torch.tensor(0.0, device=ant_feats.device)
        for ant in range(Nr):
            feat_groups = []
            for e in unique_envs:
                idx = (env_labels == e)
                if idx.sum() >= 2:
                    feat_groups.append((ant_feats[idx, ant, :], idx.sum()))
            if len(feat_groups) >= 2:
                coral_total = coral_total + deep_coral_loss(feat_groups)
        losses["coral"] = coral_total / max(Nr, 1)
    else:
        losses["coral"] = torch.tensor(0.0, device=ant_feats.device)

    return losses


# ═══════════════════════════════════════════════════════════════
#  评估
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model, loader, device, amp=False):
    model.eval()
    total_err, total_valid = 0.0, 0
    total_pck20, total_pck50 = 0.0, 0.0
    n_batches = 0

    ctx = torch.cuda.amp.autocast(enabled=True) if (amp and device.type == "cuda") else contextlib.nullcontext()

    for batch in loader:
        csi = batch["csi"].to(device)
        gt = batch["kp"].to(device)
        mask = batch["mask"].to(device)

        with ctx:
            pred = model(csi, mask=mask)

        valid = mask.unsqueeze(-1).float()  # (B, T, 1)
        err = torch.norm(pred - gt, dim=-1)  # (B, T, 17)
        valid_kp = valid.expand_as(err)

        err = torch.nan_to_num(err, nan=0.0)
        total_err += (err * valid_kp).sum().item()
        total_valid += valid_kp.sum().item()
        total_pck20 += ((err < 0.02).float() * valid_kp).sum().item()
        total_pck50 += ((err < 0.05).float() * valid_kp).sum().item()
        n_batches += 1

    if total_valid == 0:
        return {"mpjpe": float("inf"), "pck20": 0.0, "pck50": 0.0}

    return {
        "mpjpe": total_err / total_valid,
        "pck20": total_pck20 / total_valid,
        "pck50": total_pck50 / total_valid,
    }


@torch.no_grad()
def check_collapse(model, loader, device):
    model.eval()
    preds, gts = [], []
    for i, batch in enumerate(loader):
        if i >= 5:
            break
        csi = batch["csi"].to(device)
        mask = batch["mask"].to(device)
        gt = batch["kp"]
        pred = model(csi, mask=mask)
        preds.append(pred.cpu())
        gts.append(gt)
    preds = torch.cat(preds)
    gts = torch.cat(gts)
    pred_std = preds.std(dim=0).mean().item() * 1000
    gt_std = gts.std(dim=0).mean().item() * 1000
    ratio = pred_std / (gt_std + 1e-8)
    tag = "OK" if ratio > 0.6 else ("warn" if ratio > 0.3 else "COLLAPSE")
    return ratio, tag


# ═══════════════════════════════════════════════════════════════
#  Manifest & Protocol
# ═══════════════════════════════════════════════════════════════

def load_manifest(path):
    with open(path) as f:
        return json.load(f)


def split_by_protocol(items, cfg):
    proto = cfg["protocol"]
    scene = proto.get("scene", "MMFi")
    train_layouts = set(proto["train_layouts"])
    test_layouts = set(proto["test_layouts"])

    train_pool = [x for x in items
                  if x.get("scene") == scene and x.get("layout") in train_layouts]
    test_set = [x for x in items
                if x.get("scene") == scene and x.get("layout") in test_layouts]
    return train_pool, test_set


def split_train_val(items, val_ratio, seed):
    r = random.Random(seed)
    idx = list(range(len(items)))
    r.shuffle(idx)
    n_val = max(1, int(round(len(items) * val_ratio)))
    val_idx = set(idx[:n_val])
    train = [items[i] for i in range(len(items)) if i not in val_idx]
    val = [items[i] for i in val_idx]
    return train, val


def items_to_paths(items, pre_root):
    paths = []
    for it in items:
        rel = it.get("pt_relpath")
        if rel:
            p = os.path.join(pre_root, rel)
            if os.path.exists(p):
                paths.append(p)
    return paths


# ═══════════════════════════════════════════════════════════════
#  主训练
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--no_dg", action="store_true",
                        help="禁用域泛化 (消融实验)")
    args = parser.parse_args()

    # ── 加载配置 ──────────────────────────────────────────
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    seed = int(cfg["experiment"]["seed"])
    seed_all(seed)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    paths = cfg["paths"]
    pre_root = paths["preprocessed_root"]
    manifest_path = paths["manifest"]
    weights_dir = paths["weights_dir"]
    os.makedirs(weights_dir, exist_ok=True)

    exp_name = cfg["experiment"]["name"]
    use_dg = not args.no_dg

    print("=" * 60)
    print("  PerceptAlign-MMFi V2")
    print("  Config: %s" % args.config)
    print("  Domain Generalization: %s" % ("ON" if use_dg else "OFF"))
    print("=" * 60)

    # ── 数据 ──────────────────────────────────────────────
    all_items = load_manifest(manifest_path)
    train_pool, test_items = split_by_protocol(all_items, cfg)
    train_items, val_items = split_train_val(
        train_pool, val_ratio=float(cfg["train"]["val_ratio"]), seed=seed)

    train_paths = items_to_paths(train_items, pre_root)
    val_paths = items_to_paths(val_items, pre_root)
    test_paths = items_to_paths(test_items, pre_root)

    max_seq = int(cfg["model"]["max_seq_len"])
    ds_train = MMFiV2Dataset(train_paths, max_seq_len=max_seq)
    ds_val = MMFiV2Dataset(val_paths, max_seq_len=max_seq)
    ds_test = MMFiV2Dataset(test_paths, max_seq_len=max_seq)

    bs = int(cfg["data"]["batch_size"])
    nw = int(cfg["data"]["num_workers"])
    amp = bool(cfg["data"].get("amp", True))

    dl_train = DataLoader(ds_train, batch_size=bs, shuffle=True,
                          num_workers=nw, pin_memory=True,
                          collate_fn=collate_fn, drop_last=True)
    dl_val = DataLoader(ds_val, batch_size=bs, shuffle=False,
                        num_workers=nw, pin_memory=True,
                        collate_fn=collate_fn)
    dl_test = DataLoader(ds_test, batch_size=bs, shuffle=False,
                         num_workers=nw, pin_memory=True,
                         collate_fn=collate_fn)

    print("[data] train=%d val=%d test=%d" % (
        len(train_paths), len(val_paths), len(test_paths)))

    # ── 模型 ──────────────────────────────────────────────
    model = PoseNetMMFi(
        num_keypoints=int(cfg["model"]["num_keypoints"]),
        d_model=int(cfg["model"].get("d_model", 512)),
        num_layers=int(cfg["model"]["num_layers"]),
        num_heads=int(cfg["model"]["num_heads"]),
        max_seq_len=max_seq,
        n_envs=len(cfg["protocol"]["train_layouts"]) + len(cfg["protocol"]["test_layouts"]),
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print("[model] Parameters: %s (%.1fM)" % (
        "{:,}".format(n_params), n_params / 1e6))

    # ── 优化器 ────────────────────────────────────────────
    epochs = int(cfg["train"]["epochs"])
    lr = float(cfg["train"]["lr"])
    grad_accum = int(cfg["train"]["grad_accum"])

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr,
        weight_decay=float(cfg["train"]["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01)
    scaler = torch.cuda.amp.GradScaler(enabled=(amp and device.type == "cuda"))

    ctx = (torch.cuda.amp.autocast(enabled=True)
           if (amp and device.type == "cuda")
           else contextlib.nullcontext())

    # DG 权重
    w_env = float(cfg.get("dg", {}).get("w_env", 0.1))
    w_coral = float(cfg.get("dg", {}).get("w_coral", 0.05))

    best_path = os.path.join(weights_dir, "%s_best.pth" % exp_name)
    best_metric = float("inf")

    # ── 训练循环 ──────────────────────────────────────────
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        ep_loss = 0.0
        ep_steps = 0
        comp_sum = {"pose": 0, "bone": 0, "vel": 0, "env": 0, "coral": 0}

        # GRL alpha 随 epoch 增大
        p = float(epoch) / max(epochs - 1, 1)
        alpha = 2.0 / (1.0 + np.exp(-10 * p)) - 1.0  # DANN schedule: 0→1

        for step, batch in enumerate(dl_train):
            csi = batch["csi"].to(device, non_blocking=True)
            gt = batch["kp"].to(device, non_blocking=True)
            mask_b = batch["mask"].to(device, non_blocking=True)
            env = batch["env"].to(device, non_blocking=True)

            with ctx:
                if use_dg:
                    pred, outputs = model(
                        csi, mask=mask_b, env_labels=env,
                        alpha=alpha, return_features=True)
                else:
                    pred = model(csi, mask=mask_b)
                    outputs = None

                # 监督损失
                sup_loss, sup_comp = supervised_loss(pred, gt, mask_b)

                # DG 损失
                total_dg = torch.tensor(0.0, device=device)
                dg_comp = {"env": 0.0, "coral": 0.0}
                if use_dg and outputs is not None:
                    dg = dg_losses(outputs, env, alpha=alpha)
                    total_dg = w_env * dg["env"] + w_coral * dg["coral"]
                    dg_comp["env"] = dg["env"].item()
                    dg_comp["coral"] = dg["coral"].item()

                loss = (sup_loss + total_dg) / max(1, grad_accum)

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            scaler.scale(loss).backward()

            if (step + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            ep_loss += loss.item() * grad_accum
            ep_steps += 1
            comp_sum["pose"] += sup_comp["pose"]
            comp_sum["bone"] += sup_comp["bone"]
            comp_sum["vel"] += sup_comp["vel"]
            comp_sum["env"] += dg_comp["env"]
            comp_sum["coral"] += dg_comp["coral"]

        scheduler.step()

        if ep_steps == 0:
            continue

        # ── 评估 ──────────────────────────────────────────
        val_m = evaluate(model, dl_val, device, amp=amp)
        cur_lr = optimizer.param_groups[0]["lr"]

        parts = " ".join("%s=%.4f" % (k, v / ep_steps) for k, v in comp_sum.items())
        print("[epoch %d/%d] val: MPJPE=%.1fmm PCK@50=%.1f%% lr=%.1e | %s" % (
            epoch + 1, epochs,
            val_m["mpjpe"] * 1000, val_m["pck50"] * 100,
            cur_lr, parts))

        # 定期查看测试集 + 塌陷检测
        if (epoch + 1) % 10 == 0 or epoch == 0:
            test_m = evaluate(model, dl_test, device, amp=amp)
            ratio, tag = check_collapse(model, dl_test, device)
            print("  [test] MPJPE=%.1fmm PCK@50=%.1f%% | collapse ratio=%.3f %s" % (
                test_m["mpjpe"] * 1000, test_m["pck50"] * 100, ratio, tag))

        if val_m["mpjpe"] < best_metric:
            best_metric = val_m["mpjpe"]
            torch.save(model.state_dict(), best_path)
            print("  [save] best=%.1fmm → %s" % (best_metric * 1000, best_path))

    # ── 最终评估 ──────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINAL EVALUATION")
    print("=" * 60)
    model.load_state_dict(torch.load(best_path, map_location=device))

    for split, loader in [("train", dl_train), ("val", dl_val), ("test", dl_test)]:
        m = evaluate(model, loader, device, amp=amp)
        print("  [%s] MPJPE=%.1fmm PCK@20=%.1f%% PCK@50=%.1f%%" % (
            split, m["mpjpe"] * 1000, m["pck20"] * 100, m["pck50"] * 100))

    ratio, tag = check_collapse(model, dl_test, device)
    print("  [collapse] ratio=%.3f %s" % (ratio, tag))
    print("\n  Best checkpoint: %s" % best_path)


if __name__ == "__main__":
    main()