"""
PerceptAlign-MMFi: 改进版模型

改进 1: CSI 专用编码器（替代 ResNet34）
  - 1D-CNN 直接处理 (114 subcarrier, 4 feature) 数据
  - 参数量从 ~15M (ResNet) 降到 ~300K，信息保留更完整

改进 2: 跨天线注意力
  - 在 Transformer 前增加轻量跨天线 MHA
  - 让 3 根天线的特征在进入主 Transformer 前先交互

改进 3: 域泛化模块
  - MixStyle: 混合不同环境的特征统计量，增强泛化
  - 环境对抗: GRL + 环境分类器，学习环境无关特征
  - 天线 CORAL: 对齐不同环境中天线特征的二阶统计量

改进 4: 频率增强
  - 训练时随机 mask 子载波，防止过拟合特定频率模式

所有改进兼容 Python 3.7 + PyTorch 1.13。
"""

import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


# ═══════════════════════════════════════════════════════════════
#  梯度反转层 (GRL)
# ═══════════════════════════════════════════════════════════════

class GradReverseFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return -ctx.alpha * grad, None


def grad_reverse(x, alpha=1.0):
    return GradReverseFunction.apply(x, alpha)


# ═══════════════════════════════════════════════════════════════
#  MixStyle (域泛化经典方法)
# ═══════════════════════════════════════════════════════════════

class MixStyle(nn.Module):
    """
    Mix feature statistics across samples for domain generalization.

    在训练时以概率 p 混合当前 batch 内不同样本的均值/方差，
    迫使模型不依赖特定环境的特征统计量。

    Ref: Zhou et al., "Domain Generalization with MixStyle", ICLR 2021
    """
    def __init__(self, p=0.5, alpha=0.3):
        super().__init__()
        self.p = p
        self.alpha = alpha

    def forward(self, x):
        if not self.training or random.random() > self.p:
            return x

        B = x.shape[0]
        if B < 2:
            return x

        # 计算 per-sample 均值和方差 (在除 batch 外的所有维度上)
        dims = list(range(1, x.dim()))
        mu = x.detach()
        sig = x.detach()
        for d in dims:
            mu = mu.mean(dim=d, keepdim=True)
            sig = sig.std(dim=d, keepdim=True)
        sig = sig + 1e-6

        # 归一化
        x_normed = (x - mu) / sig

        # 随机配对混合统计量
        perm = torch.randperm(B, device=x.device)
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample()
        mu_mix = lam * mu + (1 - lam) * mu[perm]
        sig_mix = lam * sig + (1 - lam) * sig[perm]

        return x_normed * sig_mix + mu_mix


# ═══════════════════════════════════════════════════════════════
#  CSI 专用编码器 (替代 ResNet34)
# ═══════════════════════════════════════════════════════════════

class CSIEncoder(nn.Module):
    """
    1D-CNN 编码器，直接处理 CSI 特征。

    输入: (batch, F=4, S=114) — 4 特征通道, 114 子载波
    输出: (batch, out_dim=256)

    vs ResNet34:
      ResNet: (batch, 3, 224, 224) → 256-d, 参数 ~15M
      CSI:    (batch, 4, 114) → 256-d, 参数 ~300K
      信息保留: ResNet 需要 resize → 模糊; CSI 直接处理子载波
    """
    def __init__(self, in_channels=4, out_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            # Block 1: 4 → 64, 捕捉相邻子载波关系
            nn.Conv1d(in_channels, 64, kernel_size=7, padding=3),
            nn.GroupNorm(8, 64),
            nn.GELU(),

            # Block 2: 64 → 128
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Dropout(0.1),

            # Block 3: 128 → 256
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.GroupNorm(8, 256),
            nn.GELU(),

            # Block 4: 256 → out_dim, 精炼
            nn.Conv1d(256, out_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, out_dim),
            nn.GELU(),
            nn.Dropout(0.1),

            # 全局池化
            nn.AdaptiveAvgPool1d(1),
        )
        self.out_dim = out_dim

    def forward(self, x):
        """x: (batch, 4, 114) → (batch, out_dim)"""
        return self.net(x).squeeze(-1)


# ═══════════════════════════════════════════════════════════════
#  跨天线注意力
# ═══════════════════════════════════════════════════════════════

class CrossAntennaAttention(nn.Module):
    """
    轻量跨天线注意力 (在 Transformer 前)。
    让 3 根天线的特征先交互，再进入主 Transformer。
    类似 SEA++ 的传感器相关性建模。
    """
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads,
                                          dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        """x: (batch, Nr=3, dim) → (batch, Nr=3, dim)"""
        out, _ = self.attn(x, x, x)
        return self.norm(x + out)


# ═══════════════════════════════════════════════════════════════
#  Transformer Block (复用 PerceptAlign 的设计)
# ═══════════════════════════════════════════════════════════════

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, mlp_ratio=4, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, num_heads,
                                          dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_ratio),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mlp_ratio, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask=None):
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm,
                                key_padding_mask=key_padding_mask,
                                need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


# ═══════════════════════════════════════════════════════════════
#  环境分类器 (域泛化对抗分支)
# ═══════════════════════════════════════════════════════════════

class EnvironmentClassifier(nn.Module):
    """
    环境分类器 + GRL。
    训练时通过梯度反转让 Encoder 学习环境无关特征。
    """
    def __init__(self, in_dim, n_envs=4, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, n_envs),
        )

    def forward(self, x, alpha=1.0):
        """x: (B, in_dim) → (B, n_envs)"""
        x_rev = grad_reverse(x, alpha)
        return self.net(x_rev)


# ═══════════════════════════════════════════════════════════════
#  频率增强
# ═══════════════════════════════════════════════════════════════

def frequency_augment(csi, mask_ratio=0.15, noise_std=0.05):
    """
    训练时数据增强:
      1. 随机 mask 15% 的子载波 (置零)
      2. 加高斯噪声

    输入/输出: (B, T, Nr, S, F)
    """
    if not csi.requires_grad:
        # eval 模式下不增强
        return csi

    B, T, Nr, S, F = csi.shape

    # 子载波 mask (每个 batch 样本独立)
    mask = (torch.rand(B, 1, 1, S, 1, device=csi.device) > mask_ratio).float()
    csi = csi * mask

    # 高斯噪声
    if noise_std > 0:
        noise = torch.randn_like(csi) * noise_std
        csi = csi + noise

    return csi


# ═══════════════════════════════════════════════════════════════
#  Deep CORAL 损失 (SEA++ 启发)
# ═══════════════════════════════════════════════════════════════

def deep_coral_loss(feat_list):
    """
    跨环境 CORAL 一致性损失。

    输入: feat_list = [(feat_env0, n0), (feat_env1, n1), ...]
    对每对环境计算协方差矩阵差异。

    这不是 source-target 对齐 (UDA)，而是 source-source 一致性 (DG)。
    鼓励模型在不同源环境中提取统计一致的特征。
    """
    if len(feat_list) < 2:
        dev = feat_list[0][0].device if feat_list else 'cpu'
        return torch.tensor(0.0, device=dev)

    def cov_matrix(x):
        n = x.shape[0]
        if n < 2:
            return torch.zeros(x.shape[1], x.shape[1], device=x.device)
        mu = x.mean(dim=0, keepdim=True)
        x_c = x - mu
        return (x_c.T @ x_c) / (n - 1)

    total = torch.tensor(0.0, device=feat_list[0][0].device)
    count = 0
    for i in range(len(feat_list)):
        for j in range(i + 1, len(feat_list)):
            fi, _ = feat_list[i]
            fj, _ = feat_list[j]
            if fi.shape[0] < 2 or fj.shape[0] < 2:
                continue
            ci = cov_matrix(fi)
            cj = cov_matrix(fj)
            d = fi.shape[1]
            total = total + ((ci - cj) ** 2).sum() / (4 * d * d)
            count += 1

    if count == 0:
        return total
    return total / count


# ═══════════════════════════════════════════════════════════════
#  主模型: PoseNetMMFi
# ═══════════════════════════════════════════════════════════════

class PoseNetMMFi(nn.Module):
    """
    改进版 PerceptAlign for MMFi。

    架构:
      CSI (B,T,3,114,4)
        → [频率增强] (训练时)
        → CSI Encoder (1D-CNN, 共享) → (B,T,3,256)
        → Feature Projection (256→D) → (B,T,3,D)
        → [MixStyle] (训练时, DG)
        → [跨天线注意力] → (B,T,3,D)
        → Token = LN(feat + temporal_emb + antenna_bias)
        → Flatten → (B, T×3, D)
        → Transformer (4 layers) → (B, T×3, D)
        → Reshape → (B, T, 3, D)
        → Concat antennas → (B, T, 3D)
        → MLP Decoder → (B, T, 17, 3)

      DG 分支:
        Transformer output → mean pool → GRL → Env Classifier
    """
    def __init__(self, num_keypoints=17, d_model=512, num_layers=4,
                 num_heads=8, num_receivers=3, max_seq_len=120,
                 n_envs=4, csi_channels=4, n_subcarriers=114):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.num_receivers = num_receivers
        self.max_seq_len = max_seq_len
        self.d_model = d_model

        # ── CSI Encoder (替代 ResNet34) ──────────────────────
        self.csi_encoder = CSIEncoder(in_channels=csi_channels, out_dim=256)

        # ── Feature Projection ───────────────────────────────
        self.feature_proj = nn.Linear(256, d_model)

        # ── MixStyle (DG) ────────────────────────────────────
        self.mixstyle = MixStyle(p=0.5, alpha=0.3)

        # ── 跨天线注意力 ─────────────────────────────────────
        self.antenna_attn = CrossAntennaAttention(d_model, num_heads=4)

        # ── Temporal Embedding ───────────────────────────────
        self.temporal_emb = nn.Parameter(
            torch.zeros(1, max_seq_len, d_model))
        nn.init.normal_(self.temporal_emb, std=0.02)

        # ── Antenna Bias ─────────────────────────────────────
        self.antenna_bias = nn.Parameter(
            torch.zeros(1, 1, num_receivers, d_model))
        nn.init.normal_(self.antenna_bias, std=0.02)

        # ── Token LayerNorm ──────────────────────────────────
        self.token_norm = nn.LayerNorm(d_model)

        # ── Transformer Encoder ──────────────────────────────
        self.transformer_blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, mlp_ratio=4, dropout=0.1)
            for _ in range(num_layers)
        ])
        self.transformer_norm = nn.LayerNorm(d_model)

        # ── Keypoint Decoder ─────────────────────────────────
        dec_in = d_model * num_receivers
        self.decoder = nn.Sequential(
            nn.Linear(dec_in, 1024),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_keypoints * 3),
        )

        # ── 环境分类器 (DG) ──────────────────────────────────
        self.env_classifier = EnvironmentClassifier(
            in_dim=d_model, n_envs=n_envs, hidden_dim=256)

        # ── 动作分类头 (解决均值塌陷) ────────────────────────
        self.action_classifier = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 27),
        )

    def forward(self, csi, mask=None, env_labels=None, alpha=1.0,
                return_features=False):
        """
        参数:
          csi:     (B, T, Nr, S, F) = (B, T, 3, 114, 4)
          mask:    (B, T) bool, True=valid
          env_labels: (B,) int, 环境标签 (训练时 DG 用)
          alpha:   GRL 强度
          return_features: 是否返回中间特征 (DG 损失用)

        返回:
          pose:    (B, T, 17, 3) 姿态预测
          outputs: dict (可选, 包含 DG 相关中间结果)
        """
        B, T, Nr, S, F = csi.shape

        # ── 频率增强 (训练时) ─────────────────────────────────
        if self.training:
            csi = frequency_augment(csi, mask_ratio=0.15, noise_std=0.03)

        # ── CSI Encoder ──────────────────────────────────────
        # (B, T, Nr, S, F) → (B*T*Nr, F, S)
        csi_flat = csi.reshape(B * T * Nr, S, F).permute(0, 2, 1)  # (B*T*Nr, 4, 114)

        # 分块处理避免 OOM
        chunk_size = B * 8 * Nr  # 每次处理 8 个时间步
        feat_chunks = []
        for i in range(0, csi_flat.shape[0], chunk_size):
            chunk = csi_flat[i:i + chunk_size]
            feat_chunks.append(self.csi_encoder(chunk))
        csi_feat = torch.cat(feat_chunks, dim=0)  # (B*T*Nr, 256)
        csi_feat = csi_feat.view(B, T, Nr, 256)   # (B, T, Nr, 256)

        # ── Feature Projection ───────────────────────────────
        f_proj = self.feature_proj(csi_feat)        # (B, T, Nr, D)

        # ── MixStyle (训练时, DG) ─────────────────────────────
        f_proj = self.mixstyle(f_proj)

        # ── 跨天线注意力 ─────────────────────────────────────
        # (B, T, Nr, D) → (B*T, Nr, D)
        f_ant = f_proj.reshape(B * T, Nr, self.d_model)
        f_ant = self.antenna_attn(f_ant)
        f_ant = f_ant.view(B, T, Nr, self.d_model)  # (B, T, Nr, D)

        # ── Token Construction ───────────────────────────────
        r_t = self.temporal_emb[:, :T, :]   # (1, T, D)
        r_t = r_t.unsqueeze(2)              # (1, T, 1, D)
        s_n = self.antenna_bias             # (1, 1, Nr, D)

        tokens = f_ant + r_t + s_n           # (B, T, Nr, D)
        tokens = self.token_norm(tokens)

        # ── Flatten → Transformer ────────────────────────────
        tokens = tokens.view(B, T * Nr, self.d_model)

        # Attention mask
        if mask is not None:
            # (B, T) → (B, T, Nr) → (B, T*Nr)
            token_mask = mask.unsqueeze(-1).expand(B, T, Nr)
            key_padding_mask = ~token_mask.reshape(B, T * Nr)
        else:
            key_padding_mask = None

        for block in self.transformer_blocks:
            if self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, key_padding_mask,
                                   use_reentrant=True)
            else:
                tokens = block(tokens, key_padding_mask=key_padding_mask)
        tokens = self.transformer_norm(tokens)

        # ── Reshape & Decode ─────────────────────────────────
        tokens = tokens.view(B, T, Nr, self.d_model)
        # Concat antennas: (B, T, Nr*D)
        tokens_cat = tokens.reshape(B, T, Nr * self.d_model)
        # Decode
        pose = self.decoder(tokens_cat)  # (B, T, 17*3)
        pose = pose.view(B, T, self.num_keypoints, 3)

        if not return_features:
            return pose

        # ── DG 分支: 环境分类 ────────────────────────────────
        # 全局特征: mean pool over T and Nr
        global_feat = tokens.mean(dim=(1, 2))   # (B, D)
        env_logits = self.env_classifier(global_feat, alpha=alpha)

        # Per-antenna 特征 (CORAL 用)
        ant_feats = tokens.mean(dim=1)  # (B, Nr, D)

        # 动作分类 (用全局特征，不经过 GRL)
        action_logits = self.action_classifier(global_feat)

        outputs = {
            "pose": pose,
            "env_logits": env_logits,
            "action_logits": action_logits, # (B, 27)
            "global_feat": global_feat,
            "ant_feats": ant_feats,         # (B, Nr, D)
            "csi_feat": csi_feat,           # (B, T, Nr, 256) pre-projection
        }
        return pose, outputs