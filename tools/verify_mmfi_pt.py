"""
验证 MMFi 预处理输出格式是否与 PerceptAlign 兼容。

用法:
    python tools/verify_mmfi_pt.py --pt_dir data/preprocessed_actions/MMFi/pt
"""
import argparse
import glob
import os
import sys
import torch


def check_pt(path):
    data = torch.load(path, map_location="cpu")
    issues = []

    # csi_data: [T, Nr=3, 3, H, W]
    csi = data.get("csi_data")
    if csi is None:
        issues.append("Missing csi_data")
    else:
        if csi.dim() != 5:
            issues.append("csi_data should be 5D, got %dD" % csi.dim())
        elif csi.shape[1] != 3 or csi.shape[2] != 3:
            issues.append("csi_data shape should be [T,3,3,H,W], got %s" % str(tuple(csi.shape)))
        if torch.isnan(csi).any():
            issues.append("csi_data contains NaN")

    # keypoints: [T, K, 3]
    kp = data.get("keypoints")
    if kp is None:
        issues.append("Missing keypoints")
    else:
        if kp.dim() != 3 or kp.shape[2] != 3:
            issues.append("keypoints shape should be [T,K,3], got %s" % str(tuple(kp.shape)))
        if csi is not None and kp.shape[0] != csi.shape[0]:
            issues.append("T mismatch: csi=%d vs kp=%d" % (csi.shape[0], kp.shape[0]))

    return data, issues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt_dir", type=str, required=True)
    parser.add_argument("--max_files", type=int, default=5)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.pt_dir, "*.pt")))
    if not files:
        print("[ERROR] No .pt files found in:", args.pt_dir)
        sys.exit(1)

    print("Found %d .pt files in %s" % (len(files), args.pt_dir))
    print("Checking first %d..." % min(args.max_files, len(files)))

    all_ok = True
    for path in files[:args.max_files]:
        name = os.path.basename(path)
        data, issues = check_pt(path)

        if issues:
            print("\n[FAIL] %s:" % name)
            for iss in issues:
                print("  - %s" % iss)
            all_ok = False
        else:
            csi = data["csi_data"]
            kp = data["keypoints"]
            print("\n[OK] %s" % name)
            print("  csi_data:  %s  dtype=%s  range=[%.3f, %.3f]" % (
                str(tuple(csi.shape)), csi.dtype,
                csi.min().item(), csi.max().item()))
            print("  keypoints: %s  dtype=%s  range=[%.4f, %.4f]" % (
                str(tuple(kp.shape)), kp.dtype,
                kp.min().item(), kp.max().item()))
            print("  scene=%s  user=%s  action=%s  layout=%s" % (
                data.get("scene", "?"), data.get("user", "?"),
                data.get("action", "?"), data.get("layout", "?")))

    if all_ok:
        print("\n[ALL OK] 所有文件格式正确, 可以开始训练。")
    else:
        print("\n[WARNING] 部分文件有问题, 请检查。")


if __name__ == "__main__":
    main()