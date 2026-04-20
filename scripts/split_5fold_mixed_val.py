# scripts/split_5fold_mixed_val.py
# -*- coding: utf-8 -*-
"""
5-fold stratified split with mixed validation set.

전략:
  1. Full modality 샘플 (T1 + PET + SNP 모두 존재) → 5-fold StratifiedKFold로 test 배정
     → 각 full modality 샘플은 5 fold에 걸쳐 정확히 한 번만 test에 등장
  2. Val: test에 포함되지 않은 나머지 전체(full + missing)에서 ~15% stratified 추출
     → mixed (full + missing) 샘플로 구성 → early stopping용
  3. Train: 나머지 전부

출력:
  {out_dir}/
    fold1_train.csv, fold1_val.csv, fold1_test.csv
    fold2_train.csv, fold2_val.csv, fold2_test.csv
    ...
    fold5_train.csv, fold5_val.csv, fold5_test.csv
    split_summary.csv

사용법:
  python split_5fold_mixed_val.py \
    --csv /nasdata2/jh2ee/data/dataset/multimodal/adnc/adni_baseline_t1_pet_snp_adnc_128.csv \
    --out-dir /nasdata2/jh2ee/data/dataset/multimodal/adnc/data_split/adnc_5fold_mixed_val/ \
    --val-ratio 0.15 \
    --seed 42
"""

import os
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def parse_args():
    p = argparse.ArgumentParser(
        description="5-fold stratified split with mixed (full+missing) validation set"
    )
    p.add_argument("--csv", type=str, required=True,
                   help="원본 baseline CSV 경로")
    p.add_argument("--out-dir", type=str, required=True,
                   help="split CSV 저장 디렉토리")
    p.add_argument("--val-ratio", type=float, default=0.15,
                   help="val 비율 (test 제외 나머지 대비, default=0.15)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--t1-col", type=str, default="t1_path")
    p.add_argument("--pet-col", type=str, default="pet_path")
    p.add_argument("--snp-col", type=str, default="snp")
    p.add_argument("--label-col", type=str, default="label")
    p.add_argument("--exclude-snp-only", action="store_true",
                   help="SNP만 있는 샘플(T1, PET 모두 없음) 제거")
    return p.parse_args()


def is_non_empty(series: pd.Series) -> pd.Series:
    """Check whether each value is non-null and non-empty-string."""
    return series.notna() & (series.astype(str).str.strip() != "")


def count_stats(df, label_col, full_mask):
    """Return (total, full, missing, AD, NC) counts."""
    total = len(df)
    n_full = int(full_mask.sum()) if full_mask is not None else 0
    n_missing = total - n_full
    label_counts = df[label_col].value_counts()
    n_ad = int(label_counts.get("AD", 0))
    n_nc = int(label_counts.get("NC", 0))
    return total, n_full, n_missing, n_ad, n_nc


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # ---- Load data ----
    df = pd.read_csv(args.csv)
    print(f"{'='*70}")
    print(f"Input CSV : {args.csv}")
    print(f"Output dir: {args.out_dir}")
    print(f"Total samples: {len(df)}")
    print(f"{'='*70}")

    # ---- SNP-only 제거 (옵션) ----
    if args.exclude_snp_only:
        snp_only_mask = (
            ~is_non_empty(df[args.t1_col])
            & ~is_non_empty(df[args.pet_col])
            & is_non_empty(df[args.snp_col])
        )
        n_excluded = int(snp_only_mask.sum())
        df = df[~snp_only_mask].reset_index(drop=True)
        print(f"SNP-only 제거: {n_excluded}개 → 남은 샘플: {len(df)}")

    # ---- Full / Missing modality mask ----
    full_mask = (
        is_non_empty(df[args.t1_col])
        & is_non_empty(df[args.pet_col])
        & is_non_empty(df[args.snp_col])
    )
    df_full = df[full_mask].reset_index(drop=True)
    df_missing = df[~full_mask].reset_index(drop=True)

    print(f"Full modality : {len(df_full)}  {df_full[args.label_col].value_counts().to_dict()}")
    print(f"Missing modal.: {len(df_missing)}  {df_missing[args.label_col].value_counts().to_dict()}")
    print(f"{'='*70}\n")

    # ---- Step 1: 5-fold StratifiedKFold on full modality → test assignment ----
    full_labels = df_full[args.label_col].values
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)

    # Collect fold assignments: list of (train_full_idx, test_full_idx)
    fold_splits = list(skf.split(np.arange(len(df_full)), full_labels))

    # ---- Build per-fold splits ----
    summary_rows = []

    for fold_idx, (train_full_idx, test_full_idx) in enumerate(fold_splits):
        fold_num = fold_idx + 1  # 1-based fold numbering
        print(f"--- Fold {fold_num} ---")

        # Test: full modality samples in this fold's test partition
        df_test = df_full.iloc[test_full_idx].reset_index(drop=True)

        # Remaining pool = full modality NOT in test + ALL missing modality
        df_remaining_full = df_full.iloc[train_full_idx].reset_index(drop=True)
        df_remaining = pd.concat([df_remaining_full, df_missing], ignore_index=True)

        # Step 2: Val split from remaining via StratifiedShuffleSplit
        remaining_labels = df_remaining[args.label_col].values
        sss = StratifiedShuffleSplit(
            n_splits=1,
            test_size=args.val_ratio,
            random_state=args.seed + fold_idx,  # different seed per fold for diversity
        )
        train_rem_idx, val_rem_idx = next(sss.split(np.arange(len(df_remaining)), remaining_labels))

        df_val = df_remaining.iloc[val_rem_idx].reset_index(drop=True)
        df_train = df_remaining.iloc[train_rem_idx].reset_index(drop=True)

        # ---- Compute full/missing mask for each split ----
        def _full_mask_for(subset):
            return (
                is_non_empty(subset[args.t1_col])
                & is_non_empty(subset[args.pet_col])
                & is_non_empty(subset[args.snp_col])
            )

        train_fm = _full_mask_for(df_train)
        val_fm = _full_mask_for(df_val)
        test_fm = _full_mask_for(df_test)

        # ---- Save CSVs ----
        train_path = os.path.join(args.out_dir, f"fold{fold_num}_train.csv")
        val_path = os.path.join(args.out_dir, f"fold{fold_num}_val.csv")
        test_path = os.path.join(args.out_dir, f"fold{fold_num}_test.csv")

        df_train.to_csv(train_path, index=False)
        df_val.to_csv(val_path, index=False)
        df_test.to_csv(test_path, index=False)

        # ---- Statistics ----
        for set_name, subset, fm in [
            ("train", df_train, train_fm),
            ("val", df_val, val_fm),
            ("test", df_test, test_fm),
        ]:
            total, n_full, n_missing, n_ad, n_nc = count_stats(subset, args.label_col, fm)
            summary_rows.append({
                "fold": fold_num,
                "set": set_name,
                "total": total,
                "full": n_full,
                "missing": n_missing,
                "AD": n_ad,
                "NC": n_nc,
            })
            print(f"  {set_name:5s}: total={total:5d}  full={n_full:4d}  missing={n_missing:4d}  AD={n_ad:4d}  NC={n_nc:4d}")

        print()

    # ---- Save split_summary.csv ----
    df_summary = pd.DataFrame(summary_rows)
    summary_path = os.path.join(args.out_dir, "split_summary.csv")
    df_summary.to_csv(summary_path, index=False)

    print(f"{'='*70}")
    print(f"Split summary saved to: {summary_path}")
    print(f"Split CSVs saved to   : {args.out_dir}")
    print(f"{'='*70}")

    # ---- Print full summary table ----
    print(f"\n{'='*70}")
    print("Split Summary Table")
    print(f"{'='*70}")
    print(f"{'fold':>4s}  {'set':>5s}  {'total':>6s}  {'full':>5s}  {'missing':>7s}  {'AD':>5s}  {'NC':>5s}")
    print(f"{'-'*4}  {'-'*5}  {'-'*6}  {'-'*5}  {'-'*7}  {'-'*5}  {'-'*5}")
    for row in summary_rows:
        print(
            f"{row['fold']:4d}  {row['set']:>5s}  {row['total']:6d}  {row['full']:5d}  "
            f"{row['missing']:7d}  {row['AD']:5d}  {row['NC']:5d}"
        )
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
