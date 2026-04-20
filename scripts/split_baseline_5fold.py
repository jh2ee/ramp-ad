# scripts/split_baseline_5fold.py
# -*- coding: utf-8 -*-
"""
Baseline 데이터셋을 5-fold stratified split.

전략:
  1. Full modality 샘플 (T1 + PET + SNP 모두 존재) → 5-fold stratified split (label 기준)
  2. Missing modality 샘플 → 모든 fold에서 train에 추가
  3. Val/Test fold는 full modality만 포함 → 공정한 평가

출력:
  {out_dir}/
    fold0_train.csv, fold0_val.csv
    fold1_train.csv, fold1_val.csv
    ...
    fold4_train.csv, fold4_val.csv
    split_summary.txt

사용법:
  python split_baseline_5fold.py \
    --csv /nasdata2/jh2ee/data/dataset/multimodal/adnc/adni_baseline_t1_pet_snp_adnc.csv \
    --out-dir /nasdata2/jh2ee/data/dataset/multimodal/adnc/5fold_split \
    --seed 42
"""

import os
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold


def parse_args():
    p = argparse.ArgumentParser("5-fold stratified split for baseline data")
    p.add_argument("--csv", type=str, required=True, help="원본 baseline CSV 경로")
    p.add_argument("--out-dir", type=str, required=True, help="split CSV 저장 디렉토리")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--t1-col", type=str, default="t1_path")
    p.add_argument("--pet-col", type=str, default="pet_path")
    p.add_argument("--snp-col", type=str, default="snp")
    p.add_argument("--label-col", type=str, default="label")
    p.add_argument("--subject-col", type=str, default="ptid",
                   help="Subject ID 컬럼 (같은 환자가 train/val에 중복되지 않도록)")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    print(f"Total samples: {len(df)}")

    # ---- Full / Missing 분리 ----
    has_t1 = df[args.t1_col].notna() & (df[args.t1_col].astype(str).str.strip() != "")
    has_pet = df[args.pet_col].notna() & (df[args.pet_col].astype(str).str.strip() != "")
    has_snp = df[args.snp_col].notna() & (df[args.snp_col].astype(str).str.strip() != "")

    is_full = has_t1 & has_pet & has_snp
    df_full = df[is_full].reset_index(drop=True)
    df_missing = df[~is_full].reset_index(drop=True)

    print(f"Full modality:    {len(df_full)}")
    print(f"  label dist:     {df_full[args.label_col].value_counts().to_dict()}")
    print(f"Missing modality: {len(df_missing)}")
    print(f"  label dist:     {df_missing[args.label_col].value_counts().to_dict()}")

    # ---- Subject-level split (subject ID 기준) ----
    # full modality 샘플에서 subject별로 label 확인
    # (같은 subject가 여러 행일 수 있으므로 subject 단위로 split)
    full_subjects = df_full[[args.subject_col, args.label_col]].drop_duplicates(subset=args.subject_col)
    subject_ids = full_subjects[args.subject_col].values
    subject_labels = full_subjects[args.label_col].values

    print(f"\nFull modality unique subjects: {len(subject_ids)}")

    # ---- Stratified K-Fold (subject 단위) ----
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)

    summary_lines = []
    summary_lines.append(f"Dataset: {args.csv}")
    summary_lines.append(f"Total: {len(df)}, Full: {len(df_full)}, Missing: {len(df_missing)}")
    summary_lines.append(f"Seed: {args.seed}, N-folds: {args.n_folds}")
    summary_lines.append(f"Split unit: subject ({args.subject_col})")
    summary_lines.append("")

    for fold_idx, (train_subj_idx, val_subj_idx) in enumerate(skf.split(subject_ids, subject_labels)):
        train_subjects = set(subject_ids[train_subj_idx])
        val_subjects = set(subject_ids[val_subj_idx])

        # subject ID로 full modality 샘플 분할
        full_train = df_full[df_full[args.subject_col].isin(train_subjects)]
        full_val = df_full[df_full[args.subject_col].isin(val_subjects)]

        # train = full_train + missing 전체
        fold_train = pd.concat([full_train, df_missing], ignore_index=True)
        fold_val = full_val.reset_index(drop=True)

        # 저장
        train_path = os.path.join(args.out_dir, f"fold{fold_idx}_train.csv")
        val_path = os.path.join(args.out_dir, f"fold{fold_idx}_val.csv")
        fold_train.to_csv(train_path, index=False)
        fold_val.to_csv(val_path, index=False)

        # 통계
        train_labels = fold_train[args.label_col].value_counts().to_dict()
        val_labels = fold_val[args.label_col].value_counts().to_dict()
        train_full_count = len(full_train)
        train_missing_count = len(df_missing)

        line = (
            f"Fold {fold_idx}: "
            f"Train={len(fold_train)} (full={train_full_count}, missing={train_missing_count}) {train_labels} | "
            f"Val={len(fold_val)} (full only) {val_labels}"
        )
        print(line)
        summary_lines.append(line)

    # ---- Summary 저장 ----
    summary_path = os.path.join(args.out_dir, "split_summary.txt")
    with open(summary_path, "w") as f:
        f.write("\n".join(summary_lines) + "\n")
    print(f"\nSummary → {summary_path}")
    print(f"Split CSVs → {args.out_dir}/")


if __name__ == "__main__":
    main()
