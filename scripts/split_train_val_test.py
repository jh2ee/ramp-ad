#!/usr/bin/env python3
"""
단일 CSV를 train/val/test로 분할.

전략:
  - Full modality 샘플을 label 기준 stratified split → test(20%), val(20%), train(60%)
  - Missing modality 샘플은 전부 train에 추가
  - label 비율, missing 비율을 최대한 유지

출력:
  {out_dir}/train.csv, val.csv, test.csv
"""

import argparse
import os
import csv
from collections import defaultdict
from sklearn.model_selection import StratifiedShuffleSplit


def read_csv(path):
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)
    return fieldnames, rows


def is_full_modality(row):
    return bool(row.get("t1_path", "").strip() and
                row.get("pet_path", "").strip() and
                row.get("snp", "").strip())


def write_csv(path, fieldnames, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=str, required=True)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--test-ratio", type=float, default=0.2,
                   help="Full modality 중 test 비율")
    p.add_argument("--val-ratio", type=float, default=0.2,
                   help="Full modality 중 val 비율 (test 제외 후 기준)")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    fieldnames, rows = read_csv(args.csv)

    full_rows = [r for r in rows if is_full_modality(r)]
    missing_rows = [r for r in rows if not is_full_modality(r)]

    labels_full = [r["label"] for r in full_rows]

    print(f"전체: {len(rows)}  (full: {len(full_rows)}, missing: {len(missing_rows)})")
    label_counts = defaultdict(int)
    for l in labels_full:
        label_counts[l] += 1
    print(f"Full modality label 분포: {dict(label_counts)}")

    # Step 1: full에서 test 분리
    sss_test = StratifiedShuffleSplit(n_splits=1, test_size=args.test_ratio, random_state=args.seed)
    trainval_idx, test_idx = next(sss_test.split(full_rows, labels_full))

    test_rows = [full_rows[i] for i in test_idx]
    trainval_full = [full_rows[i] for i in trainval_idx]
    labels_trainval = [r["label"] for r in trainval_full]

    # Step 2: trainval_full에서 val 분리
    # val_ratio는 원래 full 대비 비율이므로, trainval 내에서의 비율로 재계산
    # 원래 full 200개 중 test 40(20%), 남은 160 중 val 40 → val은 trainval의 25%
    val_ratio_in_trainval = args.val_ratio / (1.0 - args.test_ratio)
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio_in_trainval, random_state=args.seed + 7)
    train_idx, val_idx = next(sss_val.split(trainval_full, labels_trainval))

    val_rows = [trainval_full[i] for i in val_idx]
    train_full_rows = [trainval_full[i] for i in train_idx]

    # Step 3: train = train_full + missing 전체
    train_rows = train_full_rows + missing_rows

    # 통계 출력
    def stats(name, data):
        lc = defaultdict(int)
        fc = 0
        for r in data:
            lc[r["label"]] += 1
            if is_full_modality(r):
                fc += 1
        print(f"  {name:6s}: {len(data):5d}  (full={fc}, missing={len(data)-fc})  labels={dict(lc)}")

    print("\n=== Split 결과 ===")
    stats("train", train_rows)
    stats("val", val_rows)
    stats("test", test_rows)

    # 저장
    write_csv(os.path.join(args.out_dir, "train.csv"), fieldnames, train_rows)
    write_csv(os.path.join(args.out_dir, "val.csv"), fieldnames, val_rows)
    write_csv(os.path.join(args.out_dir, "test.csv"), fieldnames, test_rows)

    print(f"\n저장 완료 → {args.out_dir}/")


if __name__ == "__main__":
    main()
