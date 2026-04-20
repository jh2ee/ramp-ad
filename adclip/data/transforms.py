# adclip/data/transforms.py
# -*- coding: utf-8 -*-

from typing import Tuple
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    ResizeWithPadOrCropd,
    ScaleIntensityRanged,
    EnsureTyped,
)


def build_monai_transforms(
    t1_img_size: Tuple[int, int, int],
    pet_img_size: Tuple[int, int, int],
    apply_t1_transform: bool = False,
    apply_pet_transform: bool = False,
):
    """
    기본 동작:
      - 항상 image path를 로드하여 tensor로 변환한다.
      - transform flag가 켜진 modality에 대해서만 orientation/resize/intensity를 적용한다.

    주의:
      - transform flag를 끄면 해당 modality는 원본 spatial shape를 유지한다.
      - 이 경우 batch 내 샘플 shape이 서로 다르면 collate에서 stack이 불가능할 수 있다.
    """
    keys = ("t1", "pet")
    tx = [
        LoadImaged(keys=keys, allow_missing_keys=True),
        EnsureChannelFirstd(keys=keys, allow_missing_keys=True),
    ]

    if apply_t1_transform:
        tx.extend([
            Orientationd(keys=("t1",), axcodes="RAS", allow_missing_keys=True),
            ResizeWithPadOrCropd(keys=("t1",), spatial_size=t1_img_size, allow_missing_keys=True),
            ScaleIntensityRanged(
                keys=("t1",),
                a_min=0.0,
                a_max=1.0,
                b_min=0.0,
                b_max=1.0,
                clip=True,
                allow_missing_keys=True,
            ),
        ])

    if apply_pet_transform:
        tx.extend([
            Orientationd(keys=("pet",), axcodes="RAS", allow_missing_keys=True),
            ResizeWithPadOrCropd(keys=("pet",), spatial_size=pet_img_size, allow_missing_keys=True),
            ScaleIntensityRanged(
                keys=("pet",),
                a_min=0.0,
                a_max=1.0,
                b_min=0.0,
                b_max=1.0,
                clip=True,
                allow_missing_keys=True,
            ),
        ])

    tx.append(EnsureTyped(keys=keys, allow_missing_keys=True))
    return Compose(tx)
