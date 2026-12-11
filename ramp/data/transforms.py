# ramp/data/transforms.py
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
    Default behavior:
      - always load the image path and convert it to a tensor.
      - apply orientation/resize/intensity only to modalities whose transform flag is on.

    Note:
      - if the transform flag is off, that modality keeps its original spatial shape.
      - in that case, if sample shapes differ within a batch, stacking in collate may be impossible.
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
