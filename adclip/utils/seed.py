# adclip/utils/seed.py
# -*- coding: utf-8 -*-

import os
import random
import numpy as np
import torch

def seed_everything(seed: int = 42):
    """재현성을 위한 시드 고정."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 아래는 성능/재현성 trade-off가 있음
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
