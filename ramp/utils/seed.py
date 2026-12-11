# ramp/utils/seed.py
# -*- coding: utf-8 -*-

import os
import random
import numpy as np
import torch

def seed_everything(seed: int = 42):
    """Fix seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # the following has a performance/reproducibility trade-off
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
