# adclip/utils/logger.py
# -*- coding: utf-8 -*-

import os
import logging
from datetime import datetime


def setup_logger(log_dir: str, name: str = "adclip"):
    """콘솔 + 파일 로거 구성."""
    os.makedirs(log_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"{name}_{ts}.log")

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False  # 루트 로거로 전파 차단 (중복 출력 방지)

    fmt = logging.Formatter("%(asctime)s  %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.info(f"log → {log_path}")
    return logger
