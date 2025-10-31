import logging
import os
from pathlib import Path
from typing import Iterable


def ensure_dirs(*paths: Iterable[os.PathLike]):
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


def get_logger(name: str = "app", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    ch = logging.StreamHandler()
    ch.setLevel(level)
    fmt = logging.Formatter("[%(levelname)s] %(name)s: %(message)s")
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger
