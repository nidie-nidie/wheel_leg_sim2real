from pathlib import Path
import sys

from .contracts import FROZEN


def use_frozen_sources():
    for relative in ("dreamwaq_supermimic_official/src", "wheelleg_dreamwaq/training"):
        path = FROZEN / relative
        if not path.is_dir():
            raise FileNotFoundError(path)
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def require_frozen(module):
    if not Path(module.__file__).resolve().is_relative_to(FROZEN):
        raise ValueError(f"依赖未来自冻结训练源码：{module.__file__}")
