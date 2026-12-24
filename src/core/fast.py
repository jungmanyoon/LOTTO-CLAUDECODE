"""Rust 로 옮긴 계산(src/native)을 불러온다.

미리 지은 파일을 src/native/bin 에 함께 두므로 따로 설치할 것이 없다. 맞는 파일이 없는 컴퓨터에서는 native 가 None 이고,
부르는 쪽이 numpy 로 같은 답을 낸다(느릴 뿐이다). LOTTO_NATIVE=0 이면 일부러 numpy 를 쓴다.
"""

import importlib.util
import logging
import os
from pathlib import Path
import platform
import sys

VERSION = "1.3.0"  # src/native/Cargo.toml 의 version. 계산 규칙을 바꾸면 함께 올리고 파일을 다시 짓는다.
THREADS = max(1, min(4, os.cpu_count() or 1))
_FILE = {"win32": "lotto_fast.pyd", "linux": "lotto_fast.abi3.so"}.get(sys.platform)


def _load():
    if os.environ.get("LOTTO_NATIVE") == "0" or not _FILE or platform.machine().lower() not in ("amd64", "x86_64"):
        return None
    log = logging.getLogger(__name__)
    module = sys.modules.get("lotto_fast")  # 같은 프로그램 안에서 두 번 켤 수 없다.
    if module is None:
        path = Path(__file__).resolve().parents[1] / "native" / "bin" / _FILE
        try:
            spec = importlib.util.spec_from_file_location("lotto_fast", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        except (ImportError, OSError) as error:
            log.warning("[빠른 계산] %s 을 읽지 못해 numpy 로 계산합니다: %s", path.name, error)
            return None
        sys.modules["lotto_fast"] = module
    if module.__version__ != VERSION:
        log.warning("[빠른 계산] 판이 달라(%s, 필요한 판 %s) numpy 로 계산합니다", module.__version__, VERSION)
        return None
    return module


native = _load()
