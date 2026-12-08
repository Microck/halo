"""Load the optional generic Linux CPU extension shipped with the source checkout."""

import ctypes as ct
import platform
import sys
from pathlib import Path


def load_cpu_extension():
    if sys.platform != "linux" or platform.machine() != "x86_64":
        return None
    try:
        return ct.CDLL(str(Path(__file__).with_name("tekken-cpu-x86_64.so")))
    except OSError:
        return None
