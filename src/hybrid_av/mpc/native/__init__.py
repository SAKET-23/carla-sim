"""Compiled (C99, ctypes) linearize_horizon. build() (`make native`) compiles linearize.c with the system cc; load()
returns the library or None (not built, out of date, or fails to load), in which case callers use the pure-Python path.
load() never compiles: it runs inside the control loop, and a compile there makes the first ticks late."""

import ctypes
import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np

_DIR = Path(__file__).parent
_SRC = _DIR / "linearize.c"
_LIB = _DIR / "liblinearize.so"  # .so on macOS too: ctypes does not care about the suffix
_log = logging.getLogger(__name__)
_fn = False  # False: not tried yet; None: unavailable


def build() -> Path:
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        raise RuntimeError("no C compiler (cc/gcc/clang) on PATH")
    cmd = [cc, "-O2", "-std=c99", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(_LIB), str(_SRC), "-lm"]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return _LIB


def load():
    global _fn
    if _fn is False:
        try:
            if not _LIB.exists() or _LIB.stat().st_mtime < _SRC.stat().st_mtime:
                raise RuntimeError(f"{_LIB.name} missing or older than {_SRC.name}; run `make native`")
            f = ctypes.CDLL(str(_LIB)).linearize_horizon
            P = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
            f.argtypes = [ctypes.c_int, P, P, P, ctypes.c_double, P, P, P]
            f.restype = None
            _fn = f
        except (OSError, RuntimeError) as e:
            _log.warning("compiled linearize unavailable, using Python: %s", getattr(e, "stderr", None) or e)
            _fn = None
    return _fn


def linearize_horizon(x_traj, u_traj, p, dt):
    """Same contract as hybrid_av.mpc.linearize.linearize_horizon; None if the library is unavailable."""
    f = load()
    if f is None:
        return None
    n = len(u_traj)
    x, u = np.ascontiguousarray(x_traj, np.float64), np.ascontiguousarray(u_traj, np.float64)
    A, B, c = np.empty((n, 6, 6)), np.empty((n, 6, 2)), np.empty((n, 6))
    f(n, x, u, np.array([p.m, p.Iz, p.a, p.b, p.Cf, p.Cr]), dt, A, B, c)
    return A, B, c
