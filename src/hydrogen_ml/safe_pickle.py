"""Read pickle files from outside sources without running code from them.

A pickle can name any Python function and have it called while loading (that is how objects are rebuilt), so
`pickle.load` on a downloaded file can run code. `safe_load` refuses every such name except a short list of
plain-data constructors from numpy (arrays, scalars, dtypes), so only dicts, lists, tuples, strings, numbers and
numpy arrays can come out. Files that need anything else raise `pickle.UnpicklingError` naming the refused global.

Used for the Open Catalyst metadata files of DA2 (OC22) and DA3 (OC20).
"""

from __future__ import annotations

import pickle
import pickletools
from collections import Counter
from pathlib import Path

# Plain-data constructors only: they build arrays, scalars and dtypes from bytes and never call user code.
ALLOWED = frozenset({
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    ("builtins", "set"), ("builtins", "frozenset"), ("builtins", "complex"),
    ("collections", "OrderedDict"),
})


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"refused global {module}.{name}")
        return super().find_class(module, name)

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("refused persistent id")


def safe_load(path: Path):
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()


def safe_loads(data: bytes):
    import io
    return SafeUnpickler(io.BytesIO(data)).load()


def globals_in(path: Path) -> Counter:
    """Names of the globals a pickle would look up, read from its opcodes without loading it."""
    seen: Counter = Counter()
    strings: list[str] = []
    memo: dict[int, str] = {}  # strings that the pickle stores once and calls back by number
    with open(path, "rb") as f:
        for op, arg, _ in pickletools.genops(f):
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                strings = (strings + [arg])[-2:]
            elif op.name == "MEMOIZE":
                memo[len(memo)] = strings[-1] if strings else "?"
            elif op.name in ("PUT", "BINPUT", "LONG_BINPUT"):
                memo[int(arg)] = strings[-1] if strings else "?"
            elif op.name in ("GET", "BINGET", "LONG_BINGET"):
                strings = (strings + [memo.get(int(arg), "?")])[-2:]
            elif op.name == "GLOBAL":
                seen[arg.replace(" ", ".")] += 1
            elif op.name == "STACK_GLOBAL":
                seen[".".join(strings)] += 1
    return seen
