"""Tests for hydrogen_ml.safe_pickle: plain data loads, anything that names other code is refused."""

import os
import pickle

import numpy as np
import pytest

from hydrogen_ml import safe_pickle as SP


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo should-not-run",))


def test_plain_data_round_trip(tmp_path):
    obj = {"random1": {"bulk_mpid": "mp-1", "ads_symbols": "*H", "miller_index": (1, 1, 1), "shift": 0.25,
                       "top": True, "class": 0, "anomaly": None}, "ids": [1, 2, 3], "s": {1, 2}}
    p = tmp_path / "a.pkl"
    p.write_bytes(pickle.dumps(obj, protocol=4))
    assert SP.safe_load(p) == obj
    assert SP.globals_in(p) == {} or set(SP.globals_in(p)) <= {"builtins.set"}


def test_numpy_arrays_and_scalars_allowed():
    obj = {"x": np.arange(6, dtype=np.float32).reshape(2, 3), "e": np.float64(-1.5), "i": np.int64(3)}
    out = SP.safe_loads(pickle.dumps(obj, protocol=4))
    assert np.array_equal(out["x"], obj["x"]) and out["x"].dtype == np.float32
    assert out["e"] == -1.5 and out["i"] == 3


def test_code_is_refused(tmp_path):
    data = pickle.dumps(_Evil(), protocol=4)
    with pytest.raises(pickle.UnpicklingError, match="refused global"):
        SP.safe_loads(data)
    p = tmp_path / "evil.pkl"
    p.write_bytes(data)
    assert any("system" in g for g in SP.globals_in(p))


def test_globals_in_names_what_the_pickle_would_look_up(tmp_path):
    p = tmp_path / "plain.pkl"
    p.write_bytes(pickle.dumps({"a": np.arange(3), "b": [np.arange(2.0), np.float64(1.0)]}))
    got = set(SP.globals_in(p))
    assert got and got <= {f"{m}.{n}" for m, n in SP.ALLOWED}

    class Bad:
        def __reduce__(self):
            return os.system, ("exit 0",)

    q = tmp_path / "bad.pkl"
    q.write_bytes(pickle.dumps(Bad()))
    assert set(SP.globals_in(q)) == {f"{os.system.__module__}.system"}
