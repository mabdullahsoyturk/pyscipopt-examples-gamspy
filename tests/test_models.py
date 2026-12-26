"""Run every GAMSPy model and compare it with the recorded oracle.

`oracle/expected*.json` maps each model file to
  source    upstream file the model was translated from
  kind      executed   : value obtained by running the upstream code (see oracle/)
            published  : value printed in the upstream text or saved notebook output
            derived    : value computed independently of GAMSPy (closed form, other solver)
            none       : no reference value exists; the model is only run
  note      optional remark (e.g. alternative optima, known upstream issue)
  rtol/atol optional tolerances (default 1e-6 / 1e-6)
  expected  subset of the dict returned by the model's solve()
"""

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CASES = {}
for _file in sorted((ROOT / "oracle").glob("expected*.json")):
    CASES.update(json.loads(_file.read_text()))
MODELS = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "models").rglob("*.py") if not p.name.startswith("_"))


def load(rel):
    path = ROOT / rel
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(rel.replace("/", "_").removesuffix(".py"), path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


def check(actual, expected, rtol, atol, where):
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{where}: expected a mapping, got {actual!r}"
        for key, value in expected.items():
            assert key in actual, f"{where}: missing key {key!r}"
            check(actual[key], value, rtol, atol, f"{where}[{key!r}]")
    elif isinstance(expected, (list, tuple)):
        assert len(actual) == len(expected), f"{where}: length {len(actual)} != {len(expected)}"
        for n, (a, e) in enumerate(zip(actual, expected)):
            check(a, e, rtol, atol, f"{where}[{n}]")
    elif isinstance(expected, (bool, str)) or expected is None:
        assert actual == expected, f"{where}: {actual!r} != {expected!r}"
    else:
        assert math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol), f"{where}: {actual} != {expected}"


def test_every_model_has_an_oracle_entry():
    assert sorted(CASES) == MODELS


@pytest.mark.parametrize("rel", MODELS)
def test_model(rel):
    case = CASES[rel]
    result = load(rel).solve()
    if case["kind"] == "none":
        assert case.get("note"), "a model without a reference value needs a note explaining why"
        return
    assert case["expected"], "an oracle entry needs at least one expected value"
    check(result, case["expected"], case.get("rtol", 1e-6), case.get("atol", 1e-6), rel)
