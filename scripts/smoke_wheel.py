"""Check one clean wheel installation from outside the checkout.

Use absolute PY, SMOKE, WHEEL and EXTERNAL_ROOT paths, clean pip settings and
report-capable pip. Repeat in a fresh directory for MODE=base and MODE=pandas.
Optionally set CONSTRAINTS to an absolute file restricting declared dependencies.

    set -eu
    cd "$(mktemp -d "$EXTERNAL_ROOT/cell.XXXXXXXX")"
    "$PY" -I -m venv env
    cp "$SMOKE" smoke_wheel.py
    code='from pathlib import Path; import sys; print(Path(sys.argv[1]).as_uri())'
    uri=$(env/bin/python -I -c "$code" "$WHEEL")
    case "$MODE" in base) pkg=causers ;; pandas) pkg='causers[pandas]' ;; *) exit 2 ;; esac
    set -- ${CONSTRAINTS:+-c "$CONSTRAINTS"}
    env/bin/python -I -m pip install --report install.json "$@" "$pkg @ $uri"
    env/bin/python -I -m pip check
    env/bin/python -I -m pip freeze --all
    env/bin/python -I smoke_wheel.py "$MODE" --wheel "$WHEEL"
"""

import argparse
import hashlib
import json
import math
import sys
from importlib import import_module, metadata
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path


def _check_install(wheel: Path, mode: str) -> None:
    report = json.loads(Path("install.json").read_text())
    (entry,) = [item for item in report["install"] if item["metadata"]["name"] == "causers"]
    download = entry["download_info"]
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    print(mode, wheel, digest, sys.executable)
    assert download["url"] == wheel.as_uri(), download["url"]
    archive = download["archive_info"]
    if "hashes" in archive:
        assert archive["hashes"]["sha256"] == digest
    else:
        assert archive["hash"] == f"sha256={digest}"
    assert entry["requested"] and entry["is_direct"]
    if "requested_extras" in entry:
        assert entry["requested_extras"] == (["pandas"] if mode == "pandas" else [])
    for name in ("causers", "polars", "numpy", "pandas", "pyarrow"):
        excluded = mode == "base" and name in ("pandas", "pyarrow")
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            if not excluded:
                raise
            version = "absent"
        else:
            assert not excluded, f"Unexpected {name} {version} in base install"
        print(name, version)

    import causers

    native = import_module("causers._causers")
    dist = metadata.distribution("causers")
    assert dist.version == entry["metadata"]["version"]
    owned = {Path(file.locate()).resolve() for file in dist.files or ()}
    prefix = Path(sys.prefix).resolve()
    for module in (causers, native):
        assert module.__file__ is not None
        path = Path(module.__file__).resolve(strict=True)
        print(module.__name__, path)
        assert path.is_relative_to(prefix) and path in owned, path
        if module is native:
            assert path.name.endswith(tuple(EXTENSION_SUFFIXES)), path


def _main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=("base", "pandas"))
    parser.add_argument("--wheel", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or not sys.flags.isolated or sys.prefix == sys.base_prefix:
        parser.error("run with a fresh venv's python -I and assertions enabled")
    _check_install(args.wheel, args.mode)

    import causers
    import polars as pl

    x = [2.0, 4.0, 6.0, 1.0, 2.0, 5.0, 10.0]
    data = {"T": [1, 1, 1, 0, 0, 0, 0], "x": x, "y": [1 + 2 * v for v in x]}
    frame = import_module("pandas").DataFrame if args.mode == "pandas" else pl.DataFrame
    df = frame(data)

    fit = causers.linear_regression(df, ["x"], "y")
    assert isinstance(fit, causers.LinearRegressionResult), type(fit)
    print("coefficients", fit.coefficients, "intercept", fit.intercept)
    assert len(fit.coefficients) == 1 and abs(fit.coefficients[0] - 2) < 1e-10
    assert fit.intercept is not None and abs(fit.intercept - 1) < 1e-10

    balance = causers.balance_check(df, "T", ["x"])
    assert isinstance(balance, causers.BalanceCheckResult), type(balance)
    print("treated", balance.n_treated, "control", balance.n_control, "smd", balance.smd)
    assert (balance.n_treated, balance.n_control) == (3, 4)
    expected = (4 - 4.5) / math.sqrt((4 + 49 / 3) / 2)
    assert abs(balance.smd["x"] - expected) < 1e-10

    constant = frame({"x": [0.0, 0.0, 0.0, 3.0, 3.0], "y": [58.55112819367977] * 5})
    result = causers.linear_regression(constant, "x", "y")
    print("constant y r_squared", result.r_squared)
    assert result.r_squared == 0.0


if __name__ == "__main__":
    _main()
