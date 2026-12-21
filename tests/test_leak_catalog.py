"""docs/leak-catalog.md is generated from LeakBench; it must match the strategies and cached results."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("build_leak_catalog", ROOT / "scripts" / "build_leak_catalog.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_leak_catalog_is_up_to_date():
    assert _load().main(["--check"]) == 0, "run: python scripts/build_leak_catalog.py"


def test_leak_catalog_covers_every_leaky_strategy():
    text = (ROOT / "docs" / "leak-catalog.md").read_text(encoding="utf-8")
    leaky = [p.stem for p in (ROOT / "bench" / "strategies").glob("L*.py")]
    assert leaky
    for stem in leaky:
        assert f"### {stem}" in text
    assert "## Other leaks" not in text
