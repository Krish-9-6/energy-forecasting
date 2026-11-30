import importlib


def test_packages_import():
    for name in ["data", "features", "models", "eval", "optimize", "serve", "monitor"]:
        importlib.import_module(f"src.{name}")
