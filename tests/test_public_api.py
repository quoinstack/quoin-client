"""Public import surface and framework-free import graph."""

from __future__ import annotations

import importlib
import subprocess
import sys
import tomllib
from pathlib import Path

import quoin_client

SUBMODULES = (
    "errors",
    "executor",
    "pagination",
    "plugins",
    "plugins.base",
    "plugins.builtin",
    "redaction",
    "registry",
    "retry",
    "testing",
    "transport",
)


def test_version_matches_pyproject() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert quoin_client.__version__ == data["project"]["version"]


def test_all_declared_names_resolve() -> None:
    for name in quoin_client.__all__:
        assert hasattr(quoin_client, name), name


def test_submodules_import() -> None:
    for name in SUBMODULES:
        assert importlib.import_module(f"quoin_client.{name}") is not None


def test_star_import_exposes_the_public_surface() -> None:
    namespace: dict[str, object] = {}
    exec("from quoin_client import *", namespace)  # noqa: S102 - fixed literal
    assert "ClientError" in namespace
    assert "RetryPolicy" in namespace
    assert "Page" in namespace


def test_import_pulls_in_no_web_framework_or_host() -> None:
    code = (
        "import sys, quoin_client\n"
        "banned = {'fastapi', 'starlette', 'sqlalchemy', 'app', 'dispatch_client',\n"
        "          'plogger_client', 'ampy3_client', 'dossier_client', 'mcp_gateway_client'}\n"
        "loaded = banned & set(sys.modules)\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_py_typed_marker_exists() -> None:
    marker = Path(quoin_client.__file__).with_name("py.typed")
    assert marker.is_file()
