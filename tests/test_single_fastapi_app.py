"""Regression test ensuring trovell.main creates only one FastAPI instance."""

from __future__ import annotations

import ast
from pathlib import Path


def test_only_one_fastapi_app_is_instantiated():
    """trovell/main.py must not shadow an earlier FastAPI() instance."""
    main_path = Path(__file__).resolve().parent.parent / "trovell" / "main.py"
    tree = ast.parse(main_path.read_text(encoding="utf-8"), filename=str(main_path))

    fastapi_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Name) and node.func.id == "FastAPI")
            or (isinstance(node.func, ast.Attribute) and node.func.attr == "FastAPI")
        )
    ]

    assert len(fastapi_calls) == 1, (
        f"Expected exactly 1 FastAPI() instantiation in trovell/main.py, "
        f"found {len(fastapi_calls)} at lines {[c.lineno for c in fastapi_calls]}"
    )
