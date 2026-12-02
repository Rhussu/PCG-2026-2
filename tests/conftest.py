"""En un equipo sin TextWorld (Windows, o un venv hecho con requirements-colony.txt) se omiten los tests que lo
necesitan, en vez de fallar al importarlos. En Linux con requirements.txt corren todos.
"""
import importlib.util

import pytest

HAS_TEXTWORLD = importlib.util.find_spec("textworld") is not None
HAS_TEXTUAL = importlib.util.find_spec("textual") is not None

collect_ignore = []
if not HAS_TEXTWORLD:
    # Importan textworld.challenges al cargar el módulo
    collect_ignore.append("test_abm_model.py")
if not HAS_TEXTUAL:
    collect_ignore.append("test_tui.py")


def pytest_configure(config):
    config.addinivalue_line("markers", "textworld: compila o juega partidas de TextWorld (se omite sin TextWorld)")


def pytest_collection_modifyitems(config, items):
    if HAS_TEXTWORLD:
        return
    skip = pytest.mark.skip(reason="TextWorld no está instalado (solo Linux)")
    for item in items:
        if "textworld" in item.keywords:
            item.add_marker(skip)
