import asyncio
import json
import os
import shutil
import time

import pytest
from textual.widgets import Checkbox, Input, RadioButton, Select, Static

from experiments import launcher
from experiments.engine import load_test_configuration
from experiments.matrix import expand_runs, load_matrix_config
from experiments.validation import validate_test_config
from tui.app import PCGApp
from tui.fields import format_int_list, parse_int_list

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_app(scenario, size=(130, 60)):
    """Corre la app sin terminal y le pasa el piloto al escenario (una corrutina)."""

    async def main():
        app = PCGApp()
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await scenario(app, pilot)

    asyncio.run(main())


def test_int_lists_roundtrip():
    assert parse_int_list("1-3, 5; 7") == [1, 2, 3, 5, 7]
    assert format_int_list([1, 2, 3, 5, 7, 8]) == "1-3, 5, 7, 8"
    assert parse_int_list(format_int_list([4, 9, 10, 11, 20])) == [4, 9, 10, 11, 20]
    with pytest.raises(ValueError):
        parse_int_list("1-x")
    with pytest.raises(ValueError):
        parse_int_list("5-1")


def test_session_form_applies_the_gui_rules():
    async def scenario(app, pilot):
        form = app.query_one("#session-form")
        form.query_one("#mode-custom", RadioButton).value = True
        form.query_one("#c-quest_length", Input).value = "2"
        form.query_one("#c-only_last_action", Checkbox).value = True
        await pilot.pause()
        breadth = form.query_one("#c-quest_breadth", Input)
        assert breadth.disabled and breadth.value == "1"
        assert form.query_one("#c-blend_instructions", Checkbox).disabled

        form.query_one("#c-quest_length", Input).value = "4"
        await pilot.pause()
        breadth.value = "3"
        await pilot.pause()
        assert form.query_one("#c-subquests", Checkbox).value
        assert form.query_one("#c-subquests", Checkbox).disabled
        cfg, errors = form.read_config()
        assert errors == [] and validate_test_config(cfg) == []
        assert cfg["world_config"]["quest_breadth"] == 3 and cfg["world_config"]["subquests"]

        form.query_one("#mode-file", RadioButton).value = True
        form.query_one("#f-file_path", Input).value = "no/existe.z8"
        await pilot.pause()
        assert form.query_one("#t-variation_mode", Select).disabled
        assert "no existe" in str(form.query_one("#errors", Static).render())
        assert form.query_one("#launch").disabled

    run_app(scenario)


def test_session_form_loads_and_exports_the_single_schema(tmp_path):
    source = os.path.join(REPO, "test_configs", "config-qwen-rag.json")
    out = tmp_path / "exportada.json"

    async def scenario(app, pilot):
        form = app.query_one("#session-form")
        form._load_file(source)
        await pilot.pause()
        assert not form.query_one("#launch").disabled
        form.query_one("#export").press()
        await pilot.pause()
        app.screen.query_one("#export-path", Input).value = str(out)
        await pilot.press("enter")
        await pilot.pause()

    run_app(scenario)
    exported = load_test_configuration(str(out))
    original = load_test_configuration(source)
    assert validate_test_config(exported) == []
    assert "request_infos" not in json.loads(out.read_text())
    for key in ("mode", "world_config", "max_steps", "agent_type"):
        assert exported[key] == original[key]
    assert {k: exported["agent_config"][k] for k in original["agent_config"]} == original["agent_config"]
    assert exported["test_config"]["num_iterations"] == original["test_config"]["num_iterations"]


def test_matrix_form_roundtrip(tmp_path):
    source = os.path.join(REPO, "test_configs", "matrix_example.json")

    async def scenario(app, pilot):
        await pilot.press("f2")
        form = app.query_one("#matrix-form")
        form._load_file(source)
        await pilot.pause()
        cfg, errors = form.read_config()
        assert errors == [] and form.validate(cfg) == []
        original = load_matrix_config(source)
        assert cfg["matrix"]["challenges"] == original["matrix"]["challenges"]
        assert sorted(cfg["matrix"]["models"]) == sorted(original["matrix"]["models"])
        assert len(expand_runs(cfg)) == len(expand_runs(original))
        assert f"{len(expand_runs(original))} corridas" in str(form.query_one("#errors", Static).render())

        form.query_one("#m-seeds", Input).value = "1-x"
        await pilot.pause()
        assert form.query_one("#launch").disabled

    run_app(scenario)


def test_launch_from_the_tui_is_detached_and_listed(tmp_path, monkeypatch):
    # Corrida real y corta del agente random en una carpeta aparte (no toca test_results/ del repo)
    monkeypatch.chdir(tmp_path)
    shutil.copytree(os.path.join(REPO, "test_configs"), "test_configs")

    async def scenario(app, pilot):
        form = app.query_one("#session-form")
        form._load_file("test_configs/config.json")
        await pilot.pause()
        form.query_one("#a-agent_type", Select).value = "random"
        form.query_one("#t-num_iterations", Input).value = "1"
        form.query_one("#t-max_steps", Input).value = "3"
        form.query_one("#t-probe_every", Input).value = "0"
        await pilot.pause()
        form.query_one("#launch").press()
        await pilot.pause()
        assert app.query_one("TabbedContent").active == "corridas"

    run_app(scenario)
    (entry,) = launcher.load_launches().values()
    deadline = time.time() + 120
    while launcher.is_alive(entry["pid"]) and time.time() < deadline:
        time.sleep(0.5)
    (row,) = launcher.list_runs()
    assert row["status"] == "completado", launcher.tail(entry["log"])
    assert row["done"] == 1 and row["alive"] is False
    assert row["path"] == entry["target"]
    assert os.path.exists(os.path.join(launcher.LAUNCHES_DIR, os.path.basename(entry["cmd"][3])))


def test_dead_process_marks_run_as_interrupted(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs(launcher.LAUNCHES_DIR)
    target = os.path.abspath(os.path.join(launcher.RESULTS_DIR, "test_session_x.json"))
    with open(target, "w") as f:
        json.dump({"status": "en_curso", "summary": {"total_runs": 1, "target_runs": 3}}, f)
    with open(os.path.join(launcher.LAUNCHES_DIR, "x.json"), "w") as f:
        # PID 1 existe pero no es un main.py: cuenta como muerto
        json.dump({"id": "x", "kind": "session", "pid": 1, "log": "x.log", "target": target, "started": "t"}, f)
    (row,) = launcher.list_runs()
    assert row["status"] == "interrumpido" and row["alive"] is False
