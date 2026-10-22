import json
import os
import re

import pytest

from reports.html import fmt, pct
from reports.run_page import render_iteration_page
from reports.svg import crossings, line_chart, map_svg, nice_ticks


def test_fmt_spanish_numbers():
    assert fmt(None) == "—"
    assert fmt(1234) == "1.234"
    assert fmt(1232.727) == "1.232,73"
    assert fmt(0.5) == "0,50"
    assert fmt(54240) == "54,2K"
    assert pct(0.89) == "89 %"
    assert pct(None) == "—"


def test_nice_ticks_cover_the_maximum():
    assert nice_ticks(1) == [0, 0.25, 0.5, 0.75, 1.0]
    ticks = nice_ticks(1780)
    assert ticks[0] == 0 and ticks[-1] >= 1780
    assert nice_ticks(0) == [0.0, 1.0]


def test_crossings_count_room_changes_without_order():
    counts = crossings(["a", "b", "b", "a", "c", "a"])
    assert counts[frozenset(("a", "b"))] == 2
    assert counts[frozenset(("a", "c"))] == 2


def test_line_chart_breaks_on_missing_values():
    svg = line_chart([("x", [(1, 1.0), (2, None), (3, 2.0), (4, 3.0)])])
    # Dos tramos: el primero tiene un solo punto (sin línea) y el segundo, dos
    assert svg.count("<polyline") == 1
    assert line_chart([("x", [(1, None)])]).startswith("<p")


SNAPSHOT = {
    "grid_coords": {"kitchen": [0, 0], "hall": [1, 0], "attic": [1, -1]},
    "connections": [
        {"r1": "hall", "r2": "kitchen", "is_door": True, "door_name": "door", "door_state": "closed"},
        {"r1": "attic", "r2": "hall", "is_door": False},
    ],
    "visited_rooms": ["kitchen", "hall"],
}


def test_map_marks_unvisited_rooms_and_trajectory():
    svg = map_svg(SNAPSHOT, ["kitchen", "hall", "kitchen"], {"kitchen": 2, "hall": 1})
    assert "no visitada" in svg  # attic
    assert "kitchen ↔ hall: 2 cruce(s)" in svg or "hall ↔ kitchen: 2 cruce(s)" in svg
    assert "Puerta door (closed)" in svg
    assert map_svg({}, [], {}).startswith("<p")


def make_session(agent_type: str = "classic_memory") -> dict:
    llm = agent_type != "random"

    def action(step: int, text: str, in_admissible: bool = True, **trace) -> dict:
        entry = {"role": "user", "text": text, "in_admissible": in_admissible}
        if llm:
            entry["trace"] = {"step": step, "tool_called": True, "parse_status": "exact", "finish_reason": "tool_calls",
                              "prompt_tokens": 100 * step, "completion_tokens": 20, "decision_latency_ms": 1500.0,
                              "reasoning_chars": 300, **trace}
        return entry

    transcript = [
        {"role": "agent", "text": "-= Kitchen =- <script>alert(1)</script>"},
        action(1, "go east"),
        {"role": "agent", "text": "-= Hall =-"},
        action(2, "dance", in_admissible=False, tool_called=False, finish_reason="length"),
        {"role": "agent", "text": "That's not a verb I recognise."},
    ]
    probes = None
    if llm:
        probes = [{"step": 2, "type": "where_is", "question": "Where is the key?", "expected": "hall",
                   "answer": "kitchen", "correct": False, "score": 0.0, "trace": {"tool_called": True}}]
    return {
        "agent_type": agent_type, "agent_name": "Agente de prueba", "mode": "challenge",
        "world_config": {"challenge_type": "tw-treasure_hunter", "level": 3},
        "agent_effective_config": {"llm_model": "m", "command_mode": "admissible"},
        "iterations": [{
            "iteration": 1, "game_seed": 7, "status": "Límite de pasos", "complete": True, "won": False, "lost": False,
            "steps": 2, "max_steps": 2, "score": 0, "max_score": 1, "duration": 3.2, "rooms_discovered": 2,
            "total_rooms": 3, "room_trajectory": ["kitchen", "hall", "hall"],
            "metrics": {
                "loops": {"room_visits": {"kitchen": 1, "hall": 1}, "max_room_visits": 1, "loop_threshold": 10,
                          "loop_flag": False, "repeated_actions": 0, "most_repeated_action": None},
                "invalid_actions": {"outside_admissible_rate": 0.5, "env_rejection_rate": 0.5},
            },
            "probes": probes,
            "probe_summary": {"count": 1, "mean_score": 0.0, "final_mean_score": 0.0,
                              "by_type": {"where_is": {"count": 1, "mean_score": 0.0}}} if llm else None,
            "agent_metrics": {"prompt_tokens": 300, "completion_tokens": 40, "total_latency_ms": 3000.0,
                              "api_calls": 2} if llm else {"total_latency_ms": 0.0, "api_calls": 0},
            "transcript": transcript,
            "map_snapshot": SNAPSHOT,
        }],
    }


def test_run_page_llm_agent():
    html = render_iteration_page(make_session(), back_href="index.html")
    assert html.startswith("<!doctype html>")
    # Autocontenido: sin scripts ni recursos externos, y el texto del juego escapado
    assert "<script>" not in html
    assert "&lt;script&gt;" in html
    assert not re.search(r'(src|href)="https?://', html)
    assert 'href="index.html"' in html
    for text in ("Paso 2", "fuera de la lista", "rechazada por el entorno", "sin tool call", "respuesta cortada",
                 "Sondeo tras el paso 2", "Tokens de prompt por paso", "Sondeos por corte", "m · admissible"):
        assert text in html
    # El sondeo del paso 2 va después de su observación resultante
    assert html.index("That&#x27;s not a verb") < html.index("Sondeo tras el paso 2")


def test_run_page_random_agent_has_no_traces():
    html = render_iteration_page(make_session("random"))
    assert "Sin trazas" in html
    assert "sin LLM" in html
    assert "Sondeo tras" not in html


def test_radar_normalization():
    from reports.radar import normalize

    assert normalize("rate", 0.7, None, None) == 0.7
    assert normalize("inv_rate", 0.25, None, None) == 0.75
    assert normalize("inv_max", 500, (100, 2000), None) == 0.75
    assert normalize("inv_max", 0, (0, 0), None) == 1.0
    # Min–max: el más barato al borde, el más caro al centro
    assert normalize("inv_minmax", 500, (500, 2000), None) == 1.0
    assert normalize("inv_minmax", 2000, (500, 2000), None) == 0.0
    assert normalize("inv_minmax", 1250, (500, 2000), None) == 0.5
    assert normalize("inv_minmax", 800, (800, 800), None) == 1.0
    assert normalize("efficiency", 10, None, 40) == 0.75
    assert normalize("rate", None, None, None) is None
    assert normalize("rate", 1.3, None, None) == 1.0
    with pytest.raises(ValueError):
        normalize("otra", 1, None, None)


def test_radar_values_use_matrix_range():
    from reports.radar import metric_ranges, radar_values

    cheap = {"metrics": {"decision_latency_ms": {"n": 2, "mean": 500.0, "ci_low": 400.0, "ci_high": 600.0}}}
    costly = {"metrics": {"decision_latency_ms": {"n": 2, "mean": 2000.0, "ci_low": None, "ci_high": None}}}
    middle = {"metrics": {"decision_latency_ms": {"n": 2, "mean": 1250.0, "ci_low": None, "ci_high": None}}}
    ranges = metric_ranges([cheap, costly, middle])
    assert ranges["decision_latency_ms"] == (500.0, 2000.0)
    values = radar_values(cheap, ranges, 50)
    assert values["model"]["decision_latency_ms"]["value"] == 1.0
    assert radar_values(middle, ranges, 50)["model"]["decision_latency_ms"]["value"] == 0.5
    assert values["model"]["decision_latency_ms"]["ci_low"] == 400.0
    # Métrica sin datos: no aplica
    assert values["map"]["won"] == {"value": None, "mean": None, "ci_low": None, "ci_high": None, "n": 0}


@pytest.fixture
def matrix_dir(tmp_path):
    """Matriz sintética: random y clásico en 2 seeds de treasure L3; una corrida del clásico quedó en error."""
    runs = []
    for seed in (1, 2):
        for model, agent in ((None, "random"), ("m", "classic_memory")):
            run_id = f"{model or 'none'}__{agent}__admissible__treasure_hunter_L3_s{seed}"
            run = {"run_id": run_id, "model": model, "agent": agent, "command_mode": "admissible",
                   "challenge": "tw-treasure_hunter", "level": 3, "seed": seed, "status": "completado"}
            if agent == "classic_memory" and seed == 2:
                run.update(status="error", error="RuntimeError: Ollama caído")
            else:
                session = make_session(agent)
                session["metadata"] = {"run": {k: run[k] for k in run if k not in ("status",)}}
                (tmp_path / f"{run_id}.json").write_text(json.dumps(session), encoding="utf-8")
            runs.append(run)
    manifest = {"matrix_id": "prueba", "runs": runs, "config": {"matrix": {
        "challenges": {"tw-treasure_hunter": [3]}, "seeds": [1, 2], "models": ["m"],
        "agents": ["random", "classic_memory"], "command_modes": ["admissible"], "max_steps": 2, "probe_every": 10}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def test_matrix_report_index_and_run_pages(matrix_dir):
    from reports.matrix_page import write_matrix_report

    index = write_matrix_report(str(matrix_dir))
    report = matrix_dir / "report"
    assert index == str(report / "index.html")
    pages = sorted(p.name for p in (report / "runs").iterdir())
    # Solo las corridas completadas tienen página
    assert pages == ["m__classic_memory__admissible__treasure_hunter_L3_s1.html",
                     "none__random__admissible__treasure_hunter_L3_s1.html",
                     "none__random__admissible__treasure_hunter_L3_s2.html"]
    assert 'href="../index.html"' in (report / "runs" / pages[0]).read_text(encoding="utf-8")
    html = (report / "index.html").read_text(encoding="utf-8")
    assert "RuntimeError: Ollama caído" in html
    assert "matriz incompleta" in html
    assert not re.search(r'(src|href)="https?://', html)
    data = json.loads(re.search(r'<script type="application/json" id="radar-data">(.*?)</script>', html, re.S)
                      .group(1).replace("<\\/", "</"))
    assert [sc["value"] for sc in data["scopes"]] == ["all", "treasure_hunter L3"]
    filters = {f["name"]: f["options"] for f in data["filters"]}
    assert [o["value"] for o in filters["model"]] == ["m"]
    assert [o["value"] for o in filters["agent"]] == ["random", "classic_memory"]
    random_all = next(s for s in data["series"] if s["tags"]["agent"] == "random" and s["scope"] == "all")
    # Random no tiene modelo: su etiqueta None pasa el filtro de modelos
    assert random_all["tags"]["model"] is None and random_all["n_games"] == 2
    assert random_all["name"] == "Random · lista · sin LLM"
    # Random no tiene costos de LLM: el eje no aplica
    assert random_all["radar"]["model"]["prompt_tokens_per_decision"]["value"] is None
    classic = next(s for s in data["series"] if s["tags"]["agent"] == "classic_memory" and s["scope"] == "all")
    assert classic["radar"]["map"]["outside_admissible_rate"]["value"] == 0.5


def test_matrix_report_without_llm_agents(matrix_dir):
    # Una matriz solo con random no tiene 'models' en su config
    from reports.matrix_page import write_matrix_report

    manifest = json.loads((matrix_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["runs"] = [r for r in manifest["runs"] if r["agent"] == "random"]
    del manifest["config"]["matrix"]["models"]
    manifest["config"]["matrix"]["agents"] = ["random"]
    (matrix_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert os.path.exists(write_matrix_report(str(matrix_dir)))


def radar_payload(html: str) -> dict:
    match = re.search(r'<script type="application/json" id="radar-data">(.*?)</script>', html, re.S)
    return json.loads(match.group(1).replace("<\\/", "</"))


def test_session_report(tmp_path):
    from reports.session_page import write_session_report

    session = make_session()
    session["session_id"] = "20261021_000000_abcd"
    second = json.loads(json.dumps(session["iterations"][0]))
    second.update(iteration=2, status="Interrumpido", complete=False)
    session["iterations"].append(second)
    path = tmp_path / "test_session_20261021_000000_abcd.json"
    path.write_text(json.dumps(session), encoding="utf-8")

    index = write_session_report(str(path))
    out = tmp_path / "report_20261021_000000_abcd"
    assert index == str(out / "index.html")
    assert sorted(p.name for p in out.iterdir()) == ["index.html", "it1.html", "it2.html"]
    assert 'href="index.html"' in (out / "it2.html").read_text(encoding="utf-8")
    html = (out / "index.html").read_text(encoding="utf-8")
    assert "Partidas completas" in html and "1 / 2" in html
    assert "(incompleta)" in html
    assert "Desv. est." in html
    data = radar_payload(html)
    # La media y solo la partida completa (la interrumpida no entra en la estadística)
    assert [s["name"] for s in data["series"]] == ["Media de la sesión", "Partida 1"]
    assert data["series"][1]["thin"] is True


def test_session_report_rejects_old_format(tmp_path):
    from reports.session_page import write_session_report

    path = tmp_path / "test_session_old.json"
    path.write_text(json.dumps({"iterations": [{"won": True, "steps": 3}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="formato antiguo"):
        write_session_report(str(path))


def test_report_cli(matrix_dir, tmp_path, capsys):
    from main import run_report_cli

    assert run_report_cli([str(matrix_dir)]) == 0
    assert (matrix_dir / "report" / "index.html").exists()
    assert "http.server" in capsys.readouterr().out
    empty = tmp_path / "vacia"
    empty.mkdir()
    assert run_report_cli([str(empty)]) == 1
    assert "no es una carpeta de matriz" in capsys.readouterr().err


def test_kv_list_hides_api_keys():
    from reports.html import kv_list

    html = kv_list({"llm_api_key": "sk-secreto", "embedding_api_key": "EMPTY", "llm_model": "m"})
    assert "sk-secreto" not in html and "***" in html
    assert "EMPTY" in html and "<dd>m</dd>" in html
