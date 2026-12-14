import difflib
"""La validación del entorno: que se cumpla con pocas semillas y que cada prueba detecte el problema que busca."""
import pytest

import colony.env as colony_env
import colony.validation as validation
from agente.base import BaseAgent
from colony.env import ColonyEnv
from colony.world import ColonyModel


class Serial:
    """Como un `ProcessPoolExecutor`, pero en este proceso (para poder romper cosas con `monkeypatch`)."""

    @staticmethod
    def map(function, tasks, chunksize=1):
        return map(function, tasks)


def failed(result) -> set[str]:
    return {c["name"].split(" (")[0] for c in result[1] if not c["ok"]}


@pytest.mark.parametrize("level", ["1K", "1I", "4"])
def test_difficulty_leaks_and_rules_hold(level):
    seeds = list(range(6))
    assert not failed(validation.check_difficulty(Serial, level, seeds, None))
    assert not failed(validation.check_leaks(Serial, level, seeds, None))
    assert not failed(validation.check_rules(Serial, level, seeds, None))


def test_shortcuts_do_not_solve_the_delivery():
    info, criteria = validation.check_shortcuts(Serial, "1I", list(range(15)), None)
    assert all(c["ok"] for c in criteria)
    assert info["camp"]["delivered_rate"] <= 0.4 and info["replay"]["delivered_rate"] <= 0.1


def test_worlds_do_not_repeat():
    info, criteria = validation.check_diversity(Serial, "1I", 60, None)
    assert info["unique_worlds"] == info["unique_maps"] == 60 and criteria[0]["ok"]


def test_the_same_seed_in_another_process_is_the_same_game():
    assert not failed(validation.check_determinism("4", [0, 1], None))


# ------------------------------------------------------------------ las pruebas detectan lo que buscan

def test_a_leaked_hidden_state_is_caught(monkeypatch):
    original = colony_env.ColonyEnv.perceive

    def leaky(self):
        return {**original(self), "robots_total": [r.sector for r in self.model.robots.values()]}
    monkeypatch.setattr(colony_env.ColonyEnv, "perceive", leaky)
    assert "cambiar lo oculto no cambia lo visible" in failed(validation.check_leaks(Serial, "1I", [0, 1], None))


def test_a_sector_named_too_early_is_caught(monkeypatch):
    original = colony_env.render_observation
    monkeypatch.setattr(colony_env, "render_observation", lambda p, o, f: original(p, o, f) + ALL)
    env = ColonyEnv("1I", 0)
    ALL = ""
    env.reset()
    ALL = " Sectors: " + ", ".join(env.spec.graph.nodes)
    assert "el texto no nombra sectores desconocidos" in failed(validation.check_leaks(Serial, "1I", [0], None))


def test_live_objects_in_the_rules_are_caught(monkeypatch):
    original = ColonyModel.__init__

    def sharing(self, spec, seed=None):
        original(self, spec, seed)
        spec.graph.nodes[self.player.sector]["agent"] = [self.player]  # Como hacía NetworkGrid con el grafo compartido
    monkeypatch.setattr(ColonyModel, "__init__", sharing)
    assert "las reglas no llevan objetos del mundo" in failed(validation.check_leaks(Serial, "1I", [0], None))


def test_a_listed_command_that_is_rejected_is_caught(monkeypatch):
    original = ColonyEnv._command_list
    monkeypatch.setattr(ColonyEnv, "_command_list", lambda self: [*original(self), ("recharge nowhere", "")])
    assert "todo comando de la lista se acepta" in failed(validation.check_rules(Serial, "1K", [0], None))


def test_a_parser_that_changes_the_action_is_caught(monkeypatch):
    original = BaseAgent.match_command

    def _loose(raw, valid):
        """Además de la forma, aproxima: 'recharge antenna' puede volverse 'recharge habitat'."""
        command, status = original(raw, valid)
        close = difflib.get_close_matches(command, valid, n=1, cutoff=0.6) if status == "unmatched" else []
        return (close[0], "fuzzy") if close else (command, status)

    monkeypatch.setattr(BaseAgent, "match_command", staticmethod(_loose))
    assert "el parser no cambia una acción por otra" in failed(validation.check_rules(Serial, "1K", [0, 1], None))


def test_the_report_shows_what_failed(tmp_path):
    code = validation.run(["-l", "1I", "--seeds", "0-3", "--only", "dificultad,reglas", "--workers", "2", "-o",
                           str(tmp_path)])
    text = (tmp_path / "validation.md").read_text(encoding="utf-8")
    assert code == 0 and "planificador (techo)" in text and "No se cumplen" not in text
    broken = {"criteria": [validation.criterion("fugas", "x", "1K", 3, "= 0", False)], "blocks": {},
              "created_at": "", "settings": {"world": None, "levels": ["1K"], "seeds": "0"}}
    assert "## No se cumplen" in validation.render(broken)
