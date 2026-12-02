import json
import os

import pytest

import experiments.engine as engine_module
from agente.config import AgentConfig
from agente.random_agent import RandomAgent

# Compilan o juegan partidas de TextWorld
pytestmark = pytest.mark.textworld

GAME_FILE = os.path.abspath("tw/custom_world.z8")


class FailingAgent(RandomAgent):
    """Agente aleatorio que levanta `exc` al decidir el paso `fail_at` de la partida `fail_game`."""

    def __init__(self, exc: BaseException | None = None, fail_game: int = 2, fail_at: int = 3) -> None:
        super().__init__(AgentConfig(agent_seed=1, command_mode="admissible"))
        self.exc = exc
        self.fail_game = fail_game
        self.fail_at = fail_at
        self.game = 0

    def reset(self) -> None:
        super().reset()
        self.game += 1

    def answer(self, observation, infos):
        if self.exc is not None and self.game == self.fail_game and self.current_step + 1 == self.fail_at:
            raise self.exc
        return super().answer(observation, infos)


@pytest.fixture
def run_engine(tmp_path, monkeypatch):
    """Corre el engine en un directorio temporal con el agente dado y retorna (JSON guardado, excepción).
    `setup(engine)` permite asignar callbacks antes de correr.
    """
    monkeypatch.chdir(tmp_path)

    def run(agent, setup=None):
        monkeypatch.setattr(engine_module, "create_agent", lambda *_: agent)
        engine = engine_module.TestRunnerEngine(
            mode="file",
            world_config={"file_path": GAME_FILE},
            test_config={"num_iterations": 3},
            max_steps=5,
        )
        if setup is not None:
            setup(engine)
        error = None
        try:
            engine.run()
        except BaseException as exc:  # el test revisa qué se guardó ante cualquier corte
            error = exc
        path = engine.session_data["saved_filepath"]
        assert not os.path.exists(f"{path}.tmp")
        with open(path, encoding="utf-8") as f:
            return json.load(f), error

    return run


def test_completed_session(run_engine):
    data, error = run_engine(FailingAgent())
    assert error is None
    assert data["status"] == "completado"
    assert [it["complete"] for it in data["iterations"]] == [True, True, True]
    assert data["summary"]["total_runs"] == 3
    assert data["summary"]["incomplete_runs"] == 0


def test_json_is_rewritten_after_each_game(run_engine):
    seen = []

    def setup(engine):
        def on_iteration_completed(_iteration_data):
            with open(engine.session_data["saved_filepath"], encoding="utf-8") as f:
                saved = json.load(f)
            seen.append((saved["status"], len(saved["iterations"])))

        engine.on_iteration_completed = on_iteration_completed

    data, _ = run_engine(FailingAgent(), setup)
    assert seen == [("en_curso", 1), ("en_curso", 2), ("en_curso", 3)]
    assert data["status"] == "completado"


def test_keyboard_interrupt_saves_partial_game(run_engine):
    data, error = run_engine(FailingAgent(KeyboardInterrupt()))
    assert isinstance(error, KeyboardInterrupt)
    assert data["status"] == "cancelado"
    first, partial = data["iterations"]
    assert first["complete"] and not partial["complete"]
    assert partial["status"] == "Interrumpido"
    # Se cortó al decidir el paso 3: quedaron 2 pasos jugados con sus acciones en el transcript
    assert partial["steps"] == 2
    assert sum(1 for e in partial["transcript"] if e["role"] == "user") == 2
    assert data["summary"]["total_runs"] == 1
    assert data["summary"]["incomplete_runs"] == 1


def test_error_saves_status_and_message(run_engine):
    errors = []

    def setup(engine):
        engine.on_test_error = errors.append

    data, error = run_engine(FailingAgent(RuntimeError("LLM caído")), setup)
    assert isinstance(error, RuntimeError)
    assert data["status"] == "error"
    assert data["error"] == "RuntimeError: LLM caído"
    assert errors == ["LLM caído"]
    assert not data["iterations"][-1]["complete"]


def test_cancel_between_steps(run_engine):
    def setup(engine):
        def on_step_progress(it, step, _max_steps):
            if it == 2 and step == 3:
                engine.cancel()

        engine.on_step_progress = on_step_progress

    data, error = run_engine(FailingAgent(), setup)
    assert error is None
    assert data["status"] == "cancelado"
    assert len(data["iterations"]) == 2
    assert not data["iterations"][-1]["complete"]


def test_session_ids_are_unique():
    assert len({engine_module.new_session_id() for _ in range(50)}) == 50


@pytest.fixture
def run_challenge(tmp_path, monkeypatch):
    """Corre una sesión corta de treasure_hunter nivel 1 en un directorio temporal y retorna el JSON."""
    monkeypatch.chdir(tmp_path)

    def run(seed=None, variation_mode="same_world", iterations=2):
        monkeypatch.setattr(engine_module, "create_agent", lambda *_: FailingAgent())
        engine = engine_module.TestRunnerEngine(
            mode="challenge",
            world_config={"challenge_type": "tw-treasure_hunter", "level": 1, "seed": seed},
            test_config={"num_iterations": iterations, "variation_mode": variation_mode},
            max_steps=3,
        )
        return engine.run()

    return run


def test_generated_seed_is_recorded_and_games_live_in_session_dir(run_challenge):
    data = run_challenge(seed=None)
    assert isinstance(data["base_seed"], int)
    session_dir = os.path.abspath(os.path.join("tw", "runs", data["session_id"]))
    for it in data["iterations"]:
        assert it["game_seed"] == data["base_seed"]
        # Regresión: un nombre "tw-*.z8" hace que Jericho llene location con sus objetos y el mapa queda vacío
        assert not os.path.basename(it["game_file"]).startswith("tw-")
        assert it["rooms_discovered"] >= 1
        assert os.path.dirname(it["game_file"]) == session_dir
        assert os.path.exists(it["game_file"])
    assert data["saved_filepath"].endswith(f"test_session_{data['session_id']}.json")


def test_distinct_seeds_use_one_game_per_iteration(run_challenge):
    data = run_challenge(seed=40, variation_mode="distinct_seeds")
    assert data["base_seed"] == 40
    assert [it["game_seed"] for it in data["iterations"]] == [41, 42]
    assert len({it["game_file"] for it in data["iterations"]}) == 2


def test_same_seed_reproduces_the_same_world(run_challenge):
    first = run_challenge(seed=7, iterations=1)
    second = run_challenge(seed=7, iterations=1)
    assert first["session_id"] != second["session_id"]
    assert first["iterations"][0]["transcript"][0] == second["iterations"][0]["transcript"][0]


def test_games_store_only_a_representation_summary_by_default(run_engine):
    data, _ = run_engine(FailingAgent())
    it = data["iterations"][0]
    assert "representation_snapshot" not in it and "representation_file" not in it
    assert it["representation_summary"]["agent_type"] == "random"
    assert "stats" in it["representation_summary"]


def test_full_representation_is_written_apart(run_engine):
    def setup(engine):
        engine.representation = "full"

    data, _ = run_engine(FailingAgent(), setup)
    paths = [it["representation_file"] for it in data["iterations"]]
    assert [os.path.basename(p).split(".")[-3] for p in paths] == ["it1", "it2", "it3"]
    with open(paths[0], encoding="utf-8") as f:
        assert json.load(f)["description"]


def test_unknown_representation_mode_is_rejected():
    with pytest.raises(ValueError, match="representation"):
        engine_module.TestRunnerEngine(mode="file", world_config={}, test_config={"representation": "todo"})
