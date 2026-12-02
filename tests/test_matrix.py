import copy
import glob
import json
import os

import pytest

import experiments.engine as engine_module
from agente.config import AgentConfig
from agente.random_agent import RandomAgent
from experiments.matrix import MatrixRunner, expand_runs, validate_matrix_config

BASE = {
    "matrix": {
        "challenges": {"tw-treasure_hunter": [1, 3], "tw-coin_collector": [2]},
        "seeds": [1, 2],
        "models": ["pcg-a", "pcg-b"],
        "agents": ["random", "classic_memory", "rag_memory"],
        "command_modes": ["admissible", "free_guided"],
        "max_steps": 3,
    },
    "agent_config": {"temperature": 0.6},
}


def config(**matrix_changes):
    cfg = copy.deepcopy(BASE)
    cfg["matrix"].update(matrix_changes)
    return cfg


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (config(challenges={"tw-cooking": [1]}), "Desafío no soportado"),
        (config(seeds=[1, 1]), "'seeds' tiene repetidas"),
        (config(models=[]), "'models'"),
        (config(agents=["random", "abm"]), "Agentes desconocidos"),
        (config(command_modes=["libre"]), "'command_modes'"),
        (config(max_steps=0), "'max_steps'"),
        (config(representation="todo"), "'representation'"),
        ({**BASE, "agent_config": {"llm_model": "qwen3:32b"}}, "no puede fijar"),
    ],
)
def test_invalid_configs_are_rejected(cfg, message):
    with pytest.raises(ValueError, match=message):
        validate_matrix_config(cfg)


def test_random_only_needs_no_models():
    validate_matrix_config(config(agents=["random"], models=[]))


def test_expand_runs_counts_and_order():
    runs = expand_runs(BASE)
    worlds = 3 * 2  # (treasure L1, L3, coin L2) × 2 seeds
    random_runs = [r for r in runs if r["agent"] == "random"]
    llm_runs = [r for r in runs if r["agent"] != "random"]

    # random: una vez por mundo, sin modelo y solo en admissible
    assert len(random_runs) == worlds
    assert all(r["model"] is None and r["command_mode"] == "admissible" for r in random_runs)
    # LLM: modelos × agentes × modos × mundos, agrupados por modelo para cargar cada uno una vez
    assert len(llm_runs) == 2 * 2 * 2 * worlds
    assert runs[: len(random_runs)] == random_runs
    models_in_order = [r["model"] for r in llm_runs]
    assert models_in_order == sorted(models_in_order, key=["pcg-a", "pcg-b"].index)
    assert len({r["run_id"] for r in runs}) == len(runs)
    assert runs[0]["run_id"] == "none__random__admissible__treasure_hunter_L1_s1"


class ScriptedAgent(RandomAgent):
    """Agente aleatorio que levanta, en orden, las excepciones de `failures` (None = juega normal) por partida."""

    failures: list = []

    def __init__(self) -> None:
        super().__init__(AgentConfig(agent_seed=1, command_mode="admissible"))
        self.failure = ScriptedAgent.failures.pop(0) if ScriptedAgent.failures else None

    def answer(self, observation, infos):
        if self.failure is not None and self.current_step == 1:
            raise self.failure
        return super().answer(observation, infos)


@pytest.fixture
def random_matrix(tmp_path, monkeypatch):
    """Matriz de random en treasure_hunter nivel 1 con 3 seeds, en un directorio temporal."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(engine_module, "create_agent", lambda *_: ScriptedAgent())
    ScriptedAgent.failures = []
    cfg = config(challenges={"tw-treasure_hunter": [1]}, seeds=[1, 2, 3], agents=["random"], models=[])
    return MatrixRunner.create(cfg, results_dir=str(tmp_path / "results"))


def read_manifest(runner):
    with open(os.path.join(runner.matrix_dir, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


@pytest.mark.textworld
def test_matrix_runs_every_game_once(random_matrix):
    counts = random_matrix.run()
    assert counts == {"completado": 3}
    manifest = read_manifest(random_matrix)
    for run in manifest["runs"]:
        with open(os.path.join(random_matrix.matrix_dir, f"{run['run_id']}.json"), encoding="utf-8") as f:
            session = json.load(f)
        assert session["status"] == "completado"
        assert session["metadata"]["run"]["seed"] == run["seed"]
        assert session["iterations"][0]["rooms_discovered"] >= 1
    games = sorted(f for f in os.listdir(manifest["games_dir"]) if f.endswith(".z8"))
    assert games == ["treasure_hunter_L1_seed1.z8", "treasure_hunter_L1_seed2.z8", "treasure_hunter_L1_seed3.z8"]
    # Al terminar, la matriz escribe sus estadísticas
    assert os.path.exists(os.path.join(random_matrix.matrix_dir, "stats.csv"))


@pytest.mark.textworld
def test_interrupted_matrix_resumes_only_pending_runs(random_matrix):
    ScriptedAgent.failures = [None, KeyboardInterrupt()]
    with pytest.raises(KeyboardInterrupt):
        random_matrix.run()
    assert [r["status"] for r in read_manifest(random_matrix)["runs"]] == ["completado", "cancelado", "pendiente"]

    played = []
    resumed = MatrixRunner.resume(random_matrix.matrix_dir, on_run_started=lambda i, n, run: played.append(run["seed"]))
    assert resumed.run() == {"completado": 3}
    assert played == [2, 3]


@pytest.mark.textworld
def test_errors_continue_until_three_in_a_row(random_matrix):
    ScriptedAgent.failures = [RuntimeError("falla puntual"), None, RuntimeError("caído")]
    assert random_matrix.run() == {"error": 2, "completado": 1}
    manifest = read_manifest(random_matrix)
    assert manifest["runs"][0]["error"] == "RuntimeError: falla puntual"

    # Al reanudar se reintentan las dos con error; si fallan 3 seguidas, la matriz se detiene
    runner = MatrixRunner.resume(random_matrix.matrix_dir)
    ScriptedAgent.failures = [RuntimeError("caído")] * 2
    assert runner.run() == {"error": 2, "completado": 1}

    cfg = config(challenges={"tw-treasure_hunter": [1]}, seeds=[4, 5, 6, 7], agents=["random"], models=[])
    runner = MatrixRunner.create(cfg, results_dir="results")
    ScriptedAgent.failures = [RuntimeError("caído")] * 4
    with pytest.raises(RuntimeError, match="3 corridas seguidas"):
        runner.run()
    assert [r["status"] for r in read_manifest(runner)["runs"]] == ["error", "error", "error", "pendiente"]


@pytest.mark.parametrize("path", sorted(glob.glob("test_configs/matrix*.json")))
def test_bundled_matrix_configs_are_valid(path):
    with open(path, encoding="utf-8") as f:
        validate_matrix_config(json.load(f))
