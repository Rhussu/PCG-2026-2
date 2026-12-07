"""El nivel de exploración (keep_alive L3) discrimina memorias: lo comprueban políticas fijas sin LLM."""
from colony.calibration import POLICIES, calibrate, parse_seeds

SEEDS = range(25)


def test_exploration_level_needs_projection():
    results = calibrate("keep_alive", 3, SEEDS, ("idle", "memoryless", "tour", "snapshot_guess", "snapshot_learn",
                                                "projection", "full"))
    win = {name: r["win_rate"] for name, r in results.items()}
    assert win["full"] >= 0.9, win  # Se puede ganar
    assert win["projection"] >= 0.8, win  # Con la simulación de reglas oráculo se gana
    best_snapshot = max(win["snapshot_guess"], win["snapshot_learn"])
    assert best_snapshot <= win["projection"] - 0.3, win  # Recordar lo último visto no alcanza
    assert win["tour"] <= 0.3, win  # Un recorrido fijo tampoco
    assert win["memoryless"] <= 0.2 and win["idle"] == 0.0, win


def test_level_1_is_solved_by_a_fixed_tour():
    """Por qué hizo falta L3: en L1 un recorrido fijo, sin memoria temporal, gana siempre."""
    results = calibrate("keep_alive", 1, range(10), ("tour",))
    assert results["tour"]["win_rate"] == 1.0


def test_parse_seeds_and_policy_names():
    assert parse_seeds("0-3,7") == [0, 1, 2, 3, 7]
    assert {"projection", "full", "tour"} <= set(POLICIES)
