"""Level 1K discrimina memorias: lo comprueban políticas fijas sin LLM (horas-reserva en 0)."""
from ares_fijo import ARES_FIJO
from colony.calibration import POLICIES, calibrate, parse_seeds

SEEDS = range(25)


def test_level_1k_needs_projection():
    results = calibrate("1K", SEEDS, ("idle", "memoryless", "tour", "snapshot_guess", "snapshot_learn",
                                                "projection", "full"), world=ARES_FIJO)
    clean = {name: r["clean_rate"] for name, r in results.items()}  # Partidas sin ninguna hora en 0
    zero = {name: r["zero_hours"] for name, r in results.items()}  # Horas-reserva en 0 (menos es mejor)
    assert clean["full"] >= 0.9 and zero["full"] <= 0.5, (clean, zero)  # Se puede no vaciar ninguna
    assert clean["projection"] >= 0.8 and zero["projection"] <= 2, (clean, zero)  # Con la simulación de reglas
    best_snapshot = max(clean["snapshot_guess"], clean["snapshot_learn"])
    assert best_snapshot <= clean["projection"] - 0.3, clean  # Recordar lo último visto no alcanza
    assert min(zero["snapshot_guess"], zero["snapshot_learn"]) >= zero["projection"] + 5, zero
    assert clean["tour"] <= 0.3 and zero["tour"] >= zero["projection"] + 5, (clean, zero)  # Un recorrido fijo tampoco
    assert clean["memoryless"] <= 0.2 and clean["idle"] == 0.0, clean
    assert zero["idle"] > zero["memoryless"] > max(zero["snapshot_guess"], zero["snapshot_learn"]), zero


def test_parse_seeds_and_policy_names():
    assert parse_seeds("0-3,7") == [0, 1, 2, 3, 7]
    assert {"projection", "full", "tour"} <= set(POLICIES)


def test_level_1i_needs_projection_to_find_the_robots():
    results = calibrate("1I", range(25), ("idle", "memoryless", "tour", "snapshot_learn", "projection", "full"), world=ARES_FIJO)
    hours = {name: r["delivery_hours"] for name, r in results.items()}  # Horas hasta entregar (menos es mejor)
    rate = {name: r["delivered_rate"] for name, r in results.items()}
    assert rate["full"] == 1.0 and rate["projection"] >= 0.95, rate
    assert hours["full"] <= hours["projection"] <= hours["snapshot_learn"] - 8, hours  # Proyectar la rutina sirve
    assert hours["tour"] >= hours["projection"] + 8 and hours["memoryless"] > hours["tour"], hours
    assert rate["idle"] == 0.0, rate


def test_level_2k_night_makes_the_last_seen_level_worse():
    results = calibrate("2K", range(25), ("snapshot_learn", "projection", "full"), world=ARES_FIJO)
    zero = {name: r["zero_hours"] for name, r in results.items()}
    clean = {name: r["clean_rate"] for name, r in results.items()}
    assert clean["full"] >= 0.9 and clean["projection"] >= 0.9, clean
    assert zero["snapshot_learn"] >= zero["projection"] + 10, zero
