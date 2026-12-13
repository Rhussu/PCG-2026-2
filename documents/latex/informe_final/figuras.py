"""Datos y figuras del informe final (desde la raíz del repo; sin LLM ni GPU):

    venv/bin/python documents/latex/informe_final/figuras.py

Deja en `datos/` la curva de una reserva (verdad, memoria-simulación y lo último visto) y la fidelidad de la memoria, y
en `figs/` los mapas de tres mundos generados (necesita Chrome). Las tablas del informe salen de la validación:
`python main.py colony-validate --seeds 500-799`.
"""
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

from colony.calibration import POLICY_FUNCS  # noqa: E402
from colony.env import ColonyEnv  # noqa: E402
from colony.viz_map import Layout, knowledge_from, render_map  # noqa: E402
from sim.belief import SimBelief, SnapshotBelief  # noqa: E402

MAPS = ((9, "1K", 3), (20, "4", 2))


def curve() -> None:
    """El robot pasa una vez por una reserva que de noche gasta más y no vuelve: qué cree cada memoria hora a hora. La
    primera semilla de Level 2K con una reserva así al lado del hábitat y que se vacía a mitad de la partida.
    """
    for seed in range(500):
        env = ColonyEnv("2K", seed)
        env.reset()
        start = env.model.player.sector
        near = [m for m in env.spec.modules if env.model.graph.has_edge(start, m.sector)
                and m.supply.consume.varies and m.supply.consume.night_rate > m.supply.consume.rate
                and 45 <= m.supply.time_to_empty({"level": m.level, "charge_left": None, "t": 0}) <= 65]
        if near:
            break
    module = near[0]
    env.step(f"go to road to {module.sector}")
    _, _, _, infos = env.step(f"go to {module.sector}")
    belief, snapshot = SimBelief(env.oracle_rules()), SnapshotBelief()
    belief.ingest(infos["perception"])
    snapshot.ingest(infos["perception"])
    seen = env.model.tick
    env.step(f"go to road to {start}")
    env.step(f"go to {start}")
    env.run_out()
    rows = ["t,verdad,sim,foto"]
    for frame in env.truth:
        t = frame["tick"]
        sim = f"{belief.module_state(module.mid, t)['level']:.2f}" if t >= seen else "nan"
        photo = snapshot.module_seen[module.mid][2]["level"] if t >= seen else "nan"
        rows.append(f"{t},{frame['modules'][module.mid]['level']},{sim},{photo}")
    (HERE / "datos" / "reserva.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"curva: semilla {seed}, {module.label} ({module.supply.consume.rate_text()}), vista en la hora {seen} al "
          f"{snapshot.module_seen[module.mid][2]['level']} %, plazo {env.horizon} h")


def errors(task: tuple[str, int]) -> list[tuple[str, float, float]]:
    """(tipo, error de la simulación, error de lo último visto) de todo lo visto antes, en cada decisión del recorrido
    fijo. Reservas: puntos de nivel; robots: 1 si el sector es incorrecto.
    """
    level, seed = task
    env = ColonyEnv(level, seed)
    _, infos = env.reset()
    sim, last, state, found = SimBelief(env.oracle_rules()), SnapshotBelief(), {}, []
    while not env.done:
        sim.ingest(infos["perception"])
        last.ingest(infos["perception"])
        a, b = sim.estimate(), last.estimate()
        here = env.model.player.sector
        for mid, module in env.model.modules.items():
            if mid in a["modules"] and module.sector != here:
                found.append(("reserva", abs(a["modules"][mid] - module.level), abs(b["modules"][mid] - module.level)))
        for rid, robot in env.model.robots.items():
            if rid in a["robots"] and robot.sector != here:
                found.append(("robot", float(a["robots"][rid]["sector"] != robot.sector),
                              float(b["robots"][rid]["sector"] != robot.sector)))
        _, _, _, infos = env.step(POLICY_FUNCS["tour"](env, infos, state))
    return found


def fidelity() -> None:
    with ProcessPoolExecutor() as pool:
        found = [e for part in pool.map(errors, [("3", s) for s in range(500, 600)]) for e in part]
    result = {}
    for kind in ("reserva", "robot"):
        sim, last = ([e[i] for e in found if e[0] == kind] for i in (1, 2))
        result[kind] = {"n": len(sim), "sim": sum(sim) / len(sim), "sim_max": max(sim), "foto": sum(last) / len(last)}
    (HERE / "datos" / "fidelidad.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("fidelidad:", result)


def maps() -> None:
    for size, level, seed in MAPS:
        env = ColonyEnv(level, seed, generate={"sectors": size})
        env.reset()
        layout, graph, model = Layout.from_spec(env.spec), env.model.graph, env.model
        svg = render_map(model.snapshot(), knowledge_from(env.truth, layout, map_known=True), layout,
                         {frozenset(e): graph.edges[e]["cost"] for e in graph.edges},
                         {frozenset(e) for e in graph.edges if graph.edges[e]["airlock"]},
                         {"robots": {r.rid: (r.label, r.kind) for r in model.robots.values()},
                          "modules": {m.mid: m.label for m in model.modules.values()}})
        page = HERE / "figs" / f"mapa_{size}.html"
        page.write_text(f"<body style='margin:0'><div style='width:{layout.width}px'>{svg}</div>", encoding="utf-8")
        subprocess.run(["google-chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        f"--window-size={layout.width},{layout.height}", "--force-device-scale-factor=1.6",
                        f"--screenshot={page.with_suffix('.png')}", page.as_uri()], check=True, capture_output=True)
        page.unlink()
        print("mapa:", page.with_suffix(".png").name)


if __name__ == "__main__":
    curve()
    fidelity()
    maps()
