"""El Ares fijo (mapa, robots y rutinas escritos a mano), para los tests que nombran sectores y robots. Los
experimentos usan mundos generados (`worlds/ares.yaml`); este solo existe aquí.
"""
from pathlib import Path

from colony.env import ColonyEnv

ARES_FIJO = Path(__file__).parent / "fixtures" / "ares_fijo.yaml"


def fixed_env(level=None, seed=0, **kwargs) -> ColonyEnv:
    """`ColonyEnv` en el Ares fijo, salvo que se diga otro mundo."""
    return ColonyEnv(level, seed, **{"world": ARES_FIJO, **kwargs})
