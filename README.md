# Mejora del contexto temporoespacial de los LLM con modelos basados en agentes

> **Proyecto Computacional Guiado (PCG)** · Universidad de Concepción
> **Autor:** Walter Andrés Zárate Solar · **Profesor guía:** Pedro Pinacho Davidson

Un agente LLM que actúa en un mundo que cambia tiene que saber qué pasa donde no está mirando. Guardar lo último que vio no basta: entretanto, las cosas siguieron. Este proyecto propone una **memoria-simulación**: un modelo basado en agentes (ABM) interno que proyecta hasta el presente lo que el agente vio antes.

Para medir una memoria así hace falta un mundo que cambie aunque nadie lo mire. Ese es el aporte de este repositorio: la **Colonia Ares**, un entorno de texto con dinámica temporal y observabilidad parcial, hecho en [Mesa](https://mesa.readthedocs.io/). Un robot de mantención recorre una colonia en Marte donde las reservas se gastan, otros robots siguen sus rutinas, cae la noche y las tormentas cierran caminos. Cada semilla genera un mundo distinto y siempre resoluble.

Los detalles, el método y los resultados están en el [informe final](documents/Informe_Final_PCG.pdf) y la [presentación](documents/Presentacion_Final_PCG.pdf).

## Instalación

Necesita Python 3.12. Funciona en Linux, macOS y Windows.

```bash
git clone https://github.com/RHussu/PCG-2026-2.git
cd PCG-2026-2
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q               # cerca de un minuto
```

## Uso

| Qué | Comando |
|---|---|
| Jugar a mano o ver una partida guardada | `solara run colony/viz.py` |
| Una partida del agente aleatorio | `python main.py colony -l 1I -s 7 -a random` |
| Comparar agentes en las mismas semillas | `python main.py colony-batch --agents random --seeds 0-9 -l 1K` |
| Políticas fijas, del azar a la información completa | `python main.py colony-calibrate -l 1K --seeds 0-99` |
| Validar el entorno (minutos) | `python main.py colony-validate -l all --seeds 0-99` |

Los resultados quedan en `test_results/`. Cada comando explica sus opciones con `--help`.

**Niveles** (`-l`). No se gana ni se pierde: se mide en horas.

| Nivel | Qué hay que seguir | Medida |
|---|---|---|
| `1K` | Reservas que se gastan solas, cada una a su ritmo | Horas-reserva en 0 |
| `1I` | Dos robots con rutina: llevar una pieza de uno al otro | Horas hasta entregar |
| `2K`, `2I` | Lo mismo, con una noche que cambia consumos y rutinas | Igual que 1K y 1I |
| `3` | 2K y 2I a la vez | Las dos |
| `4` | El 3, con tormentas al azar que cierran caminos | Las dos |

**Conectar un agente**. El repositorio trae el entorno y un agente aleatorio de referencia. Para conectar el tuyo, con un LLM o sin él, hereda de `BaseAgent`:

```python
from agente.base import BaseAgent
from colony.env import ColonyEnv
from colony.episode import ColonyEpisode


class Quieto(BaseAgent):
    def __init__(self):
        super().__init__("Quieto", "quieto", "Espera siempre.")

    def answer(self, observation, infos):
        # observation: lo que percibe el robot; infos["admissible_commands"]: lo que puede hacer
        return "wait 6"

    def reset(self): ...
    def get_metrics(self): return {}
    def get_representation(self): return {}


partida = ColonyEpisode(Quieto(), ColonyEnv("1K", seed=7), max_steps=150)
partida.run()
print(partida.result())
```

Las políticas de referencia (quieto, recorrido fijo, lo último visto, memoria-simulación, información completa) están en `colony/calibration.py`, y las dos memorias, en `sim/belief.py`.

**Otros mundos**: copia `worlds/ares.yaml` y cambia las cantidades, o escribe un mundo a mano como `worlds/ejemplos/base_lunar.yaml`. Se usa con `--world <archivo>`.

## Estructura

```text
├── colony/        # El entorno: piezas, mundo, generador, planificador, partidas, validación y visualización
├── sim/           # Memoria-simulación y el control que solo recuerda lo último visto
├── agente/        # La clase base de un agente, el aleatorio y el texto de cada turno
├── worlds/        # Mundos en YAML y el catálogo de piezas del generador
├── tests/
└── documents/     # Propuesta, informe, presentación y sus fuentes; archivo/ guarda lo antiguo
```

El código de etapas anteriores se retiró y se recupera con `git checkout <etiqueta>`:

- `agentes-llm-final`: los agentes LLM para la colonia (historial, último visto y memoria-simulación) y su conexión a los modelos.
- `textworld-final`: la plataforma de la primera parte del semestre, sobre TextWorld.

## Literatura de referencia

Los PDF de terceros no se versionan:

* **Generative Agents** (Park et al., 2023): [arXiv:2304.03442](https://arxiv.org/abs/2304.03442)
* **ALFWorld** (Shridhar et al., ICLR 2021): [arXiv:2010.03768](https://arxiv.org/abs/2010.03768)
* **LLM-DP** (Dagan et al., 2023): [arXiv:2308.06391](https://arxiv.org/abs/2308.06391)
* **MazeEval** (Einarsson, 2025): [arXiv:2507.20395](https://arxiv.org/abs/2507.20395)
* **SpaMEM** (Liao et al., 2026): [arXiv:2604.22409](https://arxiv.org/abs/2604.22409)
* **Revisión sistemática** *External World-State Models for Coherent Long-Horizon LLM Interaction* (no publicada; disponible a través del profesor guía).

El seguimiento del proyecto está en [Notion](https://app.notion.com/p/ppinacho/Mejorando-la-Consistencia-Espacio-Temporal-de-LLMs-utilizando-ABMs-3c2671a67c8c80639396f60e9d519320) (solo con invitación).
