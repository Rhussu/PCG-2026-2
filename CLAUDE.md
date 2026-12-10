# CLAUDE.md

Proyecto Computacional Guiado (UdeC, prof. guía Pedro Pinacho): memoria-simulación (un ABM interno que proyecta lo que el agente no está mirando) frente a memoria-grafo (AriGraph) para agentes LLM. Desde dic-2026 el entorno es **Colonia Ares** (`colony/`, en Mesa), con dinámica temporal y observabilidad parcial; TextWorld quedó congelado (tag `textworld-final`).

## Antes de empezar
- **Lee `documents/PLAN_CORRECCIONES.md`**: tiene el estado de cada fase, las decisiones de diseño ya tomadas con el usuario y el contexto que no está en el código. Trabaja la siguiente fase pendiente y actualiza su estado al terminar.
- No reabras decisiones ya registradas ahí; si algo no está decidido, pregúntale al usuario.

## Cómo trabajar
- Responde en **español**. Avanza poco a poco y pregunta antes de cada decisión de diseño.
- El trabajo del semestre va en la rama `feat/entorno-mesa` (se fusiona en `main` al final). Un commit por cambio lógico y **solo cuando el usuario lo indique**. Nunca hagas push sin que lo pida.
- **La app corre en local** (el PC del usuario, Windows, `venv` hecho con `uv` y `requirements-colony.txt`; desde el 9-dic también un portátil Linux, con `python3 -m venv`). **Magi es solo el servidor de modelos** (2× RTX 4090, Ollama), al que se llega por un túnel SSH que abre el usuario (pide contraseña): `scripts/tunel_magi.ps1` (local 11435 → Magi 11434). LaTeX: MiKTeX local (`%LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe`, fuera del PATH de la shell de Claude; compilar con `-output-directory` a una carpeta temporal) o Overleaf.
- **La conexión al LLM sale de un perfil** de `llm_profiles.json` (`magi` por defecto, `ollama` local); se elige con `--llm`, `LLM_PROFILE` o `llm_profile` en una config, y las claves van en `.env`. Solo APIs compatibles con OpenAI (decisión del usuario, 2-dic). No pongas URLs ni modelos fijos en las configs nuevas: usa el perfil.
- La matriz usa 6 modelos derivados `pcg-*` (contexto fijo de 16k, uno por GPU), definidos en `ollama/` y creados con `ollama/create_models.sh`; `/v1` ignora `num_ctx`. Los embeddings usan `pcg-bge-m3` (bge-m3 en CPU: en la GPU da NaN con algunos textos). Los juegos compilados nunca deben llamarse `tw-*.z8` (Jericho rompe `location`).

## Comandos
- En Windows el intérprete es `venv\Scripts\python.exe` (en Linux, `venv/bin/python`).
- Tests (no necesitan GPU): `python -m pytest -q`. Sin TextWorld (Windows) se omiten solos los que lo necesitan (`tests/conftest.py`).
- Colonia: `python main.py colony -l 1I -s 7 -a random --probe-every 5` (sin GPU) o `-c test_configs/colony/oracle.json [--llm ollama] [--model ...]`. Deja `test_results/colony_<id>/` con `session.json` y `truth.jsonl`; bórrala si era solo una prueba.
- Mundos: un YAML por mundo en `worlds/`, con el mundo y sus niveles (`levels`); Colonia Ares en `worlds/ares.yaml` (el formato está comentado ahí). `-l` elige el nivel (Level 1K, 1I, 2K, 2I, 3, 4; la misión sale del nivel, no hay `-m`); `--world <archivo>` (en `colony`, `colony-calibrate` y `colony-batch`) otro mundo. K = mantener reservas, I = llevar una pieza de un robot a otro (`take`/`give`), 2 = con noche (`night_factor`, `night: rest`), 3 = las dos, 4 = 3 + tormentas. Por defecto Ares no trae manual (`manual: false`): el agente descubre el mapa, las rutinas y las reservas por sí mismo; el manual (mapa, rutinas, reglas; nunca estado) queda como opción del archivo, y los tests que lo necesitan usan `tests/fixtures/ares_manual.yaml`. No hay ganar ni perder: se mide en horas-reserva en 0 y horas hasta entregar (`colony/outcome.py`).
- Calibración con políticas fijas (sin LLM, segundos): `python main.py colony-calibrate -l 1K --seeds 0-99` (horas-reserva en 0 y entregas de quieto, aleatorio, sin memoria, recorrido fijo, snapshot, proyección e información completa: las guardas contra un entorno arreglado).
- Lote pareado con LLM: `python main.py colony-batch --agents classic_memory,sim_snapshot,sim_oracle --seeds 0-9 -l 1K --llm ollama --model qwen3.5:4b --max-steps 150 --probe-every 15 -o test_results/colony_batch_<id>` (reanudar con `--resume <carpeta>`). Deja una carpeta por partida y `summary.json` con diferencias pareadas (horas-reserva en 0 y horas hasta entregar) e IC bootstrap.
- Visualización y demo: `solara run colony/viz.py` (vista En vivo para jugar a mano, con nivel y semilla en la barra lateral; vista Replay con el interruptor de arriba) o `COLONY_RUN=test_results/colony_<id> solara run colony/viz.py` (replay). Para proyectar, el tema claro (botón arriba a la derecha).
- Perfiles de LLM: `python main.py llm` (lista) y `python main.py llm --check [perfil]` (prueba servidor, modelo y tool calling).
- Corrida headless corta: `venv/bin/python main.py -c test_configs/config.json -n 1 --max-steps 5 -a random`. Deja un JSON en `test_results/`; bórralo si era solo una prueba.
- Corridas con qwen3: `test_configs/config-qwen.json` (clásico) y `config-qwen-rag.json` (RAG); `config.json` usa gemma4. El modo de comandos se elige con `COMMAND_MODE=admissible|free_guided` (en `.env` o delante del comando).
- Matriz de experimentos: `venv/bin/python main.py matrix test_configs/matrix_example.json` (crea `test_results/matrix_<id>/`); reanudar con `main.py matrix --resume test_results/matrix_<id>`. Estadísticas (`stats.json` y `stats.csv`, también al terminar la matriz): `main.py stats test_results/matrix_<id>`.
- TUI (Textual, funciona por SSH): `venv/bin/python main.py tui`. Pestañas Sesión, Matriz y Corridas; lanza en segundo plano con log y registro en `test_results/launches/` (igual que `main.py -c ... -b` y `main.py matrix ... -b`).
- GUI (obsoleta, solo con X11): `./run_app.sh`

## Estructura
- `worlds/`: los mundos en YAML. `colony/config.py` los carga y valida (`load_world`, `build_world`); `colony/manual.py` genera el manual (solo reglas) desde el mundo; `colony/outcome.py` calcula cómo terminó una partida.
- `colony/`: el entorno. `processes.py` (primitivas con `advance(state, dt)` pura), `world.py` (`ColonyModel` de Mesa, con robots, reservas y tormentas), `missions.py` (reglas de cada tipo de misión; sus parámetros van en el YAML), `env.py` (API tipo gym, costo en ticks, percepción parcial, `truth.jsonl`; el robot se mueve un pasillo a la vez: `go to road to X` y luego `go to X`, y espera con `wait <hours>`), `probes.py`, `episode.py` (`ColonyEpisode`), `cli.py` (`play_one`), `batch.py` (lotes pareados), `calibration.py` (políticas fijas), `viz.py` (SolaraViz: paneles y modo manual) y `viz_map.py` (el mapa en SVG: ilustraciones, "TÚ" y lo que el robot aún no sabe).
- `sim/`: memoria-simulación (`SimBelief`: reglas oráculo + solo lo percibido; nunca lee el mundo verdadero; presupuesto de tiempo ahora y al llegar a cada destino), el control `SnapshotBelief` (lo último visto, sin reglas) y sus consultas.
- `agente/`: `BaseAgent` (`base.py`), la factory, `AgentConfig` y los perfiles (`llm_profiles.py`, `llm_check.py`), el bucle de rondas con herramientas (`tool_loop.py`) y los agentes random, clásico, RAG, ABM, `sim_oracle` y `sim_snapshot` (estos dos solo en la colonia).
- `experiments/episode.py`: `Episode`, el único game loop (engine y GUI); filtra los infos que ve el agente (`AGENT_INFO_KEYS`).
- `experiments/matrix.py`: runner de matriz (`MatrixRunner`, manifest, reanudación). `experiments/metrics.py` y `experiments/probes.py`: bucles, acciones inválidas y sondeos por partida. `experiments/stats.py`: media, desviación, IC bootstrap y diferencias pareadas.
- `experiments/engine.py`: `TestRunnerEngine` (sin Qt), esquema de config (`normalize_test_configuration`), `metrics_delta` y helpers de sesiones guardadas. `experiments/cli.py`: CLI headless (`run_test_from_config`).
- `experiments/validation.py`: reglas de las configs de test (las usan la TUI y `main.py -c`). `experiments/launcher.py`: corridas desacopladas con registro y `list_runs()`.
- `tui/`: TUI con Textual (formularios de sesión y matriz, vista de corridas).
- `controllers/test_controller.py`: solo `TestRunnerWorker` (QThread de la GUI obsoleta, envuelve el engine).
- `controllers/graph_controller.py`: mapa real a partir de los `facts` de TextWorld. Solo para inspección y métricas; el ABM nunca debe leerlo.
- `interface/`: GUI PySide6 (obsoleta, solo mantenimiento).
- `test_configs/`: configuraciones JSON (agente solo en el nivel superior). `test_results/`, `tw/test_*` y `tw/runs/` (juegos compilados por sesión) están en `.gitignore`.
- `documents/latex/`: presentación (entregable principal) e informe de avance.
