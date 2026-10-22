# CLAUDE.md

Proyecto Computacional Guiado (UdeC, prof. guía Pedro Pinacho): memoria espacial externa basada en un ABM para agentes LLM, evaluada en TextWorld frente a líneas base de historial y RAG.

## Antes de empezar
- **Lee `documents/PLAN_CORRECCIONES.md`**: tiene el estado de cada fase, las decisiones de diseño ya tomadas con el usuario y el contexto que no está en el código. Trabaja la siguiente fase pendiente y actualiza su estado al terminar.
- No reabras decisiones ya registradas ahí; si algo no está decidido, pregúntale al usuario.

## Cómo trabajar
- Responde en **español**. Avanza poco a poco y pregunta antes de cada decisión de diseño.
- Commits directos en `main`, uno por cambio lógico y **solo cuando el usuario lo indique**. Nunca hagas push sin que lo pida.
- El usuario trabaja por SSH en Magi (2× RTX 4090, Ollama en `http://localhost:11434/v1` con `qwen3:32b` y `bge-m3`). LaTeX se compila en Overleaf.
- La matriz usa 6 modelos derivados `pcg-*` (contexto fijo de 16k, uno por GPU), definidos en `ollama/` y creados con `ollama/create_models.sh`; `/v1` ignora `num_ctx`. Los embeddings usan `pcg-bge-m3` (bge-m3 en CPU: en la GPU da NaN con algunos textos). Los juegos compilados nunca deben llamarse `tw-*.z8` (Jericho rompe `location`).

## Comandos
- Tests (no necesitan GPU): `venv/bin/python -m pytest -q`
- Corrida headless corta: `venv/bin/python main.py -c test_configs/config.json -n 1 --max-steps 5 -a random`. Deja un JSON en `test_results/`; bórralo si era solo una prueba.
- Corridas con qwen3: `test_configs/config-qwen.json` (clásico) y `config-qwen-rag.json` (RAG); `config.json` usa gemma4. El modo de comandos se elige con `COMMAND_MODE=admissible|free_guided` (en `.env` o delante del comando).
- Matriz de experimentos: `venv/bin/python main.py matrix test_configs/matrix_example.json` (crea `test_results/matrix_<id>/`); reanudar con `main.py matrix --resume test_results/matrix_<id>`. Estadísticas (`stats.json` y `stats.csv`, también al terminar la matriz): `main.py stats test_results/matrix_<id>`.
- TUI (Textual, funciona por SSH): `venv/bin/python main.py tui`. Pestañas Sesión, Matriz y Corridas; lanza en segundo plano con log y registro en `test_results/launches/` (igual que `main.py -c ... -b` y `main.py matrix ... -b`).
- Verificar la conexión con el LLM: `venv/bin/python agente/verify_llm_connection.py`
- GUI (obsoleta, solo con X11): `./run_app.sh`

## Estructura
- `agente/`: `BaseAgent` (`base.py`), la factory, `AgentConfig` (lee `.env`) y los agentes random, clásico y RAG.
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
