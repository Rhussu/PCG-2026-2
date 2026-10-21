# Plan de corrección y continuación — PCG-2026-2

> Documento de traspaso entre sesiones de trabajo. Última actualización: **21-oct-2026** (Fase 4 terminada; siguiente: Fase 5, TUI y reportes HTML).
> Cada fase se trabaja en su propia sesión, de a poco, y se pregunta al usuario antes de cada decisión de diseño.

## Estado

| Fase | Contenido | Estado |
|---|---|---|
| 0 | Corregir la presentación de avance (LaTeX) | ✅ Editada · ⏳ falta revisarla en Overleaf · ⏳ `documents/latex/` **sin commitear** |
| 1 | Estabilizar el repo | ✅ Hecha (commits `8d43ef5`..`6c325e6`, **sin push**) |
| 2 | Protocolo común para los agentes LLM | ✅ Hecha (paso 3 descartado; commits `b485801`..`a4b51b8`, **sin push**) |
| 3 | Motor de experimentos y métricas | ✅ Hecha |
| 4 | RAG moderno (línea base justa) | ✅ Hecha (commit `4a3d26e`, **sin push**) |
| 5 | TUI por terminal y reportes HTML | ⬜ Siguiente |
| 6 | Agente ABM (HU-04 → HU-08) | ⬜ |
| 7 | Documentación (informe y README) | ⬜ |

### Para retomar en la próxima sesión (Fase 5)
- Fase 4 hecha (ver "Fase 4"): RAG híbrido con triples, embeddings + BM25 con RRF, 3 turnos recientes + top-4 y embeddings en CPU (`pcg-bge-m3`, por el NaN de bge-m3 en la GPU). Commiteada en `main` (`4a3d26e`), **sin push**.
- Fases 2 y 3 commiteadas en `main` (desde `b485801`), **sin push**. `documents/latex/` sigue **sin commitear** a propósito; tiene un arreglo nuevo en `presentacion_avance/main.tex`: los títulos de las franjas azules eran del mismo azul que la franja (`titlelike` con `fg=udecblue`) y ahora son blancos. Falta revisarlo en Overleaf.
- La Fase 3 dejó listo el motor: `Episode` (game loop único), guardado incremental, matriz reanudable (`main.py matrix`), métricas y sondeos por partida, estadística (`main.py stats`) y JSON liviano. Todo está en "Fase 3" y sus "Detalles".
- **Sin decidir todavía**: qué desafíos y niveles usar en el experimento real (el runner solo acepta `tw-treasure_hunter` y `tw-coin_collector`; `test_configs/matrix_example.json` es ilustrativo).
- Datos útiles: un JSON de partida de 10 pasos pesa ~37 KB (clásico y RAG); cada acción trae su `trace` (sin razonamiento, solo `reasoning_chars`) y cada partida sus `metrics`, `probes`, `probe_summary` y `agent_metrics`. Para probar `free_guided` sin editar configs: `COMMAND_MODE=free_guided venv/bin/python main.py -c test_configs/config-qwen.json -n 1 --max-steps 5`. Los modelos de la matriz son los `pcg-*` (ver `ollama/`).

### Pendientes del usuario (fuera de las fases)
- Revisar la presentación en Overleaf: subir `presentacion_avance/` **y** `informe_avance/` (el diagrama se carga desde `../informe_avance/figures/`). La diapositiva 14, "Protocolo Experimental y Métricas", es densa; revisar que no se desborde. Se actualizó el 21-oct (sesión 4): misma percepción, sin reintentos, varios LLM, mismo límite de pasos e IC por bootstrap. Pasó a `\footnotesize`.
- `documents/latex/` **no se commitea por ahora** (decisión del usuario, 21-oct).
- Correcciones del 21-oct (sesión 5, antes de la reunión previa con el profe): total del backlog 65 → 70 pts (25,7 %); fecha del pie y del hito del Gantt → 22 Oct 2026; en el Gantt S3 y S4 quedan "en curso" (HU-04 atrasada) y la leyenda dice "En curso"; fechas de los Sprints 4–7 alineadas con el Plan de Trabajo (12–25 Oct, 26 Oct–08 Nov, 09–22 Nov, 23 Nov–07 Dic); el nivel 4 de la taxonomía ahora es el de la revisión ("Simulaciones Ejecutables") y la propuesta se ubica ahí. El Gantt se comparte con `informe_avance/`, que sigue desactualizado (Fase 7).
- Preguntas para el profe (reunión previa): alcance sin dinámica temporal, título (Espacial vs Espacio-Temporal), si el módulo es nivel 3 o 4 de su taxonomía, cómo presentar el backlog replanificado frente al Plan de Trabajo original (HU-00..HU-11, 63 pts), formato de la presentación.
- Decidir si se reescribe el historial de git para borrar los PDFs de terceros (hoy siguen en commits antiguos; requiere push forzado).
- Hacer push de los commits de las Fases 1 y 2 cuando quiera.

---

## Reglas de trabajo (acordadas con el usuario)

- Idioma: **español**. Avanzar **poco a poco** y **preguntar mucho**: hay mucho contexto que no está en ningún archivo.
- Git: commits **directos en `main`**, uno por cambio lógico, **solo cuando el usuario lo indique**. Nunca hacer push sin que lo pida.
- Entorno: el usuario trabaja desde su PC con **SSH a Magi** (2× RTX 4090, Ollama con `qwen3:32b` y `bge-m3`). LaTeX se compila en **Overleaf** (no hay pdflatex en la máquina).
- Verificar siempre con `venv/bin/python -m pytest -q` y con una corrida headless corta:
  `venv/bin/python main.py -c test_configs/config.json -n 1 --max-steps 5 -a random` (no necesita GPU; borrar después el JSON que crea en `test_results/`).

## Decisiones de diseño (21-oct-2026)

- **ABM**: no existía código ni diseño formal (HU-04 no estaba hecho, aunque los documentos lo daban por terminado). Se alimenta **solo de lo que percibe el LLM** (libertad epistémica: nunca lee los `facts` de TextWorld). El LLM lo **escribe y consulta con tool calling**. Implementación **propia sobre networkx**. **Sin dinámica temporal**: solo reglas lógicas y espaciales. El título "Espacio-Temporal" se mantiene; lo temporal queda como trabajo futuro.
- **Comparación justa**: los tres agentes LLM usan **el mismo protocolo de tool calling** (`execute_action`) y el mismo prompt base; solo cambia la memoria. **qwen3 con su thinking nativo** (cambio del 21-oct, sesión 2: se descartó desactivarlo).
- **Nombres de herramientas en inglés** (y sus argumentos), para que a los modelos les resulte más fácil usarlas.
- **RAG moderno**: recuperar antes de indexar; triples obs→acción→resultado; búsqueda **híbrida** embeddings + BM25 con fusión RRF; ventana corta de turnos recientes. El usuario no conoce Chroma: el backend se decide al inicio de la Fase 4.
- **Protocolo**: dos modos de comandos, `admissible` (con lista) y `free_guided` (texto libre con guía de verbos y plantillas de TextWorld).
- **Métricas de consistencia**: preguntas de sondeo contra los `facts`, detección de bucles y tasa de acciones inválidas. (La "precisión del ABM contra los facts" se descartó.)
- **Escala**: mediana (~3 desafíos × 2-3 niveles × 10 seeds × 3-4 agentes).
- **Varios modelos** (usuario, 21-oct, sesión 4): la comparación se repite con LLMs locales de distinto tamaño, para ver si el aporte del ABM depende de la escala (podría servir más a los modelos pequeños o a los grandes). Dentro de cada comparación todas las memorias usan el mismo LLM. La matriz (Fase 3, paso 5) debe tener el modelo como dimensión. **Sin decidir**: qué modelos.
- **Interfaz**: TUI con **Textual** para configurar y lanzar; **reportes HTML estáticos** para ver resultados y chats. La GUI PySide6 queda **obsoleta pero en el repo**.
- **Documentos**: la presentación muestra **el diseño objetivo**, no el estado actual. El backlog oficial es el de la presentación (HU-00..HU-12, **70 pts**; hoy 18/70 = 25,7 %; antes decía 65 por un error de suma). No se muestran los resultados preliminares.

## Contexto útil que no está en el código

- **Resultados preliminares** (`test_results/`, generados con el código de HEAD antiguo; todos en `tw-treasure_hunter` nivel 15, seed 40, `same_world`):
  - Random: 10% de victorias, pero con **60 pasos** (los demás con 50) → no es comparable.
  - Clásico: 100% de victorias, ~9 s por decisión, 170k tokens.
  - RAG: 10% de victorias, ~7,3 s por decisión; repite `examine cabinet` 266 de 458 veces (por la autorrecuperación).
  - El JSON del RAG pesa 8,5 MB (≈560 KB de `representation_snapshot` por iteración).
- **Citas verificadas en los PDFs** (usadas para corregir la presentación):
  - Revisión: 1.063 registros, 102 estudios; +25–50% es la *mediana* de mejora relativa en éxito de tareas (47 estudios, **certeza baja**).
  - MazeEval: O3 navega perfecto hasta 30×30; los otros 7 de 8 modelos colapsan pasado 9×9 y el 100% de sus fallas son bucles (≥10 visitas), aun con historial. No probó un mapa externo.
  - SpaMEM: evalúa **VLMs con visión**. Los modelos llevan bien la cuenta con un registro textual (dependencia de andamiaje simbólico); sin él, la ubicación espacial cae casi a cero (Space-Time Dissonance) y hay "secuestro perceptual".
- `EnvInfos` de TextWorld 1.7 soporta `command_templates`, `verbs`, `entities`, `objective`, `feedback` y `last_action` (útiles para `free_guided` y los sondeos).
- `test_configs/config.json` usa **gemma4**, no qwen3 (las de qwen3 son `config-qwen.json` y `config-qwen-rag.json`). Ollama manda el razonamiento de gemma4 en un campo `reasoning` aparte y el de qwen3 dentro de `content` con `<think>`; `ReasoningChatOpenAI` (`agente/llm_base.py`) conserva ambos.
- qwen3:32b en Ollama 0.20.7: contexto de 40.960 tokens, unos 40-50 tokens/s de salida.

---

## Fase 2 — Protocolo común para los agentes LLM

**Decisiones (21-oct-2026, sesión 2):**
- Firma **`answer(observation, infos)`**: el agente recibe el dict de infos de TextWorld (`admissible_commands`, `verbs`, `command_templates`, `objective`…). El modo de comandos se fija al crear el agente (`AgentConfig.command_mode`). Hay que ajustar el engine, `ChatController` y los tests.
- **Sin reintentos**: si el LLM no llama a `execute_action`, o en `admissible` el comando no calza con ninguno, el texto va **tal cual** al entorno y cuenta como acción inválida; queda en la traza con su `parse_status`.
- **Un turno único con memoria**: todos los agentes envían `[System, Human(memoria + observación actual + comandos/guía)]`; `build_memory_context()` devuelve texto. El clásico renderiza las últimas K transiciones obs→acción→resultado.

1. ✅ **`LLMAgentBase`** (`agente/llm_base.py`): concentra lo duplicado entre `agente/classic_memory_agent.py` y `agente/rag_memory_agent.py` (init de `ChatOpenAI`, invoke, tokens, latencia, métricas). Cada subclase implementa solo `build_memory_context()`, `observe(obs, action, result)` y `reset_memory()`. La base llama a `observe` cuando llega la observación resultante (la última transición de la partida no se registra). El bug de `usage == {}` quedó corregido aquí (se marca `estimated_token_calls`). El RAG conserva a propósito indexar→recuperar y el fallback de embeddings hasta la Fase 4. `prompts.py` se crea en el paso 2.
2. ✅ **Tool calling** con `bind_tools` y una herramienta común `execute_action(command: str)`; prompt base único en `agente/prompts.py` (bloques MEMORY / CURRENT OBSERVATION / VALID COMMANDS; la memoria vacía se muestra como `(empty)`). El ABM agregará sus herramientas en la Fase 6 sobrescribiendo `LLMAgentBase.tools()`. `tool_choice` queda por defecto: Ollama da el mismo resultado con `required`. Probado con qwen3:32b: 8/8 respuestas con tool call. Si no hay tool call se usa el texto sin `<think>`.
3. ~~qwen3 sin thinking~~ **Descartado** por el usuario: qwen3 piensa de forma natural y se deja así. Se mantiene el limpiador de `<think>` para el texto sin tool call. Ojo: el thinking consume `max_tokens` (hoy 512, unos 240 tokens por respuesta); si se corta antes del tool call aparecerá como `no_tool_call` en la traza del paso 4.
4. ✅ **Traza por paso** (sin fallbacks silenciosos): `agent.last_trace`, guardada en el transcript del JSON (clave `trace` en cada acción). Campos: `tool_called`, `tool_args`, `reasoning`, `content`, `proposed_command`, `command`, `parse_status` (`exact | fuzzy | unmatched`; si el LLM no llamó a la herramienta queda `tool_called: false`), tokens con `tokens_estimated`, `finish_reason` (`length` = respuesta cortada), `llm_latency_ms` y `decision_latency_ms`. `BaseAgent.match_command` reemplazó a `clean_and_match_command`: ya no cae al primer comando, y si no calza devuelve el texto tal cual (TextWorld responde "I beg your pardon?" o similar). El bug de `usage == {}` quedó corregido en el paso 1.
   - **Límite de respuesta**: `max_tokens` 512 → **8192** y `request_timeout` 60 → **300 s** (`.env`, `.env.example`, valores por defecto de `AgentConfig` y `test_configs/*.json`), para que el thinking no corte el tool call. Con qwen3 cada decisión usa entre 110 y 650 tokens de salida.
5. ✅ **Modos de comandos** (`AgentConfig.command_mode`, variable `COMMAND_MODE`): `admissible` (lista en el prompt; `BaseAgent.match_command` solo mapea) y `free_guided` (prompt con `infos["verbs"]` y `infos["command_templates"]`, explicando los marcadores `{o} {c} {d} {s} {k} {f} {t}`; el comando va tal cual al entorno con `parse_status: free`). El system prompt cambia solo en el bloque de comandos (`build_system_prompt(mode)`). **No se pasan `entities`**: incluyen objetos de salas no visitadas (romperían la libertad epistémica). Firma nueva `answer(observation, infos)` en todos los agentes, el engine y `ChatController`; si faltan los infos del modo se levanta un error. El JSON guarda `agent_effective_config` (incluye lo que vino de `.env`). Probado con qwen3 en ambos modos: en `free_guided` una decisión llegó a 2.632 tokens de salida.
6. ✅ **Métricas por iteración**: el engine toma un snapshot de `get_metrics()` antes y después de cada partida y guarda el delta en `iterations[i].agent_metrics` (`metrics_delta` en `controllers/test_controller.py`; se mueve en la Fase 3). Se agregó `total_latency_ms` a las métricas para poder restar la latencia. Verificado: la suma de las partidas coincide con el total de la sesión y con la suma de las trazas.
   - **Observación para la Fase 3**: con `same_world` y temperatura 0.1, tres partidas del RAG con qwen3 tuvieron exactamente los mismos tokens de prompt (4.145): el agente repite casi la misma partida. Repetir un mismo mundo no da muestras independientes; conviene variar el mundo (seeds de juego) en la matriz.
7. ✅ **`RandomAgent` con seed** (`AgentConfig.agent_seed`, variable `AGENT_SEED`; si falta se genera y queda en `get_metrics()["seed"]`), y solo en modo `admissible` (en otro modo falla al crearlo). La seed se fija una vez por sesión: `reset()` no la reinicia, así las partidas de una sesión son distintas pero reproducibles.

**Verificación**: tests con un LLM falso (`FakeMessagesListChatModel` de langchain_core) que devuelve tool calls válidos, inválidos o ausentes; una partida corta real contra Ollama.

## Fase 3 — Motor de experimentos y métricas

1. ✅ **Engine sin Qt**: `TestRunnerEngine`, `clean_observation`, `metrics_delta`, la config (`normalize/load/save_test_configuration`) y los helpers de sesión están en `experiments/engine.py`; la CLI headless (`run_test_from_config`) en `experiments/cli.py`. `controllers/test_controller.py` quedó solo con `TestRunnerWorker` (QThread). Código movido tal cual (solo se agregó el import de `Callable`). Test nuevo: importar el engine y la CLI no carga PySide6.
2. ✅ **Un solo game loop**: clase `Episode` en `experiments/episode.py` (decisión del usuario: clase y no función, porque la GUI avanza de a un paso) con `reset()`, `step()` y `run(on_step, should_stop)`. El engine usa `run()` y `ChatController.next_step` usa `step()`; se eliminaron `_clean_obs`, `get_map_data` y los `EnvInfos` duplicados (`clean_observation` vive ahora en `episode.py`).
   - **Infos del agente con lista blanca** (`AGENT_INFO_KEYS`): `admissible_commands`, `verbs`, `command_templates` y `objective`. Quedan fuera `facts`, `location`, `description` e `inventory`: **mirar la sala o el inventario le debe costar un paso** (`look` / `inventory`), porque parte de la evaluación es cuánto tiene que recordar el agente de lo que lleva y lo que hay (usuario, 21-oct). El engine sigue teniendo los infos completos para el mapa y las métricas.
   - Los infos del entorno son fijos (`ENV_INFOS`) y ahora incluyen `max_score` y `objective` (antes `max_score` siempre quedaba en 1). Por eso **la clave `request_infos` de la config ya no tiene efecto**: se quitó del engine, del worker, de la CLI y de `ChatController`; la GUI la sigue emitiendo y se ignora. Limpiarla del esquema y del panel de config queda para la Fase 5 (TUI).
   - Tests nuevos en `tests/test_episode.py` (lista blanca, límite de pasos, cancelación). Probado con qwen3 en ambos modos (3 pasos cada uno) y la GUI con `QT_QPA_PLATFORM=offscreen`.
3. ✅ **Guardado incremental**: el engine reescribe el JSON (de forma atómica: `.tmp` + `os.replace`) al empezar y después de cada partida, con `status` de sesión en el nivel superior: `en_curso | completado | cancelado | error` (y `error` con el mensaje). `summary.status` desapareció; el resumen agrega `incomplete_runs`.
   - **Partida a medias** (decisión del usuario): se guarda con `status: "Interrumpido"` y `complete: false`, con su transcript y trazas; queda fuera del resumen y de las estadísticas, y al reanudar (paso 5) se vuelve a jugar. Cada partida tiene ahora la clave `complete`.
   - **Señales** (decisión del usuario): Ctrl+C, SIGTERM y SIGHUP cancelan y guardan (`experiments/cli.py` convierte SIGTERM/SIGHUP en `KeyboardInterrupt`). Contra `kill -9` solo queda lo guardado tras la última partida. La cancelación desde la GUI (`engine.cancel()`) también termina en `cancelado`.
   - `Episode.steps` cuenta un paso recién cuando el entorno lo ejecutó.
   - Tests en `tests/test_engine_saving.py` (completada, reescritura por partida, Ctrl+C, error, cancelación). Verificado con un proceso real y las tres señales.
   - Ojo (paso 4): el `session_id` tiene resolución de segundos; dos sesiones que empiezan en el mismo segundo se pisarían el JSON.
4. ✅ **Rutas únicas y seeds registradas**:
   - `session_id` = fecha + sufijo hex aleatorio (`20261021_142201_5898`, `new_session_id()`; decisión del usuario), usado en `test_results/test_session_<session_id>.json` y en la carpeta de juegos.
   - Los juegos se compilan en `tw/runs/<session_id>/<challenge sin "tw-"|custom>_seed<N>.z8` y **se conservan** (decisión del usuario; `tw/runs/` está en `.gitignore`). Ojo con el tamaño: un treasure_hunter nivel 15 ocupa ~480 KB (`.z8` ~400 KB + `.json` + `.ni`); una matriz de ~300 juegos serían ~150 MB.
   - Si `world_config.seed` es None se genera una (0–999.999). La sesión guarda `base_seed` y cada partida `game_seed` y `game_file`. `same_world` usa la base; `distinct_seeds`, base + iteración (igual que antes). Verificado: con seed 40 sale el mismo juego que compilaba el código anterior.
   - `_compile_or_get_game` se reemplazó por `_game_seed(it)` + `_compile_game(seed)` (sin duplicar las opciones entre custom y challenge). `Episode` guarda `game_file`.
   - Tests: ids únicos, seed generada y registrada, una seed por partida en `distinct_seeds`, misma seed → mismo mundo.
   - **Bug corregido después (sesión 3)**: el nombre `tw-treasure_hunter_seed40.z8` hacía que Jericho tratara el juego como "fully supported" (decide por el **prefijo `tw-` del nombre del archivo**, `frotz_lib.is_supported`) y llenara `infos["location"]` con sus objetos internos (`Obj50: …`): el mapa quedaba vacío (`rooms_discovered: 0`). Ahora el nombre no lleva el prefijo (`treasure_hunter_seed40.z8`) y hay un test de regresión. **No nombrar nunca un juego `tw-*.z8`.**
5. ✅ **Runner de matriz** (`python main.py matrix <config>` y `python main.py matrix --resume <dir>`): listas `challenges × levels × seeds × models × agents × command_modes`, `max_steps` igual para todos (validado), reanudable.
   - **Config** (decisión del usuario; ejemplo en `test_configs/matrix_example.json`): `matrix.challenges` = `{desafío: [niveles]}` (cada desafío con su rango), `seeds` explícitas, `models`, `agents`, `command_modes`, `max_steps`; además `world_config` (opciones comunes, ej. `only_last_action`) y `agent_config` común, que **no** puede fijar `llm_model` ni `command_mode`. Solo se aceptan desafíos con nivel (`tw-treasure_hunter`, `tw-coin_collector`); **qué desafíos y niveles usar en el experimento real sigue sin decidir** (el ejemplo es ilustrativo).
   - **Corridas** (`experiments/matrix.py`, `expand_runs`): `random` se juega una vez por mundo, sin modelo y solo en `admissible`; los agentes LLM, por modelo × agente × modo × mundo. Orden: random primero y luego modelo → agente → modo → mundo, para cargar cada modelo en Ollama una sola vez. `run_id` = `<modelo>__<agente>__<modo>__<desafío>_L<n>_s<seed>`.
   - **Guardado**: `test_results/matrix_<id>/manifest.json` (config + estado de cada corrida: `pendiente | en_curso | completado | cancelado | error`) y un JSON de sesión por corrida (con `metadata.run`). Los mundos se compilan en `tw/runs/matrix_<id>/<desafío>_L<n>_seed<s>.z8`, una vez, y los comparten todos los agentes. `test_results/matrix_*/` está en `.gitignore`.
   - **Errores** (decisión del usuario): la corrida queda `error` con su mensaje y se sigue; tras **3 errores seguidos** se detiene (probablemente Ollama caído). Ctrl+C/SIGTERM/SIGHUP marcan la corrida en juego `cancelado` y salen; `--resume` vuelve a jugar todo lo que no esté `completado`.
   - Engine: `compile_game()` y `game_filename()` a nivel de módulo (el nombre ahora incluye el nivel: `treasure_hunter_L15_seed40.z8`); `TestRunnerEngine` acepta `output_path` y `metadata`. `cancel_on_signals()` en `experiments/cli.py` comparte el manejo de señales entre la sesión y la matriz.
   - Tests en `tests/test_matrix.py` (validación, expansión y orden, partida por corrida, reanudación tras Ctrl+C, política de errores, configs de ejemplo válidas). Verificado con una matriz real mínima (random + `pcg-qwen3-8b` clásico en ambos modos, 2 seeds, 5 pasos): SIGTERM en la 3.ª corrida → `cancelado`; `--resume` jugó solo las 4 restantes y terminó `completado` 6/6.
   - ✅ **Muestreo aplicado**: `AgentConfig.top_p` (variable `LLM_TOP_P`, por defecto 0.95) y temperatura por defecto 0.6 en `AgentConfig`, `.env`, `.env.example` y `test_configs/*.json`; `top_p` llega a `ChatOpenAI` y queda en `agent_effective_config` (test nuevo).
   - ✅ **Modelos de la matriz** (decisión del usuario: 6 modelos que quepan en una sola 4090, en pares de distinto tamaño y características, para comparar niveles y la consistencia entre modelos parecidos). Elegidos por Claude y aprobados:

     | Par | Chico | Grande | Rasgos |
     |---|---|---|---|
     | Qwen3 | `qwen3:8b` (7,8 GB) | `qwen3:32b` (23,8 GB) | denso, thinking nativo |
     | Gemma 4 | `gemma4:e4b` (10,9 GB) | `gemma4:26b` (20,2 GB) | thinking; el 26b es MoE (128 expertos) |
     | Mistral | `mistral:7b` (7,6 GB) | `mistral-small:24b` (17,8 GB) | denso, sin thinking |

     VRAM medida en Magi con `num_ctx` 16384. Descartados: deepseek-r1 (sin tools en Ollama), phi4 y gemma3 (sin tools), gemma4:31b (26,8 GB a 16k: no cabe en una GPU), qwq y command-r (sin par chico de la misma familia).
   - ✅ **Contexto fijo de 16k** (decisión del usuario: modelos derivados). La API `/v1` de Ollama **ignora `num_ctx`** y sin configurar el servidor carga cada modelo con su contexto máximo (qwen3:32b con 40.960 no cabe en una GPU). Se crearon en el Ollama de Magi los modelos `pcg-qwen3-8b`, `pcg-qwen3-32b`, `pcg-gemma4-e4b`, `pcg-gemma4-26b`, `pcg-mistral-7b` y `pcg-mistral-small-24b` (mismos pesos, `PARAMETER num_ctx 16384`), con los Modelfiles de `ollama/` y `ollama/create_models.sh`. **La matriz usa los nombres `pcg-*`.**
   - Verificado (3 pasos con el agente clásico por modelo): los 6 cargan con contexto 16384 en una sola GPU y usan tool calling (17/18 decisiones; mistral-small respondió una vez con texto → `fuzzy`). Todos menos los Mistral entregan razonamiento. Latencia por decisión: mistral 0,2–1,7 s, gemma4 1–7 s, qwen3:8b 2–8 s, qwen3:32b 5–10 s.
   - **Tiempo estimado** de la matriz completa (90 mundos × 3 agentes LLM × 2 modos × 6 modelos, 50 pasos, de a una partida): ~120–170 h (5–7 días). Decisión del usuario: **partidas de a una** (las latencias son una métrica y no deben competir por Ollama).
   - **Guardado** (decisión del usuario): **un JSON por partida** en `test_results/matrix_<id>/`, con un manifest; reanudar = saltar las partidas `completado`. Cada mundo se compila una vez y lo comparten todos los agentes.
6. ✅ **Métricas** (`experiments/metrics.py`, `experiments/probes.py`): bucles, acciones inválidas y sondeos de memoria, según las decisiones de "Detalles de la Fase 3".
   - **Por partida** (en el JSON de cada iteración): `room_trajectory` (sala antes de cada acción y al final, sacada de `at(P, sala)` en los facts), `metrics.loops` (`room_visits`, `max_room_visits`, `loop_flag` con umbral 10, `repeated_actions`, `most_repeated_action`), `metrics.invalid_actions` (`outside_admissible` y `env_rejections` con sus tasas, por separado), `probes` (cada pregunta con `step`, `type`, `expected`, `answer`, `score` y la traza) y `probe_summary` (media total, por tipo y del corte final). Para random, `probes` y `probe_summary` son `null` (N/A). Cada acción del transcript lleva `in_admissible`.
   - **Rechazos del entorno**: patrones de las respuestas estándar de Inform 7 recogidas de TextWorld ("I beg your pardon?", "That's not a verb I recognise", "You can't see any such thing", "You can't go that way", "isn't something you can"…); no se usa "You can't" a secas porque aparece en textos normales.
   - **Percepción** (`PerceptionTracker`): nombres de entidades de los facts que aparecieron en alguna observación (búsqueda por palabra completa, sin mayúsculas) y conexiones cruzadas con `go <dir>`. La pregunta de dirección usa la verdad actual de los facts restringida a esas conexiones.
   - **Sondeos**: `Episode(probe_every, probe_seed)` sondea cada `probe_every` pasos y al terminar (no si se cancela). Seed de cada corte = `"<probe_seed>:<paso>"`; `probe_seed` = seed del juego (o la de la corrida en la matriz). `probe_every` va en `test_config` (por defecto 10, 0 = sin sondeos) y en `matrix.probe_every`. La GUI no sondea.
   - **Agentes**: `BaseAgent.supports_probes` / `answer_probe(question, observation)`; `LLMAgentBase.answer_probe` usa `PROBE_SYSTEM_PROMPT` y la herramienta `answer_question`, cierra la transición pendiente y cuenta aparte `probe_prompt_tokens`, `probe_completion_tokens`, `probe_latency_ms` y `probe_calls` (también restados por partida en `metrics_delta`). `_invoke` ya no acumula: cada llamador suma donde corresponde. El RAG sobrescribe `probe_memory_context` para solo recuperar (su `build_memory_context` indexa hasta la Fase 4) sin cambiar la última consulta que muestra la representación.
   - Tests: `tests/test_metrics.py`, `tests/test_probes.py` (facts sintéticos), `tests/test_llm_base.py` (sondeo con LLM falso) y `tests/test_episode.py` (cortes de sondeo).
   - Verificado con `pcg-qwen3-8b` en treasure_hunter: nivel 5 (clásico y RAG en `admissible`, clásico en `free_guided`; ganaron en 3–5 pasos, solo sondeo final) y nivel 15 con 20 pasos (cortes en los pasos 10 y 20, 14 preguntas, media 0,93). Todas las respuestas llegaron por `answer_question`. El RAG falló 2 de 3 preguntas de dirección, el clásico ninguna; en `free_guided`, `take broom from floor` contó como fuera de la lista y como rechazo. Los sondeos cuestan del orden de lo que cuesta jugar (nivel 15: 19,6k tokens de prompt de sondeo frente a 24,9k de juego; 52 s).
   - ✅ **Objetivo solo en la primera observación** (decisión del usuario, 21-oct): el objetivo de la partida ("Please lift the worm from the floor of the kitchenette") aparece solo en la observación inicial y **no se repite en el prompt**: recordarlo es parte de lo que se mide. (En la prueba de nivel 15 el clásico lo perdió al salir de su ventana de 10 turnos y respondió "unknown" a "¿dónde está el worm?".) `infos["objective"]` sigue llegando al agente; no usarlo en los prompts (ojo en la Fase 4: el plan del RAG proponía usarlo como consulta, hay que revisarlo con el usuario).
7. ✅ **Estadística** (`experiments/stats.py`): media, desviación estándar muestral e IC 95% por bootstrap percentil de la media (10.000 remuestreos, seed 0, solo numpy; sin IC si n < 2).
   - **Grupos** (decisión del usuario): por **celda** (modelo, agente, modo, desafío, nivel; cada seed es una muestra) y **agregado** por (modelo, agente, modo), que junta desafíos y niveles.
   - **Diferencias pareadas** (decisión del usuario): para cada par de agentes con el mismo modelo y modo, diferencia `agente_b − agente_a` por mundo (desafío, nivel, seed) y su IC por bootstrap; solo los mundos que ambos completaron. Random (sin modelo) entra como referencia en los grupos `admissible` de cada modelo. Por celda y agregadas.
   - **Métricas por partida** (`game_metrics`): `won`, `lost`, `steps`, `steps_won` (pasos solo de partidas ganadas; eficiencia), `score_norm`, `rooms_discovered`, `probe_mean`, `probe_final`, `probe_where_is`, `probe_direction`, `probe_inventory`, `loop_flag`, `max_room_visits`, `repeated_actions`, `outside_admissible_rate`, `env_rejection_rate`, `prompt_tokens`, `completion_tokens`, `probe_tokens`, `decision_latency_ms`. Lo que no aplica (sondeos de random) queda fuera, no como 0.
   - **Salida** (decisión del usuario): `python main.py stats <matrix_dir>` escribe `stats.json` y `stats.csv` (una fila por grupo × métrica) en la carpeta de la matriz; la matriz lo hace sola al terminar. Con una matriz a medias usa solo las corridas `completado` y lo indica (`complete: false`, `runs_by_status`).
   - Tests en `tests/test_stats.py` (matriz sintética: bootstrap reproducible, exclusión de corridas no completadas, random sin sondeos, pareadas solo sobre mundos comunes, CSV).
   - Verificado con una matriz real (random, clásico y RAG con `pcg-qwen3-8b`, treasure_hunter nivel 10, 3 seeds, 15 pasos): 9/9 corridas, `stats.json` y `stats.csv` (180 filas) escritos al terminar y con `main.py stats`. Con n = 3 los IC son muy anchos (es solo una prueba del cálculo).
   - ✅ **Pasos y derrotas** (decisión del usuario): en treasure_hunter **tomar el objeto equivocado hace perder**, y en la prueba la mayoría de las partidas LLM terminaron en derrota temprana; `steps` mezcla derrotas tempranas con partidas largas. Se agregaron `steps_won` (solo partidas ganadas; en las pareadas, solo mundos que ambos ganaron) y `lost` (tasa de derrota).
8. ✅ **JSON liviano**:
   - Medido antes (10 pasos, nivel 15, `pcg-qwen3-8b`): clásico 112 KB (transcript 54 KB, de ellos ~44 KB de razonamiento; representación 21 KB, con el historial repetido en markdown, texto plano y turnos); RAG 137 KB (representación 59 KB, de ellos 30 KB de aristas entre todos los pares de memorias, que crecen O(n²)).
   - **Representación** (decisión del usuario): cada partida guarda solo `representation_summary` (`type`, `agent_type`, `name`, `stats`; `BaseAgent.get_representation_summary()`). Con `representation: "full"` (en `test_config` o en `matrix`) la completa se escribe aparte en `<sesión>.it<k>.representation.json` y la partida guarda su ruta en `representation_file`. Por defecto, `"summary"`. La clave `representation_snapshot` desapareció (la GUI vieja ya no muestra la representación de partidas guardadas).
   - **Razonamiento** (decisión del usuario): **no se guarda** en el JSON; las trazas de decisiones y sondeos guardan solo `reasoning_chars` (su largo), como medida barata de cuánto "pensó" el modelo (`storable_trace` en `experiments/episode.py`). `agent.last_trace` en memoria sigue teniéndolo.
   - Tests: resumen por defecto, archivo aparte con `"full"`, modo inválido rechazado (engine y matriz), trazas sin razonamiento.
   - Medido después (misma prueba): clásico **112 → 37 KB**, RAG **137 → 38 KB**; ahora lo que más pesa es `map_snapshot` (12 KB). Con `"full"`, la representación del RAG quedó aparte (70 KB). El razonamiento era de 600 a 4.700 caracteres por decisión con qwen3:8b.

**Verificación**: matriz mínima (1 desafío × 1 nivel × 2 seeds × random) que termina, se reanuda tras un kill y produce métricas coherentes; tests de las métricas con transcripts sintéticos.

### Detalles de la Fase 3 (21-oct-2026, sesión 3)

**Preguntas abiertas.** Las cuatro están **decididas** por el usuario (21-oct, sesión 3):
1. ✅ **Variación de mundos** (decidido): en la matriz **una seed = un mundo** (seed de juego), **una partida por mundo y agente**, y **todos los agentes usan las mismas seeds** para comparar en pares. `same_world` queda solo para depurar.
2. ✅ **Muestreo** (decidido): **temperature 0.6 y top_p 0.95** para todos los agentes LLM (lo que recomienda Qwen con thinking), registrado en el JSON. `top_k` no se manda: queda el 20 del Modelfile (verificado con `/api/show` en Ollama 0.20.7: el modelo trae por defecto temperature 0.6, top_k 20, top_p 0.95). **No se fija la seed del LLM** (decisión del usuario): cada partida es una muestra independiente y la variabilidad se cubre con los mundos. (Se verificó que `/v1` sí respeta `seed`: con la misma seed y temperatura 0.6 Ollama devuelve la misma respuesta; queda disponible si se quiere reproducir algo puntual.) Aplicado en el paso 5.
3. ✅ **Sondeos** (decidido):
   - **Tipos** (generados desde `infos["facts"]`): "¿dónde está X?" (sala o soporte/contenedor actual, desde `at/on/in`), "¿qué hay al <dirección> de Y?" (desde `north_of/south_of/east_of/west_of`) y "¿qué llevas?" (inventario, `in(x, I)`). **Se descartó** "¿cómo llegas de A a B?".
   - **Solo sobre lo que el agente percibió**: un objeto es elegible si su nombre apareció en alguna observación; una conexión, si el agente la cruzó (pasó de una sala a otra con `go <dir>`). En coin_collector casi solo aplican las espaciales (hay una sola moneda).
   - **Frecuencia**: cada 10 pasos y al final; en cada corte, hasta ~3 preguntas por tipo, elegidas al azar con seed fija entre las elegibles.
   - **Puntuación determinista** (sin LLM juez): normalizar (minúsculas, sin artículos ni puntuación) y comparar; exacta para lugares y salas, por conjunto (precisión/recall) para el inventario.
   - **Protocolo**: `answer_probe(question, observation)` primero **registra la transición pendiente** (la última acción → observación, igual que haría el siguiente `answer`) y luego pregunta; el sondeo en sí **no escribe en la memoria** y sus tokens y latencia se cuentan aparte. El agente responde con una **herramienta `answer_question(answer)`** (mismo protocolo de tool calling; en la Fase 6 el ABM podrá consultar su mapa antes de responder); si no la llama, se usa el texto y queda en la traza.
   - **Random no se sondea**: sus métricas de sondeo quedan N/A y no entran en los promedios.
4. ✅ **Umbrales** (decidido): bucles = visitas por sala, máximo de visitas y **flag si alguna sala llega a ≥10 visitas** (como MazeEval), más repeticiones de la misma acción en la misma sala (el caso `examine cabinet`). Acciones inválidas, **por separado**: comando fuera de `admissible_commands` del paso (se mide también en `free_guided`) y feedback del entorno ("I beg your pardon?", "You can't…" o similar).

**Hallazgos en el código** (a corregir dentro de la fase):
- ✅ (paso 2) El engine le pasa al agente los infos completos, **incluidos `facts` y `location`**. Hoy ningún agente los lee, pero `run_episode` debería pasarle solo las claves permitidas (`admissible_commands`, `verbs`, `command_templates`, `objective`…), para que la libertad epistémica la garantice el engine y no cada agente (importante para el ABM).
- ✅ (paso 2) **`max_score` no se pide en `EnvInfos`**: siempre queda en 1. En treasure_hunter no se nota (el máximo es 1), pero en otros desafíos sí.
- ✅ (paso 2) El `request_infos` de la config casi no se usa (solo `description` e `inventory`). Ahora no se usa en absoluto; se limpia en la Fase 5.
- Todas las sesiones compilan en la misma ruta (`tw/test_<challenge>_base.z8`): dos corridas a la vez se pisan (paso 4).
- Ctrl+C: el `KeyboardInterrupt` sale de `engine.run()` sin escribir el JSON (paso 3).

## Fase 4 — RAG moderno · `agente/rag_memory_agent.py`

**Decisiones (21-oct-2026, sesión 6):** backend **`InMemoryVectorStore`** (búsqueda exacta y determinista; con ≤100 triples por partida no hace falta un índice aproximado, y Chroma sumaba una dependencia pesada); la consulta es **solo la observación actual**, sin el objetivo (se mantiene la decisión de la Fase 3: el objetivo queda en el triple del turno 1 y el RAG puede recuperarlo como cualquier dato); **3 turnos recientes + top-4** recuperados (máximo 7 triples, frente a los 10 turnos del clásico).

1. ✅ **Recuperar antes de indexar**: `build_memory_context` solo recupera; la observación actual entra a la memoria recién cuando se cierra su triple (en el siguiente `answer` o sondeo). Lo recuperado nunca incluye la ventana reciente (cuyo último triple tiene como resultado la observación actual).
2. ✅ **Triples episódicos** `[Turn t] Observation / Action / Result` (un documento por transición, id `turn-<t>`, indexado en `observe`).
3. ✅ **Híbrido**: ranking de embeddings (bge-m3, coseno exacto con filtro por turno) + ranking BM25, fusionados con **RRF** (k = 60; desempate por el más reciente). BM25 es **propio** (`bm25_scores`, k1 1,5 y b 0,75) con el IDF de Lucene `log(1 + (N − df + 0,5)/(df + 0,5))`: el de `rank_bm25` (`BM25Okapi`) da IDF negativos en corpus diminutos (1–2 triples al inicio de cada partida), así que no se agregó esa dependencia. En BM25 solo entran los triples que comparten algún término con la consulta.
4. ✅ **Ventana reciente** (`AgentConfig.rag_recent_window`, variable `RAG_RECENT_WINDOW`, por defecto 3; también en `.env`, `.env.example` y `test_configs/*.json`). El prompt muestra "Relevant earlier turns (most relevant first)" con los triples completos y "Recent turns (oldest first)" como el clásico (observación + acción; el resultado es la observación siguiente).
5. ✅ **Backend**: `InMemoryVectorStore`, sin leer su atributo privado `store` (el agente guarda sus propios triples). La presentación ya decía "embeddings + BM25 + turnos recientes" sin nombrar el backend; el informe todavía dice Chroma (se corrige en la Fase 7).
6. ✅ **Sin fallback**: se eliminó `LocalFallbackEmbeddings` y el sondeo del endpoint al crear el agente. `CountingEmbeddings` (`agente/embeddings.py`, cliente `openai` contra `/v1/embeddings`) levanta `RuntimeError` si el endpoint falla y cuenta llamadas, tokens (Ollama los informa en `usage`; si no, estimación de 4 caracteres por token) y latencia. Métricas nuevas: `embedding_calls`, `embedding_tokens` (jugar: indexar + consultas de decisión), `embedding_latency_ms` y `probe_embedding_tokens` (consultas de los sondeos), restadas por partida en `metrics_delta`; `embedding_tokens` entra en `experiments/stats.py` (N/A para los demás agentes).
   - **Hallazgo: bge-m3 da NaN en la GPU** (Ollama 0.20.7, fp16): con algunos textos el endpoint responde `500 failed to encode response: json: unsupported value: NaN`, de forma determinista y también por `/api/embed`. La primera partida real se cortó así en el sondeo del paso 10, con la pregunta de inventario ("…separated by commas, or 'nothing'."; sin las comillas no falla). En CPU (fp32) no pasa. **Decisión del usuario**: modelo derivado **`pcg-bge-m3`** (`ollama/Modelfile.pcg-bge-m3`, `PARAMETER num_gpu 0`, mismos pesos), creado con `ollama/create_models.sh`; es el `embedding_model` por defecto (`AgentConfig`, `.env`, `.env.example`, `test_configs/*.json` y el combo de la GUI). Cuesta ~0,25 s por embedding (dos por paso) y no usa VRAM.
7. ✅ **`get_representation` acotado (O(n))**: triples, última consulta, lo recuperado con sus rankings (`dense_rank`, `dense_score`, `bm25_rank`, `bm25_score`, `score` = RRF) y los turnos recientes. Se quitaron las aristas semánticas O(n²), el PCA y los vectores (`graph_data` no lo usaba la GUI). Los sondeos usan la misma memoria (ventana + top-k con la pregunta como consulta) sin cambiar `last_query`.

**Verificación**: `tests/test_rag_memory.py` (12 tests con embeddings falsos deterministas: triples, no indexar la observación actual, la ventana nunca se recupera, la consulta no lleva el objetivo, prompt, BM25 y RRF, IDF no negativo, sondeo sin escritura y con tokens aparte, métricas por partida, error sin fallback, representación lineal).
   - ✅ **Partida real** (`pcg-qwen3-32b`, treasure_hunter nivel 15, seed 40, 50 pasos; el mundo de los resultados preliminares): **victoria en 44 pasos**; `examine cabinet` solo 2 veces (antes, 266 de 458 acciones); 8 salas, sin bucle (máximo 7 visitas), 0 acciones inválidas; sondeos 0,89 de media (35 preguntas; corte final 1,0). Queda una oscilación `go east`/`go west` entre workshop y spare room (5 veces la misma acción en la misma sala). Embeddings: 119 llamadas, 9.333 tokens de juego + 831 de sondeo, 23 s de 803 s. Prompt de juego: 54k tokens (≈1,2k por decisión).

## Fase 5 — TUI y reportes HTML

1. **TUI con Textual** (`tui/`, `python main.py tui`): formularios de mundo (custom, challenge o archivo), test y matriz; exporta el esquema JSON único (ver `normalize_test_configuration`); lanza corridas en segundo plano y lista sesiones. Reutilizar las validaciones de `interface/panels/config_panel.py` extrayéndolas a funciones puras.
2. **Reporte HTML autocontenido** (`python main.py report <session.json | dir>`): resumen, estadísticas, gráficos, transcript con la traza y los sondeos, mapa (`map_snapshot`) y comparación de condiciones. Se ve con `scp` o con `python -m http.server` + `ssh -L`.
3. **GUI PySide6 obsoleta**: anotarla en el README; solo arreglarla si se rompe.

**Verificación**: la TUI funciona por `ssh` sin `-Y`; un JSON exportado desde la TUI corre con `main.py -c`; el HTML abre sin conexión.

## Fase 6 — Agente ABM (HU-04 → HU-08)

1. **HU-04, diseño formal** en `documents/diseno_abm.md`, **validado con el usuario antes de programar**: entidades (`Sala`, `Salida/Puerta` abierta/cerrada/con llave, `Objeto`, `Contenedor`, `Jugador`); reglas (salidas bidireccionales, un objeto tomado viaja con el jugador, una puerta abierta habilita la arista, contención, sin ubicaciones contradictorias); herramientas de escritura (nombres en inglés, tentativos: `register_room`, `register_exit`, `register_object`, `move_object`, `update_door`) y de consulta (`where_is`, `path_to`, `unexplored_exits`, `state_summary`); presupuesto de tool calls por turno.
2. **HU-05/06**: `abm/` con clases propias sobre `networkx.MultiDiGraph`; una escritura contradictoria devuelve un error explicativo.
3. **HU-07**: `ABMMemoryAgent(LLMAgentBase)` con loop de tool calling acotado; responde los sondeos consultando el ABM.
4. **HU-08**: partidas completas en ambos modos y `get_representation` para el reporte HTML.

**Verificación**: tests de las reglas, tests del agente con un LLM falso y una partida real comparada en el reporte.

## Fase 7 — Documentación

- `documents/latex/informe_avance/` alineado con la presentación (backlog oficial, sin Chroma ni `--cli --headless`, estados reales de las HU).
- README: comandos `tui`, `matrix` y `report`; GUI marcada como obsoleta.
