# Plan de corrección y continuación — PCG-2026-2

> Documento de traspaso entre sesiones de trabajo. Última actualización: **21-oct-2026**.
> Cada fase se trabaja en su propia sesión, de a poco, y se pregunta al usuario antes de cada decisión de diseño.

## Estado

| Fase | Contenido | Estado |
|---|---|---|
| 0 | Corregir la presentación de avance (LaTeX) | ✅ Editada · ⏳ falta revisarla en Overleaf · ⏳ `documents/latex/` **sin commitear** |
| 1 | Estabilizar el repo | ✅ Hecha (commits `8d43ef5`..`6c325e6`, **sin push**) |
| 2 | Protocolo común para los agentes LLM | ⬜ Siguiente |
| 3 | Motor de experimentos y métricas | ⬜ |
| 4 | RAG moderno (línea base justa) | ⬜ |
| 5 | TUI por terminal y reportes HTML | ⬜ |
| 6 | Agente ABM (HU-04 → HU-08) | ⬜ |
| 7 | Documentación (informe y README) | ⬜ |

### Pendientes del usuario (fuera de las fases)
- Revisar la presentación en Overleaf: subir `presentacion_avance/` **y** `informe_avance/` (el diagrama se carga desde `../informe_avance/figures/`). La diapositiva nueva "Protocolo Experimental y Métricas" es densa; revisar que no se desborde.
- Decidir si se commitea `documents/latex/`.
- Decidir si se reescribe el historial de git para borrar los PDFs de terceros (hoy siguen en commits antiguos; requiere push forzado).
- Hacer push de los commits de la Fase 1 cuando quiera.

---

## Reglas de trabajo (acordadas con el usuario)

- Idioma: **español**. Avanzar **poco a poco** y **preguntar mucho**: hay mucho contexto que no está en ningún archivo.
- Git: commits **directos en `main`**, uno por cambio lógico, **solo cuando el usuario lo indique**. Nunca hacer push sin que lo pida.
- Entorno: el usuario trabaja desde su PC con **SSH a Magi** (2× RTX 4090, Ollama con `qwen3:32b` y `bge-m3`). LaTeX se compila en **Overleaf** (no hay pdflatex en la máquina).
- Verificar siempre con `venv/bin/python -m pytest -q` y con una corrida headless corta:
  `venv/bin/python main.py -c test_configs/config.json -n 1 --max-steps 5 -a random` (no necesita GPU; borrar después el JSON que crea en `test_results/`).

## Decisiones de diseño (21-oct-2026)

- **ABM**: no existía código ni diseño formal (HU-04 no estaba hecho, aunque los documentos lo daban por terminado). Se alimenta **solo de lo que percibe el LLM** (libertad epistémica: nunca lee los `facts` de TextWorld). El LLM lo **escribe y consulta con tool calling**. Implementación **propia sobre networkx**. **Sin dinámica temporal**: solo reglas lógicas y espaciales. El título "Espacio-Temporal" se mantiene; lo temporal queda como trabajo futuro.
- **Comparación justa**: los tres agentes LLM usan **el mismo protocolo de tool calling** (`ejecutar_accion`) y el mismo prompt base; solo cambia la memoria. **qwen3 sin thinking**.
- **RAG moderno**: recuperar antes de indexar; triples obs→acción→resultado; búsqueda **híbrida** embeddings + BM25 con fusión RRF; ventana corta de turnos recientes. El usuario no conoce Chroma: el backend se decide al inicio de la Fase 4.
- **Protocolo**: dos modos de comandos, `admissible` (con lista) y `free_guided` (texto libre con guía de verbos y plantillas de TextWorld).
- **Métricas de consistencia**: preguntas de sondeo contra los `facts`, detección de bucles y tasa de acciones inválidas. (La "precisión del ABM contra los facts" se descartó.)
- **Escala**: mediana (~3 desafíos × 2-3 niveles × 10 seeds × 3-4 agentes).
- **Interfaz**: TUI con **Textual** para configurar y lanzar; **reportes HTML estáticos** para ver resultados y chats. La GUI PySide6 queda **obsoleta pero en el repo**.
- **Documentos**: la presentación muestra **el diseño objetivo**, no el estado actual. El backlog oficial es el de la presentación (HU-00..HU-12, 65 pts; hoy 18/65). No se muestran los resultados preliminares.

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
- Hay un test (`tests/test_command_parsing.py::test_unrecognized_output_falls_back_to_first_command`) que deja registrado el fallback silencioso actual; se debe actualizar en la Fase 2.

---

## Fase 2 — Protocolo común para los agentes LLM

1. **`LLMAgentBase`** (`agente/llm_base.py`): concentra lo duplicado entre `agente/classic_memory_agent.py` y `agente/rag_memory_agent.py` (init de `ChatOpenAI`, invoke, tokens, latencia, métricas). Cada subclase implementa solo `build_memory_context()` y `observe(obs, action, result)`.
2. **Tool calling** con `bind_tools` y una herramienta común `ejecutar_accion(comando: str)`; prompt base único en `agente/prompts.py`. El ABM agregará sus herramientas en la Fase 6.
3. **qwen3 sin thinking**: probar `/no_think` en el system prompt o el parámetro de Ollama; validarlo extendiendo `agente/verify_llm_connection.py`. Mantener el limpiador de `<think>` como protección.
4. **Traza por paso** (sin fallbacks silenciosos): salida cruda, argumentos de la herramienta, `parse_status` (`exact | fuzzy | fallback | no_tool_call`), tokens (con `estimated: true` si el servidor no los informa) y latencia. Corregir el bug de `usage == {}` en `classic_memory_agent.py:109` (un dict vacío nunca entra a la estimación, así que los tokens quedan en 0).
5. **Modos de comandos**: `admissible` (lista en el prompt; `BaseAgent.clean_and_match_command` solo mapea) y `free_guided` (prompt con `infos["verbs"]` y `infos["command_templates"]`; el comando va tal cual al entorno).
6. **Métricas por iteración**: el engine toma un snapshot antes y después de cada partida (delta), no solo el acumulado de la sesión.
7. **`RandomAgent` con seed**, y solo en modo `admissible`.

**Verificación**: tests con un LLM falso (`FakeMessagesListChatModel` de langchain_core) que devuelve tool calls válidos, inválidos o ausentes; una partida corta real contra Ollama.

## Fase 3 — Motor de experimentos y métricas

1. **Engine sin Qt**: mover `TestRunnerEngine`, `clean_observation`, `normalize_test_configuration` y los helpers de sesión desde `controllers/test_controller.py` a `experiments/engine.py` (sin importar PySide6). `TestRunnerWorker` (QThread) queda en un módulo de la GUI vieja que importa el engine.
2. **Un solo game loop** `run_episode(agent, env, mode, probes…)`, que usan el engine y `ChatController.next_step` (`controllers/chat_controller.py:166`); elimina la limpieza de observaciones (`_clean_obs`) y los `EnvInfos` duplicados.
3. **Guardado incremental**: reescribir el JSON después de cada iteración con `status: en_curso | completado | cancelado | error`. Ctrl+C debe guardar de verdad (hoy `run_test_from_config` lo promete y no lo hace).
4. **Rutas únicas y seeds registradas**: `tw/runs/<session_id>/…z8`; si `seed` es None, generar una y guardarla.
5. **Runner de matriz** (`python main.py matrix <config>`): listas `challenges × levels × seeds × agents × command_modes`, `max_steps` igual para todos (validado), reanudable.
6. **Métricas** (`experiments/metrics.py`): bucles (visitas por sala desde `GraphController`, ciclos de acciones, flag tipo MazeEval ≥N); acciones inválidas (comando fuera de `admissible_commands` del paso, más el feedback del entorno); sondeos cada N pasos y al final, generados desde `infos["facts"]`, con `BaseAgent.answer_probe(question)` que **no** escribe en la memoria y cuenta tokens aparte.
7. **Estadística**: media, desviación estándar e IC 95% por bootstrap.
8. **JSON liviano**: `representation_snapshot` resumido por iteración; el completo, opcional y aparte.

**Verificación**: matriz mínima (1 desafío × 1 nivel × 2 seeds × random) que termina, se reanuda tras un kill y produce métricas coherentes; tests de las métricas con transcripts sintéticos.

## Fase 4 — RAG moderno · `agente/rag_memory_agent.py`

1. **Recuperar antes de indexar** (hoy `answer`, línea 184, guarda la observación en la línea 192 y recién después recupera → siempre se recupera a sí misma).
2. **Triples episódicos** obs_t → acción_t → resultado_t+1.
3. **Híbrido**: embeddings bge-m3 + BM25 (`langchain_community` BM25Retriever + `rank_bm25`) con RRF; query = observación + objetivo (`infos["objective"]`).
4. **Ventana reciente** de K turnos (ej. 3) además del top-k.
5. **Backend**: recomendado Chroma en memoria (EphemeralClient); alternativa `InMemoryVectorStore`. Preguntar al usuario y reflejarlo en la presentación y el informe.
6. **Sin fallback de embeddings**: eliminar `LocalFallbackEmbeddings` (además usa `hash()`, que no es determinista entre procesos). Fail-fast y contar los tokens de embeddings.
7. **`get_representation` acotado**: las aristas semánticas son O(n²) (línea ~401); no depender del atributo privado `vector_store.store`.

**Verificación**: test de que lo recuperado nunca es la observación actual; partida real en treasure_hunter, revisando que deja de repetir `examine cabinet`.

## Fase 5 — TUI y reportes HTML

1. **TUI con Textual** (`tui/`, `python main.py tui`): formularios de mundo (custom, challenge o archivo), test y matriz; exporta el esquema JSON único (ver `normalize_test_configuration`); lanza corridas en segundo plano y lista sesiones. Reutilizar las validaciones de `interface/panels/config_panel.py` extrayéndolas a funciones puras.
2. **Reporte HTML autocontenido** (`python main.py report <session.json | dir>`): resumen, estadísticas, gráficos, transcript con la traza y los sondeos, mapa (`map_snapshot`) y comparación de condiciones. Se ve con `scp` o con `python -m http.server` + `ssh -L`.
3. **GUI PySide6 obsoleta**: anotarla en el README; solo arreglarla si se rompe.

**Verificación**: la TUI funciona por `ssh` sin `-Y`; un JSON exportado desde la TUI corre con `main.py -c`; el HTML abre sin conexión.

## Fase 6 — Agente ABM (HU-04 → HU-08)

1. **HU-04, diseño formal** en `documents/diseno_abm.md`, **validado con el usuario antes de programar**: entidades (`Sala`, `Salida/Puerta` abierta/cerrada/con llave, `Objeto`, `Contenedor`, `Jugador`); reglas (salidas bidireccionales, un objeto tomado viaja con el jugador, una puerta abierta habilita la arista, contención, sin ubicaciones contradictorias); herramientas de escritura (`registrar_sala`, `registrar_salida`, `registrar_objeto`, `mover_objeto`, `actualizar_puerta`) y de consulta (`donde_esta`, `ruta_hacia`, `salidas_sin_explorar`, `resumen_estado`); presupuesto de tool calls por turno.
2. **HU-05/06**: `abm/` con clases propias sobre `networkx.MultiDiGraph`; una escritura contradictoria devuelve un error explicativo.
3. **HU-07**: `ABMMemoryAgent(LLMAgentBase)` con loop de tool calling acotado; responde los sondeos consultando el ABM.
4. **HU-08**: partidas completas en ambos modos y `get_representation` para el reporte HTML.

**Verificación**: tests de las reglas, tests del agente con un LLM falso y una partida real comparada en el reporte.

## Fase 7 — Documentación

- `documents/latex/informe_avance/` alineado con la presentación (backlog oficial, sin Chroma ni `--cli --headless`, estados reales de las HU).
- README: comandos `tui`, `matrix` y `report`; GUI marcada como obsoleta.
