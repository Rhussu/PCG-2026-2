# Diseño formal del ABM (HU-04)

> **Estado: validado por el usuario (5-nov-2026).** Lo marcado como **[Propuesta]** quedó aceptado como punto de partida y se calibra en el piloto. El avance de la implementación está en `PLAN_CORRECCIONES.md`.

## 1. Qué es y qué no es

El ABM es una memoria externa con forma de modelo espacial: un **gemelo subjetivo**, el mundo tal como el agente lo percibió. El LLM lo escribe y lo consulta con herramientas; las reglas del modelo son deterministas y rechazan las escrituras contradictorias.

- **Libertad epistémica**: solo contiene lo que el LLM escribió. Nunca lee los `facts` de TextWorld, ni siquiera para corregirse.
- **Sin dinámica temporal**: solo reglas lógicas y espaciales. Lo temporal queda como trabajo futuro.
- **Sin efectos automáticos**: el ABM no ve el resultado de `execute_action` ni aplica su efecto. Todo cambio pasa por una llamada de escritura del LLM.
- **Comparación justa**: misma percepción y mismo `execute_action` que el clásico y el RAG. Lo único que cambia es la memoria.

**Consecuencia para la presentación**: como el ABM no simula las acciones, lo que lo acerca al nivel 4 de la taxonomía ("modelo ejecutable con reglas") son la validación y las reglas en cascada de la sección 3, no una simulación. Conviene tenerlo presente al defender el nivel.

## 2. Modelo de estado

Implementación propia sobre `networkx.MultiDiGraph`.

| Entidad | Atributos | En el grafo |
|---|---|---|
| **Sala** (`Room`) | nombre | nodo |
| **Salida** (`Exit`) | sala de origen, dirección, sala de destino o *desconocida*, puerta opcional | arista dirigida, con la dirección como clave |
| **Puerta** (`Door`) | nombre, estado `open`, `closed` o `locked` | atributo compartido por las dos salidas que une |
| **Objeto** (`Object`) | nombre, tipo `item`, `container` o `supporter`, estado si es contenedor | nodo, con una arista "contiene" desde su ubicación |
| **Jugador** (`Player`) | sala actual; inventario = objetos ubicados en el jugador | nodo |

**El nombre es la identidad** (se compara en minúsculas y sin espacios sobrantes). Verificado en 24 juegos compilados (`treasure_hunter` niveles 15 y 28, `coin_collector` nivel 150, 8 seeds cada uno): ningún nombre de sala ni de objeto se repite dentro de un juego.

**Lo que el agente puede percibir** (de juegos reales), y que el modelo debe poder representar:

- Las salidas salen en prosa, sin destino: *"You need an unguarded exit? You should try going west."* Por eso el destino puede ser desconocido hasta cruzarla.
- Una puerta se ve como *"There is a closed door leading east."*, sin decir si tiene llave.
- `locked` solo se descubre al intentar: `open door` responde *"You have to unlock the door with the latchkey first."*

## 3. Reglas

Cada regla se valida al escribir. Una escritura que la viola **no cambia nada** y devuelve un error que explica el conflicto y cómo resolverlo.

| # | Regla | Se rechaza, por ejemplo |
|---|---|---|
| R1 | **Salidas bidireccionales**: registrar `A --north--> B` crea también `B --south--> A`. | `Kitchen` ya tiene al norte `Bar` y se declara `Attic`. |
| R2 | **Una sola ubicación por objeto**: cada objeto está en exactamente un lugar. | `register_object` de un objeto que ya existe en otro lugar (hay que usar `move_object`). |
| R3 | **Un objeto llevado viaja con el jugador**: su ubicación es el jugador, no una sala, así que `move_player` no necesita moverlo y `where_is` lo responde siguiendo la cadena. | `move_object` de un objeto que el modelo no conoce. |
| R4 | **Contención**: solo se puede estar dentro o encima de un `container` o `supporter`, sin ciclos. | Poner un objeto dentro de un `item`, o `A` en `B` y `B` en `A`. |
| R5 | **Un contenedor cerrado no deja pasar objetos**. | `move_object` hacia o desde un contenedor `closed` o `locked`. |
| R6 | **Una puerta abierta habilita la salida**: no se cruza una puerta `closed` o `locked`, y `path_to` informa qué puerta bloquea la ruta. | `move_player` a través de una puerta `closed`. |
| R7 | **Movimiento contiguo**: el jugador solo cambia de sala por una salida. Sin dirección solo se fija la posición inicial. | `move_player` sin dirección con la posición ya conocida. |

Los mapas de TextWorld son estáticos y simétricos (en un juego de nivel 25, `north_of` y `south_of` aparecen 13 veces cada uno, igual que `east_of` y `west_of`), así que R1 no impide representar ningún mapa real.

**Corregir un error del LLM**: si el LLM registra mal una salida, R1 le impediría arreglarla para siempre. Por eso existe `remove_exit`, que borra la salida y su inversa con una intención explícita y deja la corrección en la traza. Los objetos no lo necesitan (`move_object`).

## 4. Herramientas

Nombres y argumentos en inglés. **[Propuesta]** Respecto de la lista tentativa del plan: `move_player` absorbe a `register_room`, `set_state` generaliza a `update_door` (también sirve para contenedores), `state_summary` se va porque el resumen ya llega solo en MEMORY y `describe_room` es nueva, porque el resumen solo muestra el entorno cercano. Son 11 herramientas más `execute_action`, y cada una ocupa contexto en todas las llamadas: el piloto dirá si pesan demasiado en los modelos chicos.

**Escritura** (solo mientras se juega, nunca en los sondeos):

| Herramienta | Qué declara |
|---|---|
| `move_player(room, direction=None)` | "Llegué a `room` yendo hacia `direction`". Crea la sala si es nueva y conecta la salida con su inversa. Sin dirección fija la sala inicial. |
| `register_exit(room, direction, target=None, door=None, door_state=None)` | Una salida vista, con destino y puerta si se conocen. |
| `remove_exit(room, direction)` | Una salida registrada era un error: la borra junto con su inversa. |
| `register_object(name, location, kind="item", state=None)` | Un objeto visto. `location` es una sala, un contenedor o soporte, o `inventory`. |
| `move_object(name, location)` | Un objeto conocido cambió de lugar. |
| `set_state(name, state)` | Una puerta o contenedor pasó a `open`, `closed` o `locked`. |
| `set_goal(text)` | El objetivo de la partida, en palabras del LLM. No es espacial: es el único dato que no entra en el mapa. |

**Consulta** (también en los sondeos):

| Herramienta | Qué responde |
|---|---|
| `where_is(name)` | Dónde está un objeto, con su cadena (`key → in safe → in Bathroom`), o `unknown`. |
| `path_to(room)` | La ruta más corta por salidas conocidas, como lista de direcciones, y qué puertas la bloquean. |
| `describe_room(room)` | Las salidas y los objetos de cualquier sala conocida. Sin esto, un sondeo como "¿qué hay al norte de Y?" no se podría responder desde el ABM cuando `Y` está lejos. |
| `unexplored_exits()` | Todas las salidas sin explorar y su sala, para decidir hacia dónde seguir. |

Las herramientas responden texto corto: `OK: ...` o `ERROR: <conflicto>. <cómo resolverlo>`. Un error del ABM **no** gasta un paso del juego ni cuenta como acción inválida.

## 5. Ciclo de un turno

1. Llega la observación y se cierra la transición pendiente (como en los demás agentes).
2. Se arma el mensaje con el mismo formato: `MEMORY` (resumen + 3 últimos turnos), `CURRENT OBSERVATION` y los comandos.
3. **Ronda**: el LLM responde con una o más llamadas, que se ejecutan en orden.
   - Si hay `execute_action`, el turno termina ahí. Lo escrito antes en esa respuesta se aplica; lo que venga después se descarta y queda en la traza.
   - Si no, los resultados vuelven como `ToolMessage` y empieza otra ronda.
   - Si responde sin ninguna llamada, el texto va tal cual al entorno y cuenta como inválido (**sin reintentos**, igual que los demás agentes).
4. **Tope** (**[Propuesta]**: `ABM_MAX_TOOL_ROUNDS` = 4, a calibrar en el piloto): en la última ronda solo se ofrece `execute_action`.

**Desfase esperable**: el resultado de una acción recién se ve en el turno siguiente. Si el LLM hizo `go north`, registra la llegada (`move_player("Bar", "north")`) al ver la nueva observación, con la acción anterior a la vista en los turnos recientes.

**Sondeos**: el mismo bucle y el mismo tope, con las cuatro consultas y `answer_question`. No escriben, y sus tokens se cuentan aparte, como en los demás agentes.

## 6. Bloque MEMORY

**Solo el fragmento relevante**: el resumen trae la sala actual y las cercanas, nunca todo el mapa. Lo que esté más lejos se pide con las consultas. Debajo van los 3 últimos turnos. **[Propuesta]** "Cercanas" significa a una salida de distancia:

```text
Goal: lift the worm from the floor of the kitchenette
Carrying: latchkey
Current room: Kitchen
  Exits: east -> Bedchamber; south -> (unexplored); north -> closed door "wooden door" -> (unknown)
  Objects: freezer (container, open)
Nearby rooms:
  Bedchamber (east): exits south -> (unexplored), west -> Kitchen; objects: safe (container, closed)
```

**El objetivo**: no se repite en el prompt (recordarlo es parte de lo que se mide) y solo aparece en la primera observación. Con 3 turnos recientes, el ABM lo perdería en el turno 4, porque su esquema es solo espacial; el clásico lo pierde a los 10 turnos y el RAG puede recuperarlo por similitud. Por eso el LLM lo guarda por iniciativa propia con `set_goal` y desde ahí se muestra en el resumen. Si no lo guarda, lo pierde.

**Instrucciones de uso**: el prompt base es el mismo de los demás agentes, más un bloque que solo describe la memoria y sus herramientas, sin consejos de estrategia para jugar. Es la única diferencia de prompt y se declara como tal en el informe.

## 7. Trazas y métricas

Para poder distinguir "el ABM no sirve" de "el LLM no lo usó" (riesgo declarado en la presentación):

- **Por paso**, en la traza: `abm_calls` con herramienta, argumentos, resultado y si se rechazó; `rounds` y si se agotó el tope. Sin razonamiento, igual que hoy.
- **Por partida** (`extra_metrics`, restadas con `metrics_delta`): escrituras, escrituras rechazadas, consultas, rondas por decisión y turnos con el tope agotado.
- **Representación** (`get_representation`): salas, salidas, objetos y jugador, con un `representation_summary` liviano para el JSON.

No se compara el ABM contra los `facts`: esa métrica se descartó el 21-oct. La calidad de la memoria se mide con los sondeos.

## 8. Dónde va el código (HU-05 a HU-08)

- `abm/`: el modelo y sus reglas (sin LLM ni TextWorld, se prueba con tests unitarios) y las herramientas.
- `agente/abm_memory_agent.py`: `ABMMemoryAgent(LLMAgentBase)`, id `abm_memory` (el que ya esperan los reportes).
- `agente/llm_base.py`: hoy `answer` y `answer_probe` hacen una sola llamada. Hay que abrir ahí el bucle de rondas **sin cambiar el comportamiento del clásico ni del RAG**.
- `agente/factory.py`, `agente/config.py`, `experiments/validation.py` y `experiments/matrix.py`: registrar el agente y su parámetro.

**Orden sugerido** (la mitigación de atraso que ya declara la presentación): primero salas, salidas y objetos con un piloto real; después puertas y contenedores.
