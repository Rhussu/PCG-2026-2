"""Corridas desacopladas: lanza `main.py` en su propia sesión de proceso (sobrevive al cierre de la TUI o del
SSH) con la salida en un log, y deja un registro por lanzamiento en test_results/launches/<id>.json con el
PID, el comando, el log y el resultado esperado (el JSON de la sesión o la carpeta de la matriz).
La pestaña Corridas de la TUI lee esos registros junto con las sesiones y matrices que hay en disco.
"""
from __future__ import annotations

import glob
import json
import os
import signal
import subprocess
import sys
from datetime import datetime

from experiments.engine import new_session_id
from experiments.matrix import MANIFEST_NAME

RESULTS_DIR = "test_results"
LAUNCHES_DIR = os.path.join(RESULTS_DIR, "launches")
MAIN_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, "main.py"))


def _write_json(path: str, data: dict) -> None:
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def launch(kind: str, args: list[str], target: str, label: str, launch_id: str | None = None) -> dict:
    """Lanza `python main.py <args>` desacoplado y guarda su registro. `kind` es "session" o "matrix" y
    `target` la ruta del JSON de la sesión o de la carpeta de la matriz que va a escribir.
    """
    launch_id = launch_id or new_session_id()
    os.makedirs(LAUNCHES_DIR, exist_ok=True)
    log_path = os.path.abspath(os.path.join(LAUNCHES_DIR, f"{launch_id}.log"))
    cmd = [sys.executable, MAIN_PY, *args]
    with open(log_path, "w", encoding="utf-8") as out:
        proc = subprocess.Popen(
            cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            start_new_session=True, cwd=os.getcwd(),
        )
    entry = {
        "id": launch_id,
        "kind": kind,
        "label": label,
        "pid": proc.pid,
        "cmd": cmd,
        "log": log_path,
        "target": os.path.abspath(target),
        "started": datetime.now().isoformat(),
    }
    _write_json(os.path.join(LAUNCHES_DIR, f"{launch_id}.json"), entry)
    return entry


def launch_session(
    config_path: str, extra_args: list[str] | None = None, label: str | None = None, output: str | None = None
) -> dict:
    """Lanza una sesión de test (`main.py -c`) con la ruta de su JSON fijada de antemano."""
    launch_id = new_session_id()
    target = output or os.path.join(RESULTS_DIR, f"test_session_{launch_id}.json")
    args = ["--config-file", os.path.abspath(config_path), "--output", os.path.abspath(target), *(extra_args or [])]
    return launch("session", args, target, label or os.path.basename(config_path), launch_id)


def launch_matrix(matrix_dir: str, label: str | None = None) -> dict:
    """Lanza (o reanuda) una matriz ya creada con `main.py matrix --resume`."""
    matrix_dir = os.path.abspath(matrix_dir)
    return launch("matrix", ["matrix", "--resume", matrix_dir], matrix_dir, label or os.path.basename(matrix_dir))


def is_alive(pid: int) -> bool:
    """El proceso existe, no es un zombi y sigue siendo un `main.py` (el PID pudo reutilizarse)."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            state = f.read().rsplit(")", 1)[1].split()[0]
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmdline = f.read()
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return False
    if state == "Z":
        # Hijo de este proceso que terminó: se recoge para que no quede como zombi
        try:
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        return False
    return b"main.py" in cmdline


def stop(entry: dict) -> bool:
    """Envía SIGINT al grupo del proceso: el engine y la matriz guardan lo jugado como 'cancelado'."""
    if not is_alive(entry["pid"]):
        return False
    os.killpg(entry["pid"], signal.SIGINT)
    return True


def load_launches() -> dict[str, dict]:
    """Registros de lanzamiento por ruta absoluta del resultado (el más reciente si hay varios)."""
    launches: dict[str, dict] = {}
    for path in sorted(glob.glob(os.path.join(LAUNCHES_DIR, "*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                entry = json.load(f)
            launches[entry["target"]] = entry
        except (OSError, ValueError, KeyError):
            continue
    return launches


def tail(path: str, lines: int = 40) -> str:
    """Últimas líneas de un archivo de log (lee solo el final)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 64 * 1024))
            data = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    # Las barras de progreso usan \r: se queda con lo último de cada línea
    return "\n".join(line.rsplit("\r", 1)[-1] for line in data.splitlines()[-lines:])


# Lecturas de JSON en caché por (mtime, tamaño): la TUI refresca cada pocos segundos y los JSON pueden pesar MB
_json_cache: dict[str, tuple[tuple[float, int], dict | None]] = {}


def _read_json(path: str) -> dict | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (st.st_mtime, st.st_size)
    cached = _json_cache.get(path)
    if cached and cached[0] == key:
        return cached[1]
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        data = None
    _json_cache[path] = (key, data)
    return data


def _session_row(path: str, data: dict | None) -> dict:
    name = os.path.basename(path).removeprefix("test_session_").removesuffix(".json")
    row = {"kind": "session", "path": path, "name": name, "status": "iniciando",
           "done": 0, "total": None, "wins": 0, "detail": "", "started": ""}
    if data is None:
        return row
    summary = data.get("summary", {})
    world = data.get("world_config", {})
    model = data.get("agent_effective_config", {}).get("llm_model") if data.get("agent_type") != "random" else None
    world_name = (f"{world.get('challenge_type', '').removeprefix('tw-')} L{world.get('level')}"
                  if data.get("mode") == "challenge" else data.get("mode", ""))
    row.update(
        # Las sesiones anteriores a la Fase 3 no guardaban su estado
        status=data.get("status", "sin estado"),
        done=summary.get("total_runs", len(data.get("iterations", []))),
        total=summary.get("target_runs", data.get("test_config", {}).get("num_iterations")),
        wins=summary.get("wins", 0),
        detail=" · ".join(x for x in (data.get("agent_type", ""), model, world_name) if x),
        started=data.get("timestamp", ""),
    )
    return row


def _matrix_row(path: str, manifest: dict | None) -> dict:
    row = {"kind": "matrix", "path": path, "name": os.path.basename(path).removeprefix("matrix_"), "status": "?",
           "done": 0, "total": None, "wins": None, "detail": "", "started": ""}
    if manifest is None:
        return row
    counts: dict[str, int] = {}
    for run in manifest.get("runs", []):
        counts[run["status"]] = counts.get(run["status"], 0) + 1
    total = len(manifest.get("runs", []))
    if counts.get("en_curso"):
        status = "en_curso"
    elif counts.get("completado", 0) == total:
        status = "completado"
    elif counts.get("pendiente", 0) == total:
        status = "pendiente"
    else:
        status = "incompleta"
    row.update(
        status=status,
        done=counts.get("completado", 0),
        total=total,
        detail=", ".join(f"{k} {v}" for k, v in sorted(counts.items()) if k != "completado"),
        started=manifest.get("created", ""),
    )
    return row


def list_runs() -> list[dict]:
    """Sesiones y matrices de test_results/ (también las que no lanzó la TUI), más recientes primero.
    Cada fila trae su avance y, si se lanzó con este módulo, el log y si el proceso sigue vivo.
    Un proceso que murió dejando el resultado 'en_curso' se marca 'interrumpido'.
    """
    launches = load_launches()
    rows: dict[str, dict] = {}
    for path in glob.glob(os.path.join(RESULTS_DIR, "test_session_*.json")):
        path = os.path.abspath(path)
        rows[path] = _session_row(path, _read_json(path))
    for manifest_path in glob.glob(os.path.join(RESULTS_DIR, "matrix_*", MANIFEST_NAME)):
        path = os.path.abspath(os.path.dirname(manifest_path))
        rows[path] = _matrix_row(path, _read_json(manifest_path))
    for target, entry in launches.items():
        if target not in rows:
            make_row = _session_row if entry["kind"] == "session" else _matrix_row
            rows[target] = make_row(target, None)

    for path, row in rows.items():
        entry = launches.get(path)
        row["launch"] = entry
        row["alive"] = is_alive(entry["pid"]) if entry else None
        if entry and not row["started"]:
            row["started"] = entry["started"]
        if row["alive"] is False and row["status"] in ("en_curso", "iniciando"):
            row["status"] = "interrumpido"
    return sorted(rows.values(), key=lambda r: r["started"], reverse=True)
