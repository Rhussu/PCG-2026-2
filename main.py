"""Punto de entrada: cada subcomando tiene su propia ayuda (`python main.py colony --help`)."""
from __future__ import annotations

import sys
from importlib import import_module

# subcomando -> (módulo con `run(argv)`, qué hace)
COMMANDS = {
    "colony": ("colony.cli", "una partida en la Colonia Ares"),
    "colony-batch": ("colony.batch", "lote pareado: varios agentes en las mismas semillas"),
    "colony-calibrate": ("colony.calibration", "políticas fijas, sin LLM (piso, guardas y techo)"),
    "colony-validate": ("colony.validation", "validación del entorno, sin LLM"),
    "llm": ("agente.llm_check", "lista y prueba los perfiles de LLM"),
}


def usage() -> str:
    width = max(map(len, COMMANDS))
    lines = [f"  {name:<{width}}  {text}" for name, (_, text) in COMMANDS.items()]
    return "\n".join(["Uso: python main.py <comando> [opciones]   (--help en cada comando)", "", *lines, "",
                      "Jugar a mano o ver una partida: solara run colony/viz.py"])


def main(argv: list[str]) -> int:
    # La consola de Windows usa cp1252 por defecto: sin esto, ✓, → o · rompen la salida
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if not argv or argv[0] in {"-h", "--help"}:
        print(usage())
        return 0
    if argv[0] not in COMMANDS:
        print(f"[ERROR] Comando desconocido: {argv[0]}\n\n{usage()}", file=sys.stderr)
        return 2
    # Import diferido: cada comando carga solo lo suyo
    return import_module(COMMANDS[argv[0]][0]).run(argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
