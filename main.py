from __future__ import annotations

import argparse
import os
import sys


def run_cli_test(
    config_file: str,
    iterations: int | None = None,
    agent: str | None = None,
    max_steps: int | None = None,
    delay: int | None = None,
    background: bool = False,
    output: str | None = None,
) -> int:
    """Ejecuta los benchmarks de testeo desde la terminal (modo headless) sin interfaz gráfica."""
    if not os.path.exists(config_file):
        print(f"\n[ERROR] El archivo de configuración no existe: {config_file}", file=sys.stderr)
        return 1

    if background:
        # Proceso desacoplado con log y registro en test_results/launches/ (lo lista la TUI)
        from experiments.launcher import launch_session

        extra_args = []
        for flag, value in (("--iterations", iterations), ("--agent", agent), ("--max-steps", max_steps), ("--delay", delay)):
            if value is not None:
                extra_args += [flag, str(value)]
        entry = launch_session(config_file, extra_args, output=output)

        print(f"\n[✓] Test iniciado en segundo plano con PID {entry['pid']}")
        print(f"    Resultados: {entry['target']}")
        print(f"    Archivo de log: {entry['log']}")
        print(f"    Para monitorear el progreso simplificado en tiempo real ejecuta:")
        print(f"      tail -f {entry['log']}\n")
        return 0

    from experiments.cli import run_test_from_config

    overrides = {}
    if iterations is not None:
        overrides["num_iterations"] = iterations
    if agent is not None:
        overrides["agent_type"] = agent
    if max_steps is not None:
        overrides["max_steps"] = max_steps
    if delay is not None:
        overrides["step_delay_ms"] = delay
    if output is not None:
        overrides["output_path"] = output

    try:
        session_data = run_test_from_config(config_file, overrides=overrides)
        return 0 if session_data else 1
    except KeyboardInterrupt:
        print("\n[!] Ejecución interrumpida por el usuario.")
        return 130
    except Exception as exc:
        print(f"\n[ERROR] Falló la ejecución del test: {exc}", file=sys.stderr)
        return 1


def run_gui() -> int:
    """Inicia la interfaz gráfica de usuario con PySide6."""
    from controllers.chat_controller import ChatController
    from controllers.graph_controller import GraphController
    from interface.ui import MainWindow, create_application

    print("Initializing application...")
    app = create_application()

    graph_controller = GraphController()
    chat_controller = ChatController(graph_controller)

    window = MainWindow(graph_controller, chat_controller)
    window.show()
    return app.exec()


def run_matrix_cli(argv: list[str]) -> int:
    """Subcomando `matrix`: crea una matriz de experimentos desde una config o reanuda una existente."""
    parser = argparse.ArgumentParser(
        prog="main.py matrix",
        description="Runner de matriz: desafíos × niveles × seeds × modelos × agentes × modos de comandos.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("config", nargs="?", help="Config JSON de la matriz (ver test_configs/matrix_example.json).")
    group.add_argument("--resume", metavar="DIR", help="Reanuda la matriz guardada en DIR (test_results/matrix_<id>).")
    parser.add_argument(
        "--background", "-b", action="store_true",
        help="Juega la matriz desacoplada en segundo plano, con la salida en test_results/launches/.",
    )
    args = parser.parse_args(argv)

    if args.background:
        from experiments.launcher import launch_matrix
        from experiments.matrix import MatrixRunner, load_matrix_config

        try:
            matrix_dir = args.resume or MatrixRunner.create(load_matrix_config(args.config)).matrix_dir
        except Exception as exc:
            print(f"\n[ERROR] {exc}", file=sys.stderr)
            return 1
        entry = launch_matrix(matrix_dir)
        print(f"\n[✓] Matriz iniciada en segundo plano con PID {entry['pid']}")
        print(f"    Resultados: {matrix_dir}")
        print(f"    Log: tail -f {entry['log']}\n")
        return 0

    from experiments.cli import run_matrix

    try:
        run_matrix(config_path=args.config, resume_dir=args.resume)
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1


def run_stats_cli(argv: list[str]) -> int:
    """Subcomando `stats`: media, desviación e IC 95% por bootstrap de una matriz (stats.json y stats.csv)."""
    parser = argparse.ArgumentParser(prog="main.py stats", description="Estadísticas de una matriz de experimentos.")
    parser.add_argument("matrix_dir", help="Carpeta de la matriz (test_results/matrix_<id>).")
    args = parser.parse_args(argv)

    from experiments.cli import run_stats

    try:
        run_stats(args.matrix_dir)
        return 0
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1


def run_report_cli(argv: list[str]) -> int:
    """Subcomando `report`: reporte HTML estático de una sesión (JSON) o de una matriz (carpeta con manifest)."""
    parser = argparse.ArgumentParser(
        prog="main.py report",
        description="Reporte HTML de una sesión (test_session_*.json) o de una matriz (test_results/matrix_<id>).",
    )
    parser.add_argument("path", help="JSON de una sesión o carpeta de una matriz.")
    args = parser.parse_args(argv)

    from experiments.matrix import MANIFEST_NAME

    try:
        if os.path.isdir(args.path):
            if not os.path.exists(os.path.join(args.path, MANIFEST_NAME)):
                raise ValueError(f"{args.path} no es una carpeta de matriz (no tiene {MANIFEST_NAME}).")
            from reports.matrix_page import write_matrix_report

            index = write_matrix_report(args.path)
        else:
            from reports.session_page import write_session_report

            index = write_session_report(args.path)
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
    report_dir = os.path.dirname(os.path.abspath(index))
    print(f"Reporte: {os.path.abspath(index)}")
    print("Para verlo desde tu PC por SSH:")
    print(f"  {sys.executable} -m http.server 8000 -d {report_dir}")
    print("  ssh -L 8000:localhost:8000 <usuario>@<servidor>   # y abre http://localhost:8000")
    return 0


def main() -> int:
    # La consola de Windows usa cp1252 por defecto: sin esto, ✓, → o · rompen la salida
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) > 1 and sys.argv[1] == "tui":
        from tui.app import run

        return run()
    if len(sys.argv) > 1 and sys.argv[1] == "report":
        return run_report_cli(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "matrix":
        return run_matrix_cli(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "stats":
        return run_stats_cli(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "llm":
        from agente.llm_check import run as run_llm

        return run_llm(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "colony":
        from colony.cli import run as run_colony

        return run_colony(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "colony-calibrate":
        from colony.calibration import run as run_calibration

        return run_calibration(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "colony-validate":
        from colony.validation import run as run_validation

        return run_validation(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] == "colony-batch":
        from colony.batch import run as run_batch

        return run_batch(sys.argv[2:])

    parser = argparse.ArgumentParser(
        description="TextWorld Agent Platform - Interfaz Gráfica y Benchmark Headless CLI"
    )
    parser.add_argument(
        "--config-file",
        "-c",
        type=str,
        default=None,
        help="Ruta al archivo JSON de configuración exportado para ejecutar los tests desde la terminal.",
    )
    parser.add_argument(
        "--iterations",
        "-n",
        type=int,
        default=None,
        help="Sobrescribe el número de iteraciones/partidas a ejecutar.",
    )
    parser.add_argument(
        "--agent",
        "-a",
        type=str,
        default=None,
        help="Sobrescribe el tipo de agente ('random', 'classic_memory', 'rag_memory', 'abm_memory').",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Sobrescribe el límite máximo de pasos por partida.",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=None,
        help="Delay en milisegundos entre pasos (0 para máxima velocidad).",
    )
    parser.add_argument(
        "--background",
        "-b",
        action="store_true",
        help="Ejecuta el test desacoplado en segundo plano y redirige la salida a un archivo de log en test_results/.",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Ruta del JSON de la sesión (por defecto test_results/test_session_<id>.json).",
    )

    args = parser.parse_args()

    if args.config_file:
        return run_cli_test(
            config_file=args.config_file,
            iterations=args.iterations,
            agent=args.agent,
            max_steps=args.max_steps,
            delay=args.delay,
            background=args.background,
            output=args.output,
        )
    else:
        return run_gui()


if __name__ == "__main__":
    raise SystemExit(main())
