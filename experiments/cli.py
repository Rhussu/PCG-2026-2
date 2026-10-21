"""Ejecución de sesiones de test desde la terminal (modo headless)."""
from __future__ import annotations

import signal

from experiments.engine import TestRunnerEngine, load_test_configuration


def _raise_keyboard_interrupt(signum, frame) -> None:
    raise KeyboardInterrupt(f"señal {signal.Signals(signum).name}")


def run_test_from_config(config_path: str, overrides: dict | None = None) -> dict:
    """Ejecuta una sesión de pruebas desde la terminal en modo headless y muestra el progreso simplificado."""
    import sys

    cfg = load_test_configuration(config_path)
    overrides = overrides or {}

    mode = overrides.get("mode", cfg.get("mode", "custom"))
    world_config = cfg.get("world_config", {})
    test_config = dict(cfg.get("test_config", {}))
    max_steps = int(overrides.get("max_steps", cfg.get("max_steps", 50)))

    agent_type = overrides.get("agent_type", cfg["agent_type"])
    agent_config = cfg["agent_config"]

    if "num_iterations" in overrides and overrides["num_iterations"] is not None:
        test_config["num_iterations"] = int(overrides["num_iterations"])
    if "step_delay_ms" in overrides and overrides["step_delay_ms"] is not None:
        test_config["step_delay_ms"] = int(overrides["step_delay_ms"])

    num_iterations = int(test_config.get("num_iterations", 5))
    is_tty = sys.stdout.isatty()

    # Códigos ANSI simples para mejorar la visualización en terminal
    C_RESET = "\033[0m" if is_tty else ""
    C_BOLD = "\033[1m" if is_tty else ""
    C_CYAN = "\033[36m" if is_tty else ""
    C_GREEN = "\033[32m" if is_tty else ""
    C_YELLOW = "\033[33m" if is_tty else ""
    C_RED = "\033[31m" if is_tty else ""
    C_DIM = "\033[2m" if is_tty else ""

    print(f"\n{C_CYAN}{'='*75}{C_RESET}")
    print(f"{C_BOLD}{C_CYAN}  TEXTWORLD AGENT BENCHMARK RUNNER (TERMINAL HEADLESS){C_RESET}")
    print(f"{C_CYAN}{'='*75}{C_RESET}")
    print(f"  {C_BOLD}Configuración :{C_RESET} {config_path}")
    print(f"  {C_BOLD}Modo          :{C_RESET} {mode}")
    print(f"  {C_BOLD}Agente        :{C_RESET} {agent_type}")
    if isinstance(agent_config, dict) and agent_config.get("llm_model"):
        print(f"  {C_BOLD}Modelo LLM    :{C_RESET} {agent_config.get('llm_model')} ({agent_config.get('llm_base_url', '')})")
    print(f"  {C_BOLD}Iteraciones   :{C_RESET} {num_iterations} partida(s)")
    print(f"  {C_BOLD}Límite pasos  :{C_RESET} {max_steps} pasos/partida")
    print(f"{C_CYAN}{'-'*75}{C_RESET}")
    print(f"  Iniciando ejecución... (Presiona Ctrl+C para detener limpiamente)\n")
    sys.stdout.flush()

    def on_iteration_started(it: int, total: int) -> None:
        if is_tty:
            sys.stdout.write(f"\r  {C_YELLOW}[{it}/{total}]{C_RESET} Ejecutando partida {it}...                              ")
            sys.stdout.flush()
        else:
            print(f"  [{it}/{total}] Ejecutando partida {it}...", flush=True)

    def on_step_progress(it: int, step: int, max_s: int) -> None:
        if is_tty and (step % 2 == 0 or step == max_s):
            sys.stdout.write(f"\r  {C_YELLOW}[{it}/{num_iterations}]{C_RESET} Paso {step}/{max_s}...                              ")
            sys.stdout.flush()

    def on_iteration_completed(data: dict) -> None:
        it = data["iteration"]
        won = data["won"]
        lost = data["lost"]
        status = data["status"]
        steps = data["steps"]
        score = data["score"]
        max_s = data["max_score"]
        dur = data["duration"]
        rooms = data["rooms_discovered"]

        if won:
            sym = f"{C_GREEN}✓ {status}{C_RESET}"
        elif lost:
            sym = f"{C_RED}✗ {status}{C_RESET}"
        else:
            sym = f"{C_YELLOW}⏱ {status}{C_RESET}"

        line = f"  [{it}/{num_iterations}] {sym} en {steps} pasos | Score: {score}/{max_s} | Salas: {rooms} | ({dur}s)"
        if is_tty:
            sys.stdout.write("\r" + " " * 75 + "\r")
        print(line, flush=True)

    def on_progress_updated(prog: dict) -> None:
        pct = prog.get("percent", 0.0)
        completed = prog.get("completed", 0)
        total = prog.get("total", num_iterations)
        wins = prog.get("wins", 0)
        rate = prog.get("win_rate", 0.0)
        elapsed = prog.get("elapsed_s", 0.0)
        eta = prog.get("eta_s", 0.0)

        filled = int(round(20 * completed / max(1, total)))
        bar = "█" * filled + "░" * (20 - filled)
        prog_line = f"  {C_DIM}Progreso: [{bar}] {pct:.1f}% ({completed}/{total}) | Victorias: {wins}/{completed} ({rate:.1f}%) | Tiempo: {elapsed}s | ETA: {eta}s{C_RESET}"
        print(prog_line, flush=True)

    engine = TestRunnerEngine(
        mode=mode,
        world_config=world_config,
        test_config=test_config,
        max_steps=max_steps,
        agent_type=agent_type,
        agent_config=agent_config,
        on_iteration_started=on_iteration_started,
        on_step_progress=on_step_progress,
        on_iteration_completed=on_iteration_completed,
        on_progress_updated=on_progress_updated,
    )

    # Un kill normal (SIGTERM) o el corte de la conexión SSH (SIGHUP) cancelan y guardan igual que Ctrl+C
    previous_handlers = {sig: signal.signal(sig, _raise_keyboard_interrupt) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        session_data = engine.run()
    except KeyboardInterrupt:
        print(f"\n{C_YELLOW}[!] Interrupción detectada. Sesión guardada como 'cancelado'.{C_RESET}", flush=True)
        if engine.session_data:
            print(f"  -> {C_BOLD}{engine.session_data['saved_filepath']}{C_RESET}", flush=True)
        raise
    except Exception as exc:
        print(f"\n{C_RED}[ERROR CRÍTICO] La ejecución del test se detuvo: {exc}{C_RESET}", flush=True)
        if engine.session_data:
            print(f"  Sesión guardada como 'error' en: {C_BOLD}{engine.session_data['saved_filepath']}{C_RESET}", flush=True)
        raise
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)

    summary = session_data.get("summary", {})
    saved_path = session_data.get("saved_filepath", "")

    print(f"\n{C_CYAN}{'-'*75}{C_RESET}")
    print(f"{C_BOLD}{C_GREEN}  RESUMEN FINAL DEL BENCHMARK:{C_RESET}")
    print(f"{C_CYAN}{'-'*75}{C_RESET}")
    print(f"  {C_BOLD}Estado              :{C_RESET} {session_data['status']}")
    print(f"  {C_BOLD}Duración Total      :{C_RESET} {summary.get('total_duration_s', 0)}s")
    print(f"  {C_BOLD}Partidas            :{C_RESET} {summary.get('total_runs', 0)} / {summary.get('target_runs', num_iterations)} (incompletas: {summary.get('incomplete_runs', 0)})")
    print(f"  {C_BOLD}Victorias           :{C_RESET} {C_GREEN}{summary.get('wins', 0)}{C_RESET} ({summary.get('win_rate_percent', 0.0)}%)")
    print(f"  {C_BOLD}Derrotas            :{C_RESET} {C_RED}{summary.get('losses', 0)}{C_RESET}")
    print(f"  {C_BOLD}Límite de Pasos     :{C_RESET} {C_YELLOW}{summary.get('timeouts', 0)}{C_RESET}")
    print(f"  {C_BOLD}Pasos Promedio      :{C_RESET} {summary.get('avg_steps', 0.0)} (Mín: {summary.get('min_steps', 0)}, Máx: {summary.get('max_steps', 0)})")
    print(f"  {C_BOLD}Puntaje Promedio    :{C_RESET} {summary.get('avg_score', 0.0)}")
    print(f"  {C_BOLD}Habitaciones Prom.  :{C_RESET} {summary.get('avg_rooms_discovered', 0.0)}")
    print(f"  {C_BOLD}Ratio Eficiencia    :{C_RESET} {summary.get('efficiency_ratio', 0.0)} pts/paso")
    print(f"{C_CYAN}{'-'*75}{C_RESET}")
    print(f"  {C_BOLD}Resultados guardados en:{C_RESET}")
    print(f"  -> {C_BOLD}{saved_path}{C_RESET}")
    print(f"{C_CYAN}{'='*75}{C_RESET}\n")
    sys.stdout.flush()

    return session_data
