"""Worker Qt de la GUI (obsoleta) que ejecuta el motor de experimentos en un hilo aparte."""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QThread, Signal

from experiments.engine import TestRunnerEngine


class TestRunnerWorker(QThread):
    """Worker en segundo plano para ejecutar benchmarks y suites de test del agente (PySide6)."""

    test_started = Signal(int)                          # total_iterations
    iteration_started = Signal(int, int)                # current_index (1-based), total_iterations
    step_progress = Signal(int, int, int)               # iteration_idx, current_step, max_steps
    iteration_completed = Signal(dict)                  # iteration_data
    progress_updated = Signal(dict)                     # progress_stats
    test_finished = Signal(dict)                        # session_data
    test_error = Signal(str)                            # error_message

    def __init__(
        self,
        mode: str,
        world_config: dict,
        test_config: dict,
        max_steps: int,
        agent_type: str = "random",
        agent_config: dict | None = None,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self.mode = mode
        self.world_config = world_config
        self.test_config = test_config
        self.max_steps = max_steps
        self.agent_type = agent_type or "random"
        self.agent_config = agent_config if agent_config is not None else {}

        self.num_iterations: int = int(test_config.get("num_iterations", 5))
        self.variation_mode: str = test_config.get("variation_mode", "same_world")
        self.step_delay_ms: int = int(test_config.get("step_delay_ms", 0))

        self.engine = TestRunnerEngine(
            mode=self.mode,
            world_config=self.world_config,
            test_config=self.test_config,
            max_steps=self.max_steps,
            agent_type=self.agent_type,
            agent_config=self.agent_config,
            on_test_started=self.test_started.emit,
            on_iteration_started=self.iteration_started.emit,
            on_step_progress=self.step_progress.emit,
            on_iteration_completed=self.iteration_completed.emit,
            on_progress_updated=self.progress_updated.emit,
            on_test_finished=self.test_finished.emit,
            on_test_error=self.test_error.emit,
        )

    @property
    def _is_cancelled(self) -> bool:
        return self.engine._is_cancelled

    @_is_cancelled.setter
    def _is_cancelled(self, val: bool) -> None:
        self.engine._is_cancelled = val

    def cancel(self) -> None:
        """Solicita la cancelación limpia del proceso de test."""
        self.engine.cancel()

    def run(self) -> None:
        try:
            self.engine.run()
        except Exception:
            # El error ya fue capturado y emitido a través de on_test_error
            pass
