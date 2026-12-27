
"""
Reusable terminal progress utility for the GPT LLM project.

Features:
    - Dynamic terminal progress display.
    - Completed, remaining, and percentage calculations.
    - Elapsed time, estimated remaining time, and ETA.
    - Token counting and tokens-per-second throughput.
    - Custom metrics such as loss, learning rate, epoch, and vocabulary.
    - Support for known and unknown workloads.
    - Convenience methods for training, tokenization, and downloading.
    - Standard-library only.

Example:
    progress = Progress(
        total=1000,
        description="Model Pre-Training",
        unit="steps",
        total_tokens=2_000_000
    )

    progress.start()

    for step in range(1000):
        # Perform training step here.

        progress.update(
            tokens=2048,
            metrics={
                "Loss": 2.3841,
                "Learning Rate": 0.0003,
            }
        )

    progress.finish()
"""

import sys
import time
import shutil

from datetime import datetime
from typing import Any, Dict, Optional


class Progress:
    """
    Centralized progress tracker and terminal renderer.

    The class is process-independent. Each module supplies its own
    workload information and optional metrics.

    Args:
        total: Total expected work. Use None for an unknown total.
        description: Name of the current operation.
        unit: Unit of work, such as steps, files, records, or batches.
        total_tokens: Expected total tokens, if known.
        show_percentage: Display completion percentage.
        show_eta: Display estimated remaining time.
        show_time: Display elapsed and current time.
        bar_width: Width of the visual progress bar.
        refresh_interval: Minimum time between terminal redraws.
        stream: Output stream. Defaults to sys.stdout.
    """

    def __init__(
        self,
        total: Optional[int],
        description: str = "Processing",
        unit: str = "steps",
        total_tokens: Optional[int] = None,
        show_percentage: bool = True,
        show_eta: bool = True,
        show_time: bool = True,
        bar_width: int = 35,
        refresh_interval: float = 0.1,
        stream=None,
    ) -> None:

        if total is not None and total < 0:
            raise ValueError("total cannot be negative.")

        if total_tokens is not None and total_tokens < 0:
            raise ValueError("total_tokens cannot be negative.")

        self.total = total
        self.description = description
        self.unit = unit

        self.total_tokens = total_tokens
        self.processed_tokens = 0

        self.show_percentage = show_percentage
        self.show_eta = show_eta
        self.show_time = show_time

        self.bar_width = max(5, bar_width)
        self.refresh_interval = max(0.0, refresh_interval)

        self.stream = stream if stream is not None else sys.stdout

        # Workload tracking.
        self.completed = 0
        self.status = "Starting"

        # Custom process-specific information.
        self.metrics: Dict[str, Any] = {}

        # Timing information.
        self.start_timestamp: Optional[float] = None
        self.end_timestamp: Optional[float] = None
        self.last_refresh = 0.0

        # Terminal rendering information.
        self.previous_lines = 0
        self.started = False
        self.finished = False

        # Tokenizer-specific display state. Generic progress users do not
        # need to populate these fields.
        self.tokenizer_mode = False
        self.tokenizer_phase = "Initializing"
        self.tokenizer_phase_start_timestamp: Optional[float] = None
        self.tokenizer_phase_completed_start = 0
        self.tokenizer_vocabulary_size = 0
        self.tokenizer_target_vocab_size = 0

    # -------------------------------------------------------------
    # INITIALIZATION
    # -------------------------------------------------------------

    def start(self) -> "Progress":
        """Start tracking and display the progress panel."""

        if self.started and not self.finished:
            return self

        self.start_timestamp = time.perf_counter()
        self.end_timestamp = None

        self.completed = 0
        self.processed_tokens = 0

        self.status = "Running"
        self.started = True
        self.finished = False

        self._render(force=True)

        return self

    # -------------------------------------------------------------
    # MAIN UPDATE METHODS
    # -------------------------------------------------------------

    def update(
        self,
        n: int = 1,
        completed: Optional[int] = None,
        tokens: Optional[int] = None,
        metrics: Optional[Dict[str, Any]] = None,
        status: Optional[str] = None,
        force: bool = False,
    ) -> None:
        """
        Update the current progress.

        Args:
            n: Additional completed units.
            completed: Absolute completed count. Overrides n.
            tokens: Additional processed tokens.
            metrics: Dictionary of custom metrics.
            status: Current process status.
            force: Force terminal refresh.
        """

        if not self.started:
            self.start()

        if self.finished:
            return

        if n < 0:
            raise ValueError("n cannot be negative.")

        if completed is not None:
            if completed < 0:
                raise ValueError("completed cannot be negative.")

            self.completed = completed
        else:
            self.completed += n

        if self.total is not None:
            self.completed = min(self.completed, self.total)

        if tokens is not None:
            if tokens < 0:
                raise ValueError("tokens cannot be negative.")

            self.processed_tokens += tokens

        if metrics:
            self.metrics.update(metrics)

        if status is not None:
            self.status = status

        self._render(force=force)

    def update_tokens(
        self,
        tokens: int,
        absolute: bool = False,
        force: bool = False,
    ) -> None:
        """
        Update processed-token statistics.

        absolute=False: Add tokens to the existing count.
        absolute=True: Set the total processed-token count.
        """

        if tokens < 0:
            raise ValueError("tokens cannot be negative.")

        if absolute:
            self.processed_tokens = tokens
        else:
            self.processed_tokens += tokens

        self._render(force=force)

    def set_total(self, total: Optional[int]) -> None:
        """Change the expected workload."""

        if total is not None and total < 0:
            raise ValueError("total cannot be negative.")

        self.total = total
        self._render(force=True)

    def set_status(self, status: str) -> None:
        """Change the current operation status."""

        self.status = status
        self._render(force=True)

    def set_metric(self, name: str, value: Any) -> None:
        """Add or update one custom metric."""

        self.metrics[name] = value
        self._render(force=True)

    def set_metrics(self, metrics: Dict[str, Any]) -> None:
        """Add or update multiple custom metrics."""

        self.metrics.update(metrics)
        self._render(force=True)

    # -------------------------------------------------------------
    # PROCESS-SPECIFIC CONVENIENCE METHODS
    # -------------------------------------------------------------

    def update_training(
        self,
        step: Optional[int] = None,
        epoch: Optional[int] = None,
        total_epochs: Optional[int] = None,
        loss: Optional[float] = None,
        learning_rate: Optional[float] = None,
        tokens: Optional[int] = None,
    ) -> None:
        """Update model pre-training or fine-tuning information."""

        metrics = {}

        if step is not None:
            metrics["Step"] = step

        if epoch is not None:
            if total_epochs is not None:
                metrics["Epoch"] = f"{epoch}/{total_epochs}"
            else:
                metrics["Epoch"] = epoch

        if loss is not None:
            metrics["Loss"] = f"{loss:.6f}"

        if learning_rate is not None:
            metrics["Learning Rate"] = f"{learning_rate:.8f}"

        self.update(
            completed=step if step is not None else None,
            tokens=tokens,
            metrics=metrics,
        )

    def update_tokenizer(
        self,
        records: Optional[int] = None,
        vocabulary_size: Optional[int] = None,
        tokens: Optional[int] = None,
        status: Optional[str] = None,
    ) -> None:
        """Update tokenizer training or encoding information."""

        metrics = {}

        if vocabulary_size is not None:
            metrics["Vocabulary Size"] = f"{vocabulary_size:,}"

        if tokens is not None:
            self.update_tokens(tokens)

        if records is not None:
            self.update(completed=records, metrics=metrics, status=status)
        else:
            self.update(metrics=metrics, status=status)

    def update_download(
        self,
        downloaded_bytes: int,
        total_bytes: Optional[int] = None,
        records: Optional[int] = None,
        status: Optional[str] = None,
    ) -> None:
        """Update dataset download information."""

        if downloaded_bytes < 0:
            raise ValueError("downloaded_bytes cannot be negative.")

        if total_bytes is not None:
            self.total = total_bytes

        metrics = {
            "Downloaded": self._format_bytes(downloaded_bytes),
        }

        if total_bytes is not None:
            metrics["Target Size"] = self._format_bytes(total_bytes)

        if records is not None:
            metrics["Records"] = f"{records:,}"

        self.update(
            completed=downloaded_bytes,
            metrics=metrics,
            status=status,
        )

    def show_tokenizer_progress(
        self,
        phase: str,
        current: int,
        total: int,
        vocabulary_size: int,
        target_vocab_size: int,
        force: bool = False,
    ) -> None:
        """
        Update the tokenizer-specific progress display.

        The current workload changes by phase:
            - Scanning corpus: current/total are bytes scanned/total bytes.
            - Training merges: current/total are merges completed/target merges.

        The shared Progress class still performs percentage, elapsed-time,
        remaining-time, ETA, spinner, and terminal-rendering calculations.
        """
        if current < 0 or total < 0:
            raise ValueError("Tokenizer progress values cannot be negative.")

        if vocabulary_size < 0 or target_vocab_size < 0:
            raise ValueError("Vocabulary sizes cannot be negative.")

        if current > total and total > 0:
            current = total

        phase_changed = phase != self.tokenizer_phase

        self.tokenizer_mode = True
        self.tokenizer_phase = phase
        self.tokenizer_vocabulary_size = vocabulary_size
        self.tokenizer_target_vocab_size = target_vocab_size

        # The active phase supplies its own workload and ETA baseline.
        self.total = total
        self.completed = current
        self.unit = "bytes" if "scanning" in phase.lower() else "merges"
        self.status = "Running"

        if phase_changed or self.tokenizer_phase_start_timestamp is None:
            self.tokenizer_phase_start_timestamp = time.perf_counter()
            self.tokenizer_phase_completed_start = current

        if not self.started:
            self.start()

        self._render(force=force)

    def _build_tokenizer_lines(self):
        """Build the compact tokenizer-specific progress panel."""
        percentage = self._percentage()
        elapsed = self._elapsed()

        # Estimate the remaining time using only the active tokenizer phase.
        # Corpus scanning time must not distort the later merge-training ETA.
        if self.finished:
            eta = 0.0
        else:
            remaining = self._remaining()
            phase_elapsed = (
                time.perf_counter() - self.tokenizer_phase_start_timestamp
                if self.tokenizer_phase_start_timestamp is not None
                else 0.0
            )
            phase_completed = max(
                0,
                self.completed - self.tokenizer_phase_completed_start,
            )
            phase_rate = (
                phase_completed / phase_elapsed
                if phase_elapsed > 0
                else 0.0
            )

            if remaining == 0:
                eta = 0.0
            elif remaining is None or phase_rate <= 0:
                eta = None
            else:
                eta = remaining / phase_rate

        if self.finished:
            status_text = "Completed" if self.status == "Completed" else self.status
        else:
            spinner_frames = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
            spinner_index = int(time.perf_counter() * 8) % len(spinner_frames)
            spinner = spinner_frames[spinner_index]
            phase = self.tokenizer_phase
            status_text = f"Running {spinner} | {phase}"

        if percentage is None:
            completion_text = self._make_bar(None) + " --"
        else:
            completion_text = (
                f"{self._make_bar(percentage)} {percentage:6.2f}%"
            )

        lines = [
            " TOKENIZER TRAINING",
            "",
            f" Completion: {completion_text}",
            f" Status    : {status_text}",
            "",
        ]

        if self.start_timestamp is not None:
            start_time = datetime.fromtimestamp(
                time.time() - elapsed
            ).strftime("%H:%M:%S")
            lines.append(f" Started   : {start_time}")

        lines.append(f" Elapsed   : {self._format_time(elapsed)}")
        lines.append(f" Remaining : {self._format_time(eta)}")

        if eta is not None:
            eta_time = datetime.fromtimestamp(
                time.time() + eta
            ).strftime("%H:%M:%S")
            lines.append(f" ETA       : {eta_time}")
        else:
            lines.append(" ETA       : --:--:--")

        lines.append(
            f" Current   : {datetime.now().strftime('%H:%M:%S')}"
        )

        return lines

    # -------------------------------------------------------------
    # CALCULATIONS
    # -------------------------------------------------------------

    def _elapsed(self) -> float:
        """Return elapsed time in seconds."""

        if self.start_timestamp is None:
            return 0.0

        end = (
            self.end_timestamp
            if self.end_timestamp is not None
            else time.perf_counter()
        )

        return max(0.0, end - self.start_timestamp)

    def _percentage(self) -> Optional[float]:
        """Calculate workload completion percentage."""

        if self.total is None or self.total == 0:
            return None

        return min(100.0, (self.completed / self.total) * 100)

    def _remaining(self) -> Optional[int]:
        """Calculate remaining workload."""

        if self.total is None:
            return None

        return max(0, self.total - self.completed)

    def _rate(self) -> float:
        """Calculate completed workload per second."""

        elapsed = self._elapsed()

        if elapsed <= 0:
            return 0.0

        return self.completed / elapsed

    def _token_rate(self) -> float:
        """Calculate processed tokens per second."""

        elapsed = self._elapsed()

        if elapsed <= 0:
            return 0.0

        return self.processed_tokens / elapsed

    def _eta_seconds(self) -> Optional[float]:
        """Estimate remaining time based on average processing speed."""

        remaining = self._remaining()
        rate = self._rate()

        if remaining is None or rate <= 0:
            return None

        return remaining / rate

    # -------------------------------------------------------------
    # FORMATTING
    # -------------------------------------------------------------

    @staticmethod
    def _format_time(seconds: Optional[float]) -> str:
        """Format seconds into HH:MM:SS."""

        if seconds is None:
            return "--:--:--"

        seconds = max(0, int(seconds))

        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)

        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    @staticmethod
    def _format_number(value: int) -> str:
        """Format large numbers with thousands separators."""

        return f"{value:,}"

    @staticmethod
    def _format_bytes(size: int) -> str:
        """Convert bytes into a readable size."""

        value = float(size)

        for unit in ("B", "KB", "MB", "GB", "TB"):
            if value < 1024 or unit == "TB":
                return f"{value:.2f} {unit}"

            value /= 1024

        return f"{value:.2f} TB"

    # -------------------------------------------------------------
    # TERMINAL DISPLAY
    # -------------------------------------------------------------

    def _make_bar(self, percentage: Optional[float]) -> str:
        """Create the visual progress bar."""

        if percentage is None:
            return "[" + ("." * self.bar_width) + "]"

        filled = int(self.bar_width * percentage / 100)
        empty = self.bar_width - filled

        return "[" + ("█" * filled) + ("░" * empty) + "]"

    def _build_lines(self):
        """Build all terminal display lines."""

        if self.tokenizer_mode:
            return self._build_tokenizer_lines()

        percentage = self._percentage()
        remaining = self._remaining()

        lines = []

        lines.append(f" {self.description.upper()}")
        lines.append("")

        # Main progress information.
        if self.total is not None:
            progress_text = (
                f"{self._format_number(self.completed)} / "
                f"{self._format_number(self.total)} {self.unit}"
            )
        else:
            progress_text = (
                f"{self._format_number(self.completed)} {self.unit}"
            )

        lines.append(f" Progress  : {progress_text}")

        if percentage is not None:
            bar = self._make_bar(percentage)

            if self.show_percentage:
                lines.append(
                    f" Completion: {bar} {percentage:6.2f}%"
                )
            else:
                lines.append(f" Completion: {bar}")
        else:
            lines.append(
                f" Completion: {self._make_bar(None)} "
                "(total unknown)"
            )

        if remaining is not None:
            remaining_percentage = (
                100.0 - percentage if percentage is not None else None
            )

            if remaining_percentage is not None:
                lines.append(
                    f" Remaining : {self._format_number(remaining)} "
                    f"{self.unit} ({remaining_percentage:.2f}%)"
                )
            else:
                lines.append(
                    f" Remaining : {self._format_number(remaining)} "
                    f"{self.unit}"
                )

        lines.append(f" Status    : {self.status}")

        # Custom metrics.
        if self.metrics:
            lines.append("")

            for name, value in self.metrics.items():
                lines.append(f" {name:<12}: {value}")

        # Time information.
        if self.show_time:
            lines.append("")

            elapsed = self._elapsed()
            lines.append(
                f" Elapsed   : {self._format_time(elapsed)}"
            )

            if self.show_eta:
                eta = self._eta_seconds()

                lines.append(
                    f" Remaining : {self._format_time(eta)}"
                )

                if eta is not None:
                    eta_time = datetime.fromtimestamp(
                        time.time() + eta
                    ).strftime("%H:%M:%S")

                    lines.append(f" ETA       : {eta_time}")

            if self.start_timestamp is not None:
                start_time = datetime.fromtimestamp(
                    time.time() - elapsed
                ).strftime("%H:%M:%S")

                lines.append(f" Started   : {start_time}")

            current_time = datetime.now().strftime("%H:%M:%S")
            lines.append(f" Current   : {current_time}")

        return lines


    def _render(self, force: bool = False) -> None:
        """Redraw the terminal progress panel in place."""

        if not self.started:
            return

        now = time.perf_counter()

        if (
            not force
            and self.refresh_interval > 0
            and now - self.last_refresh < self.refresh_interval
        ):
            return

        self.last_refresh = now

        lines = self._build_lines()

        # Non-interactive output: print a compact status line.
        if not self.stream.isatty():
            percentage = self._percentage()

            if percentage is None:
                progress = f"{self.completed} {self.unit}"
            else:
                progress = f"{percentage:.2f}%"

            self.stream.write(
                f"\r{self.description}: {progress} | {self.status}"
            )

            if self.finished:
                self.stream.write("\n")

            self.stream.flush()
            return

        width = min(
            100,
            max(50, shutil.get_terminal_size((100, 20)).columns),
        )

        inner_width = width - 2

        # Build the complete dashboard panel.
        panel = [
            "╭" + "─" * inner_width + "╮",
        ]

        for line in lines:
            panel.append(
                "│" + line[:inner_width].ljust(inner_width) + "│"
            )

        panel.append("╰" + "─" * inner_width + "╯")

        # Move to the beginning of the previous dashboard.
        if self.previous_lines > 0:
            self.stream.write(
                f"\033[{self.previous_lines}A"
            )

        # Clear the previous panel area.
        for _ in range(self.previous_lines):
            self.stream.write("\033[2K")
            self.stream.write("\033[1B")

        # Return to the top of the cleared panel.
        if self.previous_lines > 0:
            self.stream.write(
                f"\033[{self.previous_lines}A"
            )

        # Draw the updated panel.
        for index, line in enumerate(panel):
            self.stream.write("\r\033[2K" + line)

            if index < len(panel) - 1:
                self.stream.write("\n")

        self.stream.flush()

        # Track the number of lines for the next redraw.
        self.previous_lines = len(panel)

    # -------------------------------------------------------------
    # COMPLETION AND CLEANUP
    # -------------------------------------------------------------

    def finish(
        self,
        status: str = "Completed",
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Mark the process as completed."""

        if not self.started:
            self.start()

        if self.finished:
            return

        if metrics:
            self.metrics.update(metrics)

        if self.total is not None:
            self.completed = self.total

        self.status = status
        self.end_timestamp = time.perf_counter()
        self.finished = True

        self._render(force=True)

    def close(self, status: str = "Stopped") -> None:
        """Finish terminal output without changing completion count."""

        if self.finished:
            return

        self.status = status
        self.end_timestamp = time.perf_counter()
        self.finished = True

        self._render(force=True)

    def reset(self) -> None:
        """Reset the tracker for a new operation."""

        self.completed = 0
        self.processed_tokens = 0

        self.metrics.clear()

        self.start_timestamp = None
        self.end_timestamp = None

        self.last_refresh = 0.0
        self.previous_lines = 0

        self.started = False
        self.finished = False

        self.status = "Starting"



    def update_data_preparation(
        self,
        processed_bytes: int,
        total_bytes: int,
        chunks: int,
        tokens: int,
        status: str = "Encoding corpus",
    ) -> None:
        """
        Update progress during pre-training dataset preparation.

        Tracks corpus bytes, processed chunks, generated tokens,
        and token processing throughput.

        Args:
            processed_bytes: Number of corpus bytes processed.
            total_bytes: Total source corpus size.
            chunks: Number of chunks processed.
            tokens: Newly generated tokens in the current chunk.
            status: Current preparation status.
        """

        if processed_bytes < 0 or total_bytes < 0:
            raise ValueError("Byte counts cannot be negative.")

        if processed_bytes > total_bytes:
            raise ValueError(
                "processed_bytes cannot exceed total_bytes."
            )

        if chunks < 0 or tokens < 0:
            raise ValueError(
                "Chunks and tokens cannot be negative."
            )

        # Calculate the cumulative token count.
        total_tokens = self.processed_tokens + tokens

        elapsed = self._elapsed()

        token_rate = (
            total_tokens / elapsed
            if elapsed > 0
            else 0.0
        )

        self.update(
            completed=processed_bytes,
            tokens=tokens,
            metrics={
                "Chunks": f"{chunks:,}",
                "Processed Tokens": f"{total_tokens:,}",
                "Token Rate": f"{token_rate:,.2f} tokens/sec",
            },
            status=status,
        )


    def update_pretraining(
        self,
        elapsed_seconds: float,
        total_seconds: float,
        step: int,
        epoch: int,
        total_epochs: int,
        step_loss: Optional[float] = None,
        eval_train_loss: Optional[float] = None,
        eval_val_loss: Optional[float] = None,
        perplexity: Optional[float] = None,
        learning_rate: Optional[float] = None,
        tokens_per_second: Optional[float] = None,
        device: Optional[str] = None,
        status: str = "Training",
    ) -> None:
        """
        Update time-based GPT pre-training progress and metrics.

        Displays training loss, validation loss, perplexity,
        learning rate, throughput, and time information.

        Args:
            elapsed_seconds: Cumulative active training time.
            total_seconds: Requested cumulative training duration.
            step: Current completed optimizer step.
            epoch: Current logical epoch.
            total_epochs: Configured number of epochs.
            step_loss: Loss from the latest training batch.
            eval_train_loss: Latest estimated training loss.
            eval_val_loss: Latest estimated validation loss.
            perplexity: Latest validation perplexity.
            learning_rate: Current learning rate.
            tokens_per_second: Training throughput.
            device: Active training device.
            status: Current training status.
        """

        # ---------------------------------------------------------
        # 1. Validate progress information
        # ---------------------------------------------------------

        if elapsed_seconds < 0:
            raise ValueError("elapsed_seconds cannot be negative.")

        if total_seconds <= 0:
            raise ValueError("total_seconds must be greater than zero.")

        if step < 0:
            raise ValueError("step cannot be negative.")

        if epoch < 0 or total_epochs <= 0:
            raise ValueError("Invalid epoch information.")

        # Set total progress duration in seconds.
        self.total = max(1, int(total_seconds))

        # ---------------------------------------------------------
        # 2. Prepare training metrics
        # ---------------------------------------------------------

        metrics = {
            "Step": f"{step:,}",
            "Epoch": f"{epoch}/{total_epochs}",
            "Learning Rate": (
                f"{learning_rate:.8e}"
                if learning_rate is not None
                else "N/A"
            ),
            "Device": device.upper() if device is not None else "N/A",
            "Batch Loss": (
                f"{step_loss:.6f}"
                if step_loss is not None
                else "N/A"
            ),
            "Train Loss": (
                f"{eval_train_loss:.6f}"
                if eval_train_loss is not None
                else "N/A"
            ),
            "Validation Loss": (
                f"{eval_val_loss:.6f}"
                if eval_val_loss is not None
                else "N/A"
            ),
            "Perplexity": (
                f"{perplexity:.4f}"
                if perplexity is not None
                else "N/A"
            ),
            "Throughput": (
                f"{tokens_per_second:,.0f} tokens/sec"
                if tokens_per_second is not None
                else "N/A"
            ),
        }

        # ---------------------------------------------------------
        # 3. Update progress display
        # ---------------------------------------------------------

        self.update(
            completed=min(int(elapsed_seconds), self.total),
            metrics=metrics,
            status=status,
            force=True,
        )
