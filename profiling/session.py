"""Opt-in profiling of the training and sampling paths in one process.

Region timings are diagnostic, not additive CPU+GPU wall times. No region
synchronizes CUDA. Only measurement-window boundaries synchronize the device.
"""
import json
import logging
import platform
import sys
import time
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch

from profiling import check_training_output, write_csv
from profiling.stages import stage_rows
from profiling.trace import iter_trace_events


_SESSION = None
_NOOP = nullcontext()
_LOG = logging.getLogger(__name__)


class TerminalProgress:
  """Write live progress to stdout, with milestone lines when redirected."""
  def __init__(self, enabled):
    self.enabled = enabled
    self.inline = enabled and sys.stdout.isatty()
    self.line_open = False
    self.last_draw = 0.

  def update(self, label, completed, total):
    if not self.enabled:
      return
    if self.inline:
      now = time.monotonic()
      if self.line_open and completed < total and now - self.last_draw < .1:
        return
      filled = 20 * completed // total
      bar = '#' * filled + '-' * (20 - filled)
      self.line_open = completed < total
      self.last_draw = now
      print(f'\r{label} [{bar}] {completed:>{len(str(total))}}/{total} steps',
            end='' if self.line_open else '\n', flush=True)
    elif completed == total or completed % max(1, (total + 9) // 10) == 0:
      print(f'{label} {completed}/{total} steps', flush=True)

  def close(self):
    if self.line_open:
      print(flush=True)
      self.line_open = False


def region(name):
  if _SESSION is not None and _SESSION.recording:
    return torch.autograd.profiler.record_function("sde/" + name)
  return _NOOP


def iteration(kind, index):
  if _SESSION is not None and _SESSION.kind == kind:
    return _SESSION.iteration(index)
  return _NOOP


def phase(name):
  """Measure a coarse endpoint, e.g. initialization/output, outside the trace.

  CUDA events measure stream elapsed time, including idle gaps, NOT kernel time.
  """
  if _SESSION is not None:
    return _SESSION.phase(name)
  return _NOOP


def training_done():
  return _SESSION is not None and _SESSION.kind == "train" and _SESSION.done


def pause_step_progress():
  """Finish the current terminal line before other training output."""
  if _SESSION is not None:
    _SESSION.progress.close()


def synchronize(device):
  if torch.device(device).type == "cuda":
    torch.cuda.synchronize(device)


class ProfileSession:
  """Capture one bounded window; sampling continues after the window closes.

  Training callers stop after ``done``. Warmup is actual unprofiled execution.
  Baseline mode disables profiler/region/CUDA-event instrumentation entirely.
  """
  def __init__(self, output, kind, device, mode="trace", warmup=5, active=10,
               metadata=None, progress=False, operators=False):
    if kind not in ("train", "sample") or mode not in ("trace", "baseline"):
      raise ValueError("kind must be train/sample; mode must be trace/baseline")
    if warmup < 0 or active < 1:
      raise ValueError("warmup >= 0 and active >= 1 are required")
    self.output = Path(output)
    self.kind, self.mode = kind, mode
    self.device = torch.device(device)
    self.cuda = self.device.type == "cuda"
    self.warmup, self.active = warmup, active
    self.progress = TerminalProgress(progress)
    self.metadata = dict(metadata or {})
    self.operators = operators
    self.recording = self.done = False
    self.seen = 0
    self.completed_steps = 0
    self.steps, self.phases = [], []
    self.profiler = None
    self.started = False
    self.window_ms = None
    self.peak_allocated = self.peak_reserved = None

  def __enter__(self):
    global _SESSION
    if _SESSION is not None:
      raise RuntimeError("Nested/concurrent profiling sessions are unsupported")
    # Prevent accidental mixing/overwriting of different measurement runs.
    self.output.mkdir(parents=True, exist_ok=True)
    if self.kind == 'train':
      check_training_output(self.output)
    elif any(self.output.iterdir()):
      raise ValueError("Profiling output directory must be empty: " + str(self.output))
    if self.cuda and torch.cuda.device_count() > 1:
      raise ValueError("Use CUDA_VISIBLE_DEVICES to expose one GPU for profiling")
    _SESSION = self
    _LOG.info('%s profiling (%s) on %s. Output directory: %s',
              self.kind, self.mode, self.device, self.output.resolve())
    if self.warmup:
      _LOG.info('%s warmup scheduled for %d steps before measurement',
                self.kind, self.warmup)
    return self

  def _events(self):
    if not self.cuda or self.mode != "trace":
      return None
    with torch.cuda.device(self.device):
      start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
      start.record(torch.cuda.current_stream(self.device))
    return start, end

  def _end_event(self, events):
    if events is not None:
      events[1].record(torch.cuda.current_stream(self.device))

  def _start(self, index):
    _LOG.info('Starting %s %s measurement at step index %d (%d steps)',
              self.kind, self.mode, index, self.active)
    synchronize(self.device)
    if self.mode == "trace":
      activities = [torch.profiler.ProfilerActivity.CPU]
      if self.cuda:
        activities.append(torch.profiler.ProfilerActivity.CUDA)
      self.profiler = torch.profiler.profile(activities=activities,
          record_shapes=False, profile_memory=False, with_stack=False)
      self.profiler.start()
      self.recording = True
    if self.cuda:
      torch.cuda.reset_peak_memory_stats(self.device)
    self.started = True
    self.window_start = time.perf_counter()

  def _finish(self):
    if not self.started or self.done:
      return
    synchronize(self.device)
    self.window_ms = (time.perf_counter() - self.window_start) * 1000.
    completed = self.completed_steps
    if completed == self.active:
      self.progress.update(f'{self.kind} {self.mode}', completed, self.active)
    self.progress.close()
    if self.cuda:
      self.peak_allocated = torch.cuda.max_memory_allocated(self.device)
      self.peak_reserved = torch.cuda.max_memory_reserved(self.device)
    self.recording = False
    if self.profiler is not None:
      self.profiler.stop()
    self.done = True
    _LOG.info('%s %s window ended. Measured steps: %d/%d. Wall time: %.3f s',
              self.kind, self.mode, completed, self.active, self.window_ms / 1000.)
    if self.kind == 'sample' and completed == self.active:
      remaining = self.metadata.get('sampling_steps', self.seen) - self.seen
      if remaining > 0:
        _LOG.info('Continuing sampling after the measurement window (%d steps)', remaining)

  @contextmanager
  def iteration(self, index):
    if self.done or self.seen < self.warmup:
      label = 'Sampling after trace' if self.done else f'{self.kind} warmup'
      total = self.metadata.get('sampling_steps', 0) if self.done else self.warmup
      first = self.warmup + self.active if self.done else 0
      if total and self.seen == first:
        self.progress.update(label, self.seen, total)
      try:
        yield
        if self.seen < total:
          self.progress.update(label, self.seen + 1, total)
      finally:
        self.seen += 1
      return
    if not self.started:
      self._start(index)
      self.progress.update(f'{self.kind} {self.mode}', 0, self.active)
    events = self._events()
    start = time.perf_counter()
    completed = False
    try:
      with (torch.autograd.profiler.record_function("iteration/" + self.kind)
            if self.recording else _NOOP):
        yield
      completed = True
    finally:
      cpu_ms = (time.perf_counter() - start) * 1000.
      self._end_event(events)
      self.steps.append(dict(index=index, cpu_submit_ms=cpu_ms,
                             _events=events, completed=completed))
      self.seen += 1
      if completed:
        self.completed_steps += 1
      # Failed attempts still occupy a slot in the requested measurement window.
      if len(self.steps) >= self.active:
        self._finish()
      elif completed:
        self.progress.update(f'{self.kind} {self.mode}', self.completed_steps, self.active)

  @contextmanager
  def phase(self, name):
    events = self._events()
    start = time.perf_counter()
    try:
      with region(name):
        yield
    finally:
      self._end_event(events)
      self.phases.append(dict(phase=name,
          cpu_elapsed_ms=(time.perf_counter() - start) * 1000., _events=events))

  def __exit__(self, exc_type, exc, traceback):
    global _SESSION
    retain_profiler = False
    try:
      self._finish()
      self.progress.close()
      synchronize(self.device)
      if exc is not None or self.completed_steps != self.active:
        _LOG.warning('%s profiling ended before completing the requested run. Exporting available data.',
                     self.kind)
      _LOG.info('Exporting %s profiling data to %s', self.kind, self.output.resolve())
      self._save(exc)
      _LOG.info('Profiling summary saved to %s', (self.output / 'summary.json').resolve())
      retain_profiler = self.operators and exc is None
    finally:
      if not retain_profiler:
        self.profiler = None
      _SESSION = None

  def write_report(self, plots=True):
    """Render the report, then write the operator table if requested."""
    try:
      if plots:
        from profiling.plot import render_run
        render_run(self.output)
      if self.operators and self.profiler is not None:
        _LOG.info('Writing the optional operator summary')
        averages = self.profiler.key_averages()
        with open(self.output / "operators.txt", "w", encoding="utf-8") as f:
          f.write(averages.table(sort_by="self_cpu_time_total", row_limit=80))
          if self.cuda and averages:
            key = ("self_device_time_total" if hasattr(averages[0],
                    "self_device_time_total") else "self_cuda_time_total")
            f.write("\n\n" + averages.table(sort_by=key, row_limit=80))
    finally:
      self.profiler = None

  def _save(self, error):
    kernel_count = attributed_kernel_count = 0
    trace_origin_us = None
    for row in self.steps + self.phases:
      events = row.pop("_events")
      row["cuda_stream_ms"] = (events[0].elapsed_time(events[1])
                                if events is not None else None)
    steps_path = self.output / 'steps.csv'
    step_fields = ['index', 'cpu_submit_ms', 'cuda_stream_ms', 'completed', 'cuda_kernel_ms']
    write_csv(steps_path, self.steps, step_fields)
    write_csv(self.output / "phases.csv", self.phases,
              ["phase", "cpu_elapsed_ms", "cuda_stream_ms"])
    if self.profiler is not None:
      trace = self.output / 'trace.json'
      _LOG.info('Writing the Chrome trace to %s', trace.resolve())
      self.profiler.export_chrome_trace(str(trace))
      _LOG.info('Reading the exported trace for stage and step statistics (%.1f MiB)',
                trace.stat().st_size / 2**20)
      rows, kernel_count, attributed_kernel_count, trace_origin_us = stage_rows(
          iter_trace_events(trace), steps=self.steps, kind=self.kind)
      write_csv(steps_path, self.steps, step_fields)
      write_csv(self.output / "stages.csv", rows, ["stage", "calls",
          "inclusive_cpu_ms", "exclusive_scope_cpu_ms", "inclusive_cuda_kernel_ms",
          "exclusive_scope_cuda_kernel_ms"])
    if self.cuda and self.profiler is not None and not kernel_count:
      warnings.warn('No CUDA kernel activities were captured (check CUPTI warnings). '
                    'Wall times and CUDA-event step intervals remain available; '
                    'kernel breakdown/timeline are unavailable.', RuntimeWarning)
    completed = self.completed_steps
    summary = dict(schema_version=1, kind=self.kind, mode=self.mode,
        device=str(self.device), torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda, python_version=platform.python_version(),
        cuda_kernel_trace_available=bool(kernel_count),
        cuda_kernel_count=kernel_count, cuda_kernel_attributed_count=attributed_kernel_count,
        trace_origin_us=trace_origin_us,
        gpu_name=torch.cuda.get_device_name(self.device) if self.cuda else None,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        warmup_steps=self.warmup, requested_steps=self.active,
        step_progress_enabled=self.progress.enabled,
        measured_steps=completed, complete=(error is None and completed == self.active),
        error=str(error) if error else None,
        window_wall_ms=self.window_ms, peak_allocated_bytes=self.peak_allocated,
        peak_reserved_bytes=self.peak_reserved, metadata=self.metadata,
        ms_per_iteration=(self.window_ms / completed if completed else None),
        samples_per_second=(completed * self.metadata['batch_size'] * 1000. /
            self.window_ms if completed and self.window_ms and
            self.kind == 'train' and 'batch_size' in self.metadata else None),
        timing_notes=["CPU elapsed includes waits; CPU and GPU times overlap.",
          "CUDA stream intervals include idle gaps, not just kernel execution.",
          "Exclusive stage times exclude nested named scopes.",
          "Stage and step CUDA totals sum recorded kernel durations assigned by CPU launch. Concurrent kernels can overlap.",
          "Trace timings include instrumentation overhead; use baseline for throughput.",
          "With terminal progress enabled, the measurement window includes display overhead.",
          "Memory peaks cover the measured iteration window, not the entire process.",
          "Steps include configured logging/evaluation/checkpoint work; aux scopes identify it."])
    with open(self.output / "summary.json", "w", encoding="utf-8") as f:
      json.dump(summary, f, indent=2, default=str)
