"""Summarize named CPU scopes and the kernels they launch in a Kineto trace."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional


@dataclass
class _Stage:
  start: float
  end: float
  row: dict
  parent: Optional['_Stage']
  aux_prefix: str


def _stage_at(stages, timestamp):
  index = bisect_right(stages, timestamp, key=lambda stage: stage.start) - 1
  stage = stages[index] if index >= 0 else None
  while stage is not None and timestamp >= stage.end:
    stage = stage.parent
  return stage


def _cpu_stages(annotations):
  rows = {}
  by_thread = defaultdict(list)
  backward_by_process = defaultdict(list)
  for thread, events in annotations.items():
    parent = None
    for event in sorted(events, key=lambda e: (e['ts'], -e['dur'])):
      start, duration = event['ts'], event['dur']
      while parent is not None and start >= parent.end:
        parent = parent.parent
      name = event['name'][4:]
      prefix = parent.aux_prefix if parent else ''
      label = prefix + name
      row = rows.setdefault(label, dict(stage=label, calls=0,
          inclusive_cpu_ms=0., exclusive_scope_cpu_ms=0.,
          inclusive_cuda_kernel_ms=0., exclusive_scope_cuda_kernel_ms=0.))
      row['calls'] += 1
      row['inclusive_cpu_ms'] += duration / 1000.
      row['exclusive_scope_cpu_ms'] += duration / 1000.
      if parent is not None:
        parent.row['exclusive_scope_cpu_ms'] -= duration / 1000.
      stage = _Stage(start, start + duration, row, parent,
                     name + '/' if name.startswith('aux/') else prefix)
      by_thread[thread].append(stage)
      if name == 'T4/backward':
        backward_by_process[thread[0]].append(stage)
      parent = stage
  return sorted(rows.values(), key=lambda row: row['stage']), by_thread, backward_by_process


def stage_rows(trace_events, *, steps=(), kind=None):
  """Return stage statistics and fill kernel times in matching step rows."""
  annotations = defaultdict(list)
  autograd_ops = defaultdict(list)
  launches = {}
  kernels = []
  origin = None
  iteration_name = f'iteration/{kind}' if steps else None
  iterations = []
  for event in trace_events:
    if event.get('ph') != 'X':
      continue
    category = event.get('cat')
    name = event.get('name', '')
    if name.startswith('iteration/'):
      start = event['ts']
      origin = start if origin is None else min(origin, start)
      if name == iteration_name and category == 'user_annotation':
        iterations.append((start, start + event['dur'], event['pid']))
    if category == 'kernel':
      kernels.append((event.get('args', {}).get('correlation'), event['dur']))
    elif category in ('cuda_runtime', 'cuda_driver'):
      correlation = event.get('args', {}).get('correlation')
      if correlation:
        # A reused ID alone cannot identify which host call owns a kernel.
        launches[correlation] = (None if correlation in launches else
                                 (event['pid'], event['tid'], event['ts']))
    elif category == 'user_annotation' and name.startswith('sde/'):
      annotations[event['pid'], event['tid']].append(event)
    elif category == 'cpu_op' and name.startswith('autograd::engine::evaluate_function:'):
      autograd_ops[event['pid'], event['tid']].append((event['ts'], event['ts'] + event['dur']))

  rows, by_thread, backward_by_process = _cpu_stages(annotations)
  for intervals in autograd_ops.values():
    intervals.sort()

  # The step CSV and the host iteration scopes both follow invocation order.
  # If scopes are missing, leave step times blank instead of shifting the rows.
  iterations.sort()
  starts = [start for start, _, _ in iterations] if len(iterations) == len(steps) else []
  step_times = [None] * len(starts)

  attributed = 0
  for correlation, duration_us in kernels:
    launch = launches.get(correlation)
    if launch is None:
      continue
    pid, tid, timestamp = launch
    duration_ms = duration_us / 1000.
    if starts:
      iteration = bisect_right(starts, timestamp) - 1
      if iteration >= 0:
        _, end, owner_pid = iterations[iteration]
        if pid == owner_pid and timestamp < end:
          step_times[iteration] = (step_times[iteration] or 0.) + duration_ms
    thread = pid, tid
    stage = _stage_at(by_thread.get(thread, ()), timestamp)
    if stage is None and pid in backward_by_process:
      # Single-device backward waits for the autograd worker. Attribute its
      # launches only inside a recorded autograd op and a unique caller scope.
      intervals = autograd_ops.get(thread, ())
      index = bisect_right(intervals, (timestamp, float('inf'))) - 1
      if index >= 0 and timestamp < intervals[index][1]:
        candidates = [scope for scope in backward_by_process[pid]
                      if scope.start <= timestamp < scope.end]
        if len(candidates) == 1:
          stage = candidates[0]
    if stage is None:
      continue
    attributed += 1
    stage.row['exclusive_scope_cuda_kernel_ms'] += duration_ms
    while stage is not None:
      stage.row['inclusive_cuda_kernel_ms'] += duration_ms
      stage = stage.parent

  if not kernels:
    for row in rows:
      row['inclusive_cuda_kernel_ms'] = None
      row['exclusive_scope_cuda_kernel_ms'] = None
  for step, duration_ms in zip(steps, step_times):
    step['cuda_kernel_ms'] = duration_ms
  return rows, len(kernels), attributed, origin
