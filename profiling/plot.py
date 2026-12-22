"""Render profiling CSV/JSON into PNG/PDF figures and a local HTML report.

Single run: python -m profiling.plot profiling/outputs/run
Comparison: python -m profiling.plot profiling/outputs/run1 profiling/outputs/run2
"""
import argparse
import csv
import html
import json
import logging
from pathlib import Path

import numpy as np

from profiling import default_output_dir, write_csv
from profiling.stages import stage_rows
from profiling.trace import iter_trace_events

try:
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
except ImportError as exc:
  raise ImportError('Install matplotlib to generate figures. It is included in requirements-gpu.txt.') from exc


BLUE, ORANGE = '#2864a5', '#c77622'
_LOG = logging.getLogger(__name__)


def read_rows(path):
  if not path.exists():
    return []
  with path.open(newline='', encoding='utf-8') as f:
    return list(csv.DictReader(f))


def load_summary(directory):
  with (Path(directory) / 'summary.json').open(encoding='utf-8') as f:
    return json.load(f)


def _caption(summary):
  hardware = summary.get('gpu_name') or 'CPU ONLY - no GPU measurement'
  weights = ' | RANDOM WEIGHTS' if summary['metadata'].get('random_weights') else ''
  if (summary.get('mode') == 'trace' and str(summary.get('device', '')).startswith('cuda')
      and summary.get('cuda_kernel_trace_available') is False):
    weights += ' | CUDA kernel trace unavailable'
  return '{} | {} | {}{}'.format(summary['kind'], summary['mode'], hardware, weights)


def _save(fig, directory, name, caption):
  fig.suptitle(caption, fontsize=10)
  fig.tight_layout(rect=(0, .03, 1, .95))
  fig.text(.5, .01, 'CPU and CUDA intervals overlap; do not add them.',
           ha='center', fontsize=8, color='#555555')
  for ext in ('png', 'pdf'):
    fig.savefig(directory / (name + '.' + ext), dpi=160, bbox_inches='tight')
  plt.close(fig)
  return name


def _bars(rows, name_key, keys, titles, directory, name, caption, divisor=1):
  labels = [row[name_key] for row in rows]
  fig, axes = plt.subplots(1, 2, figsize=(13, max(3.8, len(rows) * .27)))
  for ax, key, title, color in zip(axes, keys, titles, (BLUE, ORANGE)):
    values = [float(row.get(key) or 0.) / divisor for row in rows]
    ax.barh(labels, values, color=color)
    if 'cuda' in key and not any(values):
      ax.set_xlim(0, 1)
      ax.text(.5, .5, 'No recorded CUDA timings', ha='center',
              transform=ax.transAxes, bbox=dict(facecolor='white', alpha=.9))
    ax.invert_yaxis()
    ax.set_title(title, fontsize=10)
    ax.set_xlabel('milliseconds')
    ax.grid(axis='x', alpha=.2)
    ax.set_axisbelow(True)
  return _save(fig, directory, name, caption)


def _step_values(rows, key):
  values = [row.get(key) for row in rows]
  return np.array([float(value) if value not in ('', None) else np.nan for value in values])


def _kernel_zoom(values):
  if len(values) < 5:
    return None
  low, high = values.min(), values.max()
  q1, q3 = np.percentile(values, [25, 75])
  spread = q3 - q1
  bottom = max(low, q1 - 3 * spread)
  top = min(high, q3 + 3 * spread)
  padding = max(.001, .05 * (top - bottom))
  if high - low > 2 * (top - bottom + 2 * padding):
    return bottom - padding, top + padding
  return None


def _steps(steps, directory, caption):
  indices = [int(row['index']) for row in steps]
  kernel_ms = _step_values(steps, 'cuda_kernel_ms')
  observed = kernel_ms[np.isfinite(kernel_ms)]
  zoom = _kernel_zoom(observed)
  fig, axes = plt.subplots(3 if zoom is not None else 2, 1,
                          figsize=(10, 8 if zoom is not None else 6), sharex=True)
  axes[0].plot(indices, _step_values(steps, 'cpu_submit_ms'), '.-', color=BLUE)
  axes[0].set_ylabel('CPU elapsed (ms)')
  if observed.size:
    axes[1].plot(indices, kernel_ms, '.-', color=ORANGE)
    axes[1].set_ylabel('CUDA kernel sum (ms)')
    axes[1].ticklabel_format(axis='y', style='plain', useOffset=False)
  else:
    stream_ms = _step_values(steps, 'cuda_stream_ms')
    axes[1].set_ylabel('CUDA stream interval (ms)')
    if np.isfinite(stream_ms).any():
      axes[1].plot(indices, stream_ms, '.-', color=ORANGE)
      axes[1].set_title('Stream interval includes idle gaps', fontsize=9)
    else:
      axes[1].text(.5, .5, 'No per-step CUDA timings',
                   ha='center', transform=axes[1].transAxes)
  if zoom is not None:
    outside = (kernel_ms < zoom[0]) | (kernel_ms > zoom[1])
    axes[2].plot(indices, np.where(outside, np.nan, kernel_ms), '.-', color=ORANGE)
    axes[2].set_ylim(*zoom)
    axes[2].set_ylabel('CUDA kernel detail (ms)')
    axes[2].set_title(f'{outside.sum()} outside the zoom range', fontsize=9)
    axes[2].ticklabel_format(axis='y', style='plain', useOffset=False)
  axes[-1].set_xlabel('Original iteration index; warmup excluded')
  for ax in axes:
    ax.grid(alpha=.2)
  return _save(fig, directory, 'steps', caption)


def _timeline(trace_path, directory, caption, duration_ms=50., origin=None):
  if origin is None:
    # Older reports did not save the origin. Trace events need not be time ordered.
    origin = min((e['ts'] for e in iter_trace_events(trace_path)
                  if e.get('ph') == 'X' and e.get('name', '').startswith('iteration/')),
                 default=None)
  if origin is None:
    return None
  lanes = [[], [], [], []]
  for e in iter_trace_events(trace_path):
    if e.get('ph') != 'X' or 'dur' not in e:
      continue
    name, cat = e.get('name', ''), e.get('cat', '').lower()
    lane = (0 if name.startswith('iteration/') else
            1 if 'synchronize' in name.lower() and 'cuda' in cat else
            2 if 'memcpy' in cat or 'memset' in cat else
            3 if cat == 'kernel' else None)
    if lane is None:
      continue
    start, end = (e['ts'] - origin) / 1000., (e['ts'] + e['dur'] - origin) / 1000.
    if end > 0 and start < duration_ms:
      start, end = max(0., start), min(duration_ms, end)
      lanes[lane].append((start, max(0., end - start)))
  fig, ax = plt.subplots(figsize=(12, 3.5))
  labels = ['CPU iteration scope (includes waits)', 'CPU CUDA synchronization',
            'CUDA copies / memset', 'CUDA kernels']
  for i, (segments, color) in enumerate(zip(lanes, [BLUE, '#a54444', '#339482', ORANGE])):
    if segments:
      ax.broken_barh(segments, (i - .3, .6), facecolors=color)
    else:
      ax.text(duration_ms * .02, i, 'No recorded events', va='center', color='#777777', fontsize=8)
  ax.set_yticks(range(4))
  ax.set_yticklabels(labels)
  ax.invert_yaxis()
  ax.set_xlim(0, duration_ms)
  ax.set_xlabel('milliseconds from first recorded iteration')
  ax.set_title('Timeline excerpt; inspect trace.json for full detail', fontsize=10)
  return _save(fig, directory, 'timeline', caption)


def render_run(directory, timeline_ms=50.):
  directory = Path(directory)
  _LOG.info('Generating profiling figures in %s', (directory / 'figures').resolve())
  summary = load_summary(directory)
  figures = directory / 'figures'
  figures.mkdir(exist_ok=True)
  names, caption = [], _caption(summary)
  stages = read_rows(directory / 'stages.csv')
  if stages and summary['measured_steps']:
    names.append(_bars(stages, 'stage',
        ['exclusive_scope_cpu_ms', 'exclusive_scope_cuda_kernel_ms'],
        ['CPU elapsed / measured iteration (nested named scopes excluded)',
         'Attributed CUDA kernel time / measured iteration (nested scopes excluded)'],
        figures, 'stages', caption, summary['measured_steps']))
  phases = read_rows(directory / 'phases.csv')
  if phases:
    names.append(_bars(phases, 'phase', ['cpu_elapsed_ms', 'cuda_stream_ms'],
        ['Endpoint CPU elapsed', 'Endpoint CUDA stream interval (includes idle)'],
        figures, 'endpoints', caption))
  steps_path = directory / 'steps.csv'
  trace_path = directory / 'trace.json'
  steps = read_rows(steps_path)
  if steps:
    if ('cuda_kernel_ms' not in steps[0] and trace_path.exists()
        and summary.get('cuda_kernel_trace_available')):
      _LOG.info('Recovering per-step kernel times from %s', trace_path.resolve())
      fields = [*steps[0], 'cuda_kernel_ms']
      stage_rows(iter_trace_events(trace_path), steps=steps, kind=summary['kind'])
      write_csv(steps_path, steps, fields)
    names.append(_steps(steps, figures, caption))
  if trace_path.exists():
    name = _timeline(trace_path, figures, caption, timeline_ms, origin=summary.get('trace_origin_us'))
    if name:
      names.append(name)
  metrics = summary['metadata']
  if 'baseline_sample_ms' in metrics:
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(['Full sampler (G1-G4)'], [metrics['baseline_sample_ms']], color=BLUE)
    ax.set_xlabel('Wall time (ms); no profiler; output I/O excluded')
    ax.set_title('Actual model calls: {} | legacy reported NFE: {}'.format(
        metrics['actual_model_calls'], metrics['reported_nfe']), fontsize=10)
    names.append(_save(fig, figures, 'sampling_baseline', caption))
  _report(directory, names, caption, summary)
  return names


def _report(directory, names, title, summary):
  sections = '\n'.join('<figure><img src="figures/{0}.png" alt="{0}">'
      '<figcaption><a href="figures/{0}.pdf">PDF</a></figcaption></figure>'.format(name)
      for name in names)
  trace_link = ('<p>Interactive timeline: load <a href="trace.json">trace.json</a> '
                'in Perfetto / Chrome tracing. Only the selected window is recorded.</p>'
                if (directory / 'trace.json').exists() else '')
  text = '''<!doctype html><meta charset="utf-8"><title>Score-SDE profiling</title>
<style>body{{max-width:1200px;margin:32px auto;padding:0 20px;font:16px sans-serif;
color:#243447}}img{{max-width:100%}}figure{{margin:30px 0}}pre{{white-space:pre-wrap;
background:#f2f5f8;padding:20px}}a{{color:#2864a5}}</style>
<h1>{title}</h1><p>CPU elapsed includes waits. CUDA kernel totals, CUDA stream
intervals and wall time have different meanings. They must not be added together.
Trace figures include instrumentation overhead. Use baseline measurements for throughput.
Missing CUDA data is not evidence of zero GPU work.</p>{trace}{figures}
<h2>Measurement metadata</h2><pre>{summary}</pre>'''.format(
      title=html.escape(title), trace=trace_link, figures=sections,
      summary=html.escape(json.dumps(summary, indent=2, default=str)))
  (directory / 'report.html').write_text(text, encoding='utf-8')
  _LOG.info('Profiling report saved to %s', (directory / 'report.html').resolve())


def render_comparison(directories, output):
  """Batch heatmap and sampling-N curves, with incompatible runs rejected."""
  runs = [(Path(d), load_summary(d)) for d in directories]
  first = runs[0][1]
  identity_keys = ['kind', 'mode', 'device', 'torch_version', 'cuda_version',
                   'gpu_name', 'cudnn_allow_tf32', 'matmul_allow_tf32',
                   'cudnn_benchmark', 'cudnn_deterministic']
  def identity(s):
    config = json.loads(json.dumps(s['metadata'].get('config', {}), default=str))
    for group, key in [('training', 'batch_size'), ('eval', 'batch_size')]:
      config.get(group, {}).pop(key, None)
    return ([s.get(k) for k in identity_keys], config,
            [s['metadata'].get(k) for k in ['checkpoint', 'checkpoint_step',
                                          'random_weights', 'precision', 'seed']])
  if any(not s.get('complete') or identity(s) != identity(first) for _, s in runs):
    raise ValueError('Compare complete runs with identical hardware, mode, config and weights; '
                     'only batch size and sampling N may vary')
  output = Path(output)
  if output.exists() and any(output.iterdir()):
    raise ValueError('Comparison output directory must be empty')
  output.mkdir(parents=True, exist_ok=True)
  _LOG.info('Generating comparison figures for %d runs in %s', len(runs), output.resolve())
  figures = output / 'figures'
  figures.mkdir()
  names = []
  stage_data = [read_rows(d / 'stages.csv') for d, _ in runs]
  if all(stage_data):
    labels = sorted({row['stage'] for rows in stage_data for row in rows})
    run_labels = ['B={} N={} ({})'.format(s['metadata'].get('batch_size'),
                  s['metadata'].get('sampling_steps', '-'), d.name) for d, s in runs]
    fig, axes = plt.subplots(1, 2, figsize=(15, max(4, len(runs) * .5)))
    for ax, key, title in zip(axes,
        ['exclusive_scope_cpu_ms', 'exclusive_scope_cuda_kernel_ms'],
        ['CPU elapsed ms / iteration', 'CUDA kernel ms / iteration']):
      values = []
      for rows, (_, s) in zip(stage_data, runs):
        table = {r['stage']: (float(r[key]) / max(1, s['measured_steps'])
                              if r[key] else np.nan) for r in rows}
        values.append([table.get(label, np.nan) for label in labels])
      if 'cuda' in key and not np.any(np.nan_to_num(values)):
        ax.set_title(title)
        ax.text(.5, .5, 'No recorded CUDA timings', ha='center', transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
        continue
      im = ax.imshow(values, aspect='auto', cmap='YlGnBu')
      ax.set_xticks(range(len(labels)))
      ax.set_xticklabels(labels, rotation=90, fontsize=7)
      ax.set_yticks(range(len(run_labels)))
      ax.set_yticklabels(run_labels, fontsize=8)
      ax.set_title(title)
      fig.colorbar(im, ax=ax)
    names.append(_save(fig, figures, 'batch_stage_heatmap', 'Comparable runs | ' + _caption(first)))
  if first['kind'] == 'sample':
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    batches = sorted({s['metadata']['batch_size'] for _, s in runs})
    for batch in batches:
      group = sorted((s['metadata'] for _, s in runs if s['metadata']['batch_size'] == batch),
                     key=lambda m: m['sampling_steps'])
      x = [m['sampling_steps'] for m in group]
      axes[0].plot(x, [m['baseline_sample_ms'] / 1000. for m in group], '.-', label='B={}'.format(batch))
      gpu = [m for m in group if m.get('baseline_peak_allocated_bytes') is not None]
      if gpu:
        axes[1].plot([m['sampling_steps'] for m in gpu],
                     [m['baseline_peak_allocated_bytes'] / 2**20 for m in gpu],
                     '.-', label='B={}'.format(batch))
    axes[0].set_ylabel('Full baseline sampler wall time (s)')
    axes[1].set_ylabel('Baseline peak allocated CUDA memory (MiB)')
    for ax in axes:
      ax.set_xlabel('Sampling steps N (quality may differ)')
      ax.grid(alpha=.2)
      if ax.lines:
        ax.legend()
      else:
        ax.text(.5, .5, 'No CUDA memory measurements', ha='center', transform=ax.transAxes)
    names.append(_save(fig, figures, 'sampling_scaling', _caption(first)))
  _report(output, names, 'Score-SDE run comparison',
          {'runs': [str(d) for d, _ in runs], 'summaries': [s for _, s in runs]})
  return names


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('runs', nargs='+')
  parser.add_argument('--output', help='Comparison directory. Defaults to a new run under profiling/outputs/')
  parser.add_argument('--timeline-ms', type=float, default=50.)
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                      datefmt='%H:%M:%S')
  if args.timeline_ms <= 0:
    parser.error('timeline-ms must be positive')
  if len(args.runs) == 1 and not args.output:
    render_run(args.runs[0], args.timeline_ms)
  else:
    render_comparison(args.runs, args.output or default_output_dir('comparison'))


if __name__ == '__main__':
  main()
