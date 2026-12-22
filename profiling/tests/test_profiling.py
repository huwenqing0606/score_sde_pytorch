"""CPU integration tests: real loss/sampler code, no datasets or CUDA extensions."""
import ast
import csv
import io
import json
import logging
import os
import pickle
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import torch

import losses
import sampling
import sde_lib
from models.ema import ExponentialMovingAverage
from profiling.sample import load_ema, measure_sample
from profiling.session import (ProfileSession, iteration, pause_step_progress, region,
                               training_done)
from profiling.stages import stage_rows
from profiling.trace import iter_trace_events
from utils import restore_checkpoint, save_checkpoint


def trace_span(category, name, start, duration, tid=1, correlation=None):
  return dict(ph='X', cat=category, name=name, pid=1, tid=tid, ts=start,
              dur=duration, args={'correlation': correlation})


class TinyScore(torch.nn.Module):
  def __init__(self):
    super().__init__()
    self.conv = torch.nn.Conv2d(3, 3, 3, padding=1)

  def forward(self, x, labels):
    return self.conv(x)


def training_state():
  torch.manual_seed(7)
  model = TinyScore()
  return dict(model=model, optimizer=torch.optim.Adam(model.parameters(), lr=1e-4),
              ema=ExponentialMovingAverage(model.parameters(), .99), step=0)


def train_steps(state, count):
  config = SimpleNamespace(optim=SimpleNamespace(lr=1e-4, warmup=2, grad_clip=1.))
  step = losses.get_step_fn(sde_lib.VPSDE(N=5), train=True, continuous=True,
      reduce_mean=True, optimize_fn=losses.optimization_manager(config))
  values = []
  for index in range(count):
    with iteration('train', index):
      with region('T1/test_input'):
        batch = torch.randn(2, 3, 4, 4)
      values.append(step(state, batch).detach().clone())
  return values


def sampler(steps=5, batch=2):
  return sampling.get_pc_sampler(sde_lib.VPSDE(N=steps), (batch, 3, 4, 4),
      sampling.EulerMaruyamaPredictor, sampling.NoneCorrector, lambda x: (x+1)/2,
      snr=.16, n_steps=1, continuous=True, device='cpu')


class ProfilingTests(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    torch.set_num_threads(1)

  def test_checkpoint_resume_and_ema_with_current_and_legacy_learning_rates(self):
    for legacy in (False, True):
      with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as directory:
        original = training_state()
        train_steps(original, 2)
        group = original['optimizer'].param_groups[0]
        self.assertIs(type(group['lr']), float)
        self.assertEqual(group['lr'], 5e-5)
        path = os.path.join(directory, 'checkpoint.pth')
        if legacy:
          # Reproduce the NumPy scalar written by the old warmup schedule.
          group['lr'] = np.float64(group['lr'])
        save_checkpoint(path, original)
        if legacy:
          group['lr'] = float(group['lr'])
        else:
          torch.load(path, map_location='cpu', weights_only=True)

        restored = restore_checkpoint(path, training_state(), 'cpu')
        self.assertEqual(restored['step'], original['step'])
        self.assertIs(type(restored['optimizer'].param_groups[0]['lr']), float)
        for key in ('model', 'optimizer', 'ema'):
          torch.testing.assert_close(restored[key].state_dict(), original[key].state_dict(),
                                     rtol=0, atol=0)
        model = TinyScore()
        self.assertEqual(load_ema(model, path), original['step'])
        for parameter, shadow in zip(model.parameters(), original['ema'].shadow_params):
          torch.testing.assert_close(parameter, shadow, rtol=0, atol=0)

        save_checkpoint(path, restored)
        torch.load(path, map_location='cpu', weights_only=True)
        train_steps(restored, 1)
        self.assertEqual(restored['step'], 3)

  def test_checkpoint_rejects_unrelated_pickle_globals(self):
    with tempfile.TemporaryDirectory() as directory:
      path = os.path.join(directory, 'checkpoint.pth')
      torch.save({'unexpected': SimpleNamespace()}, path)
      with self.assertRaises(pickle.UnpicklingError):
        load_ema(TinyScore(), path)

  def test_training_trace_preserves_loss_weights_optimizer_and_ema(self):
    original = training_state()
    traced = training_state()
    torch.manual_seed(9)
    expected = train_steps(original, 3)
    with tempfile.TemporaryDirectory() as directory:
      torch.manual_seed(9)
      with ProfileSession(directory, 'train', 'cpu', warmup=1, active=2):
        actual = train_steps(traced, 3)
      for a, b in zip(expected, actual):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
      for a, b in zip(original['model'].parameters(), traced['model'].parameters()):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
      for a, b in zip(original['ema'].shadow_params, traced['ema'].shadow_params):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
      for a, b in zip(original['optimizer'].state.values(), traced['optimizer'].state.values()):
        for key in a:
          torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
      summary = json.loads((Path(directory) / 'summary.json').read_text())
      self.assertTrue(summary['complete'])
      self.assertEqual(summary['measured_steps'], 2)
      self.assertFalse((Path(directory) / 'operators.txt').exists())
      trace = (Path(directory) / 'trace.json').read_text()
      self.assertIn('sde/T4/backward', trace)
      self.assertIn('sde/T5/ema', trace)

  def test_operator_table_is_written_after_report(self):
    with tempfile.TemporaryDirectory() as directory:
      output = Path(directory)
      with ProfileSession(output, 'train', 'cpu', warmup=0, active=1, operators=True) as session:
        with iteration('train', 0):
          with region('tiny'):
            torch.ones(1).add_(1)
      self.assertTrue((output / 'summary.json').exists())
      self.assertFalse((output / 'operators.txt').exists())

      def key_averages():
        self.assertTrue((output / 'report.html').exists())
        return Mock(table=Mock(return_value='operator table'))

      with patch.object(session.profiler, 'key_averages', side_effect=key_averages) as summarize:
        session.write_report()
        summarize.assert_called_once_with()
      self.assertEqual((output / 'operators.txt').read_text(), 'operator table')
      self.assertIsNone(session.profiler)

  def test_sampler_window_preserves_output_and_counts_real_calls(self):
    model = TinyScore()
    sample = sampler()
    torch.manual_seed(12)
    with redirect_stdout(io.StringIO()) as baseline_output:
      expected, metrics = measure_sample(sample, model, torch.device('cpu'), progress_steps=5)
    self.assertIn('Sampling baseline 5/5 steps', baseline_output.getvalue())
    self.assertEqual(metrics['actual_model_calls'], 5)
    self.assertEqual(metrics['reported_nfe'], 10)
    with tempfile.TemporaryDirectory() as directory:
      torch.manual_seed(12)
      with redirect_stdout(io.StringIO()) as trace_output:
        with ProfileSession(directory, 'sample', 'cpu', warmup=1, active=2,
                            metadata={'sampling_steps': 5}, progress=True) as session:
          actual, _ = sample(model)
      self.assertIn('sample warmup 1/1 steps', trace_output.getvalue())
      self.assertIn('sample trace 2/2 steps', trace_output.getvalue())
      self.assertIn('Sampling after trace 5/5 steps', trace_output.getvalue())
      torch.testing.assert_close(expected, actual, rtol=0, atol=0)
      self.assertEqual([r['index'] for r in session.steps], [1, 2])
      self.assertEqual(len(session.phases), 4)
      events = json.loads((Path(directory) / 'trace.json').read_text())['traceEvents']
      calls = [e for e in events if e.get('name') == 'sde/model/call']
      self.assertEqual(len(calls), 2)

  def test_baseline_has_no_trace_and_rejects_overwriting(self):
    with tempfile.TemporaryDirectory() as directory:
      with ProfileSession(directory, 'train', 'cpu', mode='baseline', warmup=0, active=1):
        train_steps(training_state(), 1)
      self.assertFalse((Path(directory) / 'trace.json').exists())
      with self.assertRaises(ValueError):
        with ProfileSession(directory, 'train', 'cpu'):
          pass

  def test_caught_step_failure_does_not_count_towards_throughput(self):
    with tempfile.TemporaryDirectory() as directory:
      with ProfileSession(directory, 'train', 'cpu', mode='baseline', warmup=0, active=3,
                          metadata={'batch_size': 4}):
        with iteration('train', 0):
          pass
        with self.assertRaisesRegex(RuntimeError, 'caught'):
          with iteration('train', 1):
            raise RuntimeError('caught')
        with iteration('train', 2):
          pass
        self.assertTrue(training_done())

      with (Path(directory) / 'steps.csv').open(newline='') as file:
        self.assertEqual([row['completed'] for row in csv.DictReader(file)],
                         ['True', 'False', 'True'])
      summary = json.loads((Path(directory) / 'summary.json').read_text())
      self.assertFalse(summary['complete'])
      self.assertEqual(summary['measured_steps'], 2)
      self.assertAlmostEqual(summary['ms_per_iteration'], summary['window_wall_ms'] / 2)
      self.assertAlmostEqual(summary['samples_per_second'], 8 * 1000 / summary['window_wall_ms'])

  def test_caught_sampling_failure_has_no_per_step_averages(self):
    from profiling.plot import render_run
    with tempfile.TemporaryDirectory() as directory:
      with ProfileSession(directory, 'sample', 'cpu', warmup=0, active=1):
        with self.assertRaisesRegex(RuntimeError, 'caught'):
          with iteration('sample', 0), region('loop/predictor'):
            raise RuntimeError('caught')
      summary = json.loads((Path(directory) / 'summary.json').read_text())
      self.assertFalse(summary['complete'])
      self.assertEqual(summary['measured_steps'], 0)
      self.assertIsNone(summary['ms_per_iteration'])
      figures = render_run(directory)
      self.assertIn('steps', figures)
      self.assertNotIn('stages', figures)

  def test_failure_restores_global_session_and_marks_incomplete(self):
    with tempfile.TemporaryDirectory() as root:
      with self.assertRaisesRegex(RuntimeError, 'intentional'):
        with ProfileSession(Path(root) / 'bad', 'train', 'cpu', warmup=0, active=2,
                            metadata={'batch_size': 4}):
          with iteration('train', 0):
            raise RuntimeError('intentional')
      summary = json.loads((Path(root) / 'bad' / 'summary.json').read_text())
      self.assertFalse(summary['complete'])
      self.assertEqual(summary['measured_steps'], 0)
      self.assertIsNone(summary['ms_per_iteration'])
      self.assertIsNone(summary['samples_per_second'])
      with ProfileSession(Path(root) / 'next', 'train', 'cpu', mode='baseline', warmup=0, active=1):
        with iteration('train', 0):
          pass

  def test_scope_aggregation_does_not_double_count_nested_regions(self):
    events = [
        trace_span('user_annotation', 'sde/aux/snapshot', 0, 120),
        trace_span('user_annotation', 'sde/G2/score', 10, 100),
        trace_span('user_annotation', 'sde/model/call', 20, 40),
        trace_span('gpu_user_annotation', 'sde/model/call', 200, 900),
        trace_span('cuda_driver', 'cuLaunchKernel', 30, 2, correlation=1),
        trace_span('cuda_runtime', 'cudaLaunchKernel', 70, 2, correlation=2),
        trace_span('gpu_memcpy', 'Memcpy HtoD', 190, 10, correlation=1),
        trace_span('gpu_memset', 'Memset', 190, 10, correlation=2),
    ]
    missing, captured, attributed, _ = stage_rows(events)
    self.assertEqual((captured, attributed), (0, 0))
    self.assertTrue(all(row['exclusive_scope_cuda_kernel_ms'] is None for row in missing))

    # Kernels may start after the CPU scopes exit and overlap on different streams.
    events += [trace_span('kernel', 'model_kernel', 200, 60, tid=7, correlation=1),
               trace_span('kernel', 'score_kernel', 215, 30, tid=8, correlation=2)]
    rows, captured, attributed, _ = stage_rows(events)
    self.assertEqual((captured, attributed), (2, 2))
    rows = {row['stage']: row for row in rows}
    score = rows['aux/snapshot/G2/score']
    model = rows['aux/snapshot/model/call']
    self.assertEqual(model['calls'], 1)
    self.assertAlmostEqual(score['exclusive_scope_cpu_ms'], .06)
    self.assertAlmostEqual(score['exclusive_scope_cuda_kernel_ms'], .03)
    self.assertAlmostEqual(score['inclusive_cuda_kernel_ms'], .09)
    self.assertAlmostEqual(model['exclusive_scope_cuda_kernel_ms'], .06)
    self.assertAlmostEqual(rows['aux/snapshot']['inclusive_cuda_kernel_ms'], .09)

  def test_backward_kernels_launched_on_autograd_worker(self):
    events = [
        trace_span('user_annotation', 'sde/T4/backward', 10, 100),
        trace_span('cpu_op', 'autograd::engine::evaluate_function: MeanBackward0', 20, 50, tid=2),
        trace_span('cuda_runtime', 'cudaLaunchKernel', 30, 2, tid=2, correlation=1),
        trace_span('cuda_runtime', 'cudaLaunchKernel', 80, 2, tid=2, correlation=2),
        trace_span('kernel', 'grad_kernel', 120, 60, correlation=1),
        trace_span('kernel', 'other_thread_kernel', 200, 100, correlation=2),
        trace_span('kernel', 'unlinked_kernel', 350, 100, correlation=3),
    ]
    rows, captured, attributed, _ = stage_rows(events)
    self.assertEqual((captured, attributed), (3, 1))
    self.assertAlmostEqual(rows[0]['exclusive_scope_cuda_kernel_ms'], .06)

  def test_streamed_trace_reads_across_chunks_and_finds_earliest_iteration(self):
    events = [trace_span('user_annotation', 'iteration/train', 100, 50),
              trace_span('kernel', 'kernel with "quotes", [brackets] and \\', 35, 7,
                         correlation=1),
              trace_span('user_annotation', 'iteration/train', 20, 40)]
    with tempfile.TemporaryDirectory() as directory:
      trace = Path(directory) / 'trace.json'
      trace.write_text(json.dumps({'timestamp': 1.234e+20, 'traceEvents': events,
                                   'metadata': {'duration': 42}}, indent=2), encoding='utf-8')
      with patch('profiling.trace._CHUNK_SIZE', 7):
        self.assertEqual(list(iter_trace_events(trace)), events)
        _, captured, attributed, origin = stage_rows(iter_trace_events(trace))
      self.assertEqual((captured, attributed, origin), (1, 0, 20))

  def test_step_kernel_times_follow_launches_on_the_host(self):
    steps = [{'index': 5, 'cuda_stream_ms': .030}, {'index': 6, 'cuda_stream_ms': .040}]
    events = [trace_span('user_annotation', 'iteration/train', 50, 40),
              trace_span('user_annotation', 'iteration/train', 10, 30),
              trace_span('cuda_runtime', 'cudaLaunchKernel', 22, 1, tid=2, correlation=1),
              trace_span('cuda_runtime', 'cudaLaunchKernel', 60, 1, correlation=2),
              trace_span('cuda_runtime', 'cudaLaunchKernel', 45, 1, correlation=3),
              trace_span('kernel', 'delayed', 62, 8, correlation=1),
              trace_span('kernel', 'second', 71, 12, correlation=2),
              trace_span('kernel', 'outside_step', 90, 40, correlation=3),
              trace_span('gpu_memcpy', 'Memcpy HtoD', 53, 5, correlation=2)]
    stage_rows(iter(events), steps=steps, kind='train')
    self.assertEqual([step['cuda_kernel_ms'] for step in steps], [.008, .012])
    self.assertEqual([step['cuda_stream_ms'] for step in steps], [.030, .040])
    unmatched_steps = [{'index': 5}]
    stage_rows(iter(events), steps=unmatched_steps, kind='train')
    self.assertNotIn('cuda_kernel_ms', unmatched_steps[0])

  def test_fir_disabled_model_import_does_not_compile_cuda_extensions(self):
    import importlib
    with patch('torch.utils.cpp_extension.load', side_effect=AssertionError('unexpected JIT')):
      importlib.import_module('models.ncsnpp')

  def test_short_window_is_reported_incomplete(self):
    with tempfile.TemporaryDirectory() as directory:
      with ProfileSession(directory, 'train', 'cpu', warmup=2, active=3):
        with iteration('train', 0):
          pass
      summary = json.loads((Path(directory) / 'summary.json').read_text())
      self.assertFalse(summary['complete'])
      self.assertEqual(summary['measured_steps'], 0)

  def test_real_training_loop_stops_after_window_and_writes_loss_csv(self):
    # Use the real training loop and loss writer with lightweight I/O fixtures.
    source = (Path(__file__).resolve().parents[2] / 'run_lib.py').read_text(encoding='utf-8')
    functions = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                 and n.name in ('_prepare_loss_csv', '_append_loss', 'train')]
    image = SimpleNamespace(_numpy=lambda: np.zeros((2, 4, 4, 3), np.float32))
    data = [dict(image=image)] * 10
    datasets = SimpleNamespace(get_dataset=lambda *a, **k: (data, data, None),
        get_data_scaler=lambda c: lambda x: x, get_data_inverse_scaler=lambda c: lambda x: x)
    config = SimpleNamespace(device='cpu', data=SimpleNamespace(uniform_dequantization=False),
        model=SimpleNamespace(ema_rate=.99, beta_min=.1, beta_max=20., num_scales=5),
        optim=SimpleNamespace(optimizer='Adam', lr=1e-4, beta1=.9, eps=1e-8,
                              weight_decay=0., warmup=2, grad_clip=1.),
        training=SimpleNamespace(sde='vpsde', batch_size=2, continuous=True, reduce_mean=True,
            likelihood_weighting=False, snapshot_sampling=False, n_iters=100,
            log_freq=50, snapshot_freq_for_preemption=1000, eval_freq=100, snapshot_freq=1000))
    captured = {}
    def restore(path, state, device):
      captured['state'] = state
      state['step'] = initial_step
      return state
    gfile = SimpleNamespace(makedirs=lambda path: Path(path).mkdir(parents=True, exist_ok=True),
        exists=os.path.exists, GFile=lambda path, mode: open(path, mode, newline=''),
        rename=lambda source, target, overwrite: os.replace(source, target), remove=os.remove)
    env = dict(torch=torch, np=np, os=os, csv=csv, uuid4=uuid4, logging=logging,
        losses=losses, sde_lib=sde_lib,
        datasets=datasets, mutils=SimpleNamespace(create_model=lambda c: TinyScore()),
        ExponentialMovingAverage=ExponentialMovingAverage,
        tf=SimpleNamespace(io=SimpleNamespace(gfile=gfile)),
        restore_checkpoint=restore, save_checkpoint=Mock(),
        region=region, iteration=iteration, training_done=training_done,
        pause_step_progress=pause_step_progress)
    exec(compile(ast.Module(body=functions, type_ignores=[]), 'run_lib.py', 'exec'), env)
    for initial_step in (0, 50):
      with self.subTest(initial_step=initial_step), tempfile.TemporaryDirectory() as root:
        workdir = Path(root) / 'work'
        workdir.mkdir()
        (workdir / 'stdout.txt').write_text('terminal log\n')
        loss_path = workdir / 'loss.csv'
        if initial_step:
          loss_path.write_text('step,split,loss\n0,train,1.2\n0,eval,1.3\n50,train,999\n100,eval,2.3\n')
        with ProfileSession(workdir, 'train', 'cpu', mode='baseline', warmup=1, active=2):
          env['train'](config, str(workdir))
        self.assertEqual(captured['state']['step'], initial_step + 3)
        self.assertTrue((workdir / 'summary.json').exists())
        self.assertTrue((workdir / 'steps.csv').exists())
        with loss_path.open(newline='') as file:
          reader = csv.DictReader(file)
          self.assertEqual(reader.fieldnames, ['step', 'split', 'loss'])
          rows = list(reader)
        expected = [('0', 'train'), ('0', 'eval')]
        if initial_step:
          expected.append(('50', 'train'))
          self.assertEqual([row['loss'] for row in rows[:2]], ['1.2', '1.3'])
          self.assertNotEqual(rows[-1]['loss'], '999')
        self.assertEqual([(row['step'], row['split']) for row in rows], expected)
        self.assertFalse((workdir / 'tensorboard').exists())
        env['save_checkpoint'].assert_not_called()

  def test_figures_html_and_comparison_from_real_cpu_measurements(self):
    from profiling.plot import render_run, render_comparison
    from PIL import Image
    with tempfile.TemporaryDirectory() as root:
      paths = []
      for n in [3, 4]:
        path = Path(root) / str(n)
        model = TinyScore()
        sample = sampler(n)
        _, metrics = measure_sample(sample, model, torch.device('cpu'))
        with ProfileSession(path, 'sample', 'cpu', warmup=1, active=2,
            metadata=dict(batch_size=2, sampling_steps=n, random_weights=True, **metrics)):
          sample(model)
        names = render_run(path)
        self.assertIn('stages', names)
        self.assertIn('timeline', names)
        self.assertIn('CPU ONLY', (path / 'report.html').read_text())
        for name in names:
          with Image.open(path / 'figures' / (name + '.png')) as image:
            image.verify()
          self.assertGreater((path / 'figures' / (name + '.pdf')).stat().st_size, 100)
        paths.append(path)
      names = render_comparison(paths, Path(root) / 'compare')
      self.assertIn('batch_stage_heatmap', names)
      self.assertIn('sampling_scaling', names)
      bad = json.loads((paths[1] / 'summary.json').read_text())
      bad['gpu_name'] = 'different GPU'
      (paths[1] / 'summary.json').write_text(json.dumps(bad))
      with self.assertRaises(ValueError):
        render_comparison(paths, Path(root) / 'invalid')


if __name__ == '__main__':
  unittest.main()
