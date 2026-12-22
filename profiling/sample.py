"""Profile the note's VP/DDPM++ Euler-Maruyama sampler using existing code.

Example: python -m profiling.sample --checkpoint work/checkpoints/checkpoint_1.pth --batch-size 8 --steps 100
"""
import argparse
import importlib.util
import json
import logging
import random
import time
from pathlib import Path

import numpy as np
import torch

from profiling import default_output_dir
from profiling.session import ProfileSession, TerminalProgress, phase, synchronize
from utils import load_checkpoint


_LOG = logging.getLogger(__name__)


def load_config(filename):
  spec = importlib.util.spec_from_file_location("profiling_config", filename)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module.get_config()


def load_ema(model, checkpoint):
  # Load optimizer data on CPU only and discard it; no optimizer is constructed.
  state = load_checkpoint(checkpoint, map_location="cpu")
  model.load_state_dict(state['model'], strict=True)
  parameters = [p for p in model.parameters() if p.requires_grad]
  shadows = state['ema']['shadow_params']
  if len(parameters) != len(shadows):
    raise ValueError("EMA parameter count does not match model")
  with torch.no_grad():
    for parameter, shadow in zip(parameters, shadows):
      if parameter.shape != shadow.shape:
        raise ValueError("EMA parameter shape does not match model")
      parameter.copy_(shadow)
  return state.get('step')


def measure_sample(sampler, model, device, progress_steps=None):
  """Measure a sampler with a hook for model-call counting and optional progress."""
  calls = [0]
  progress = TerminalProgress(progress_steps is not None)
  def count(module, inputs):
    calls[0] += 1
    if progress_steps is not None:
      progress.update('Sampling baseline', calls[0] - 1, progress_steps)
  hook = model.register_forward_pre_hook(count)
  try:
    synchronize(device)
    if device.type == 'cuda':
      torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    samples, reported = sampler(model)
    synchronize(device)
    elapsed_ms = (time.perf_counter() - start) * 1000.
    peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
    reserved = torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None
    if progress_steps is not None and calls[0] == progress_steps:
      progress.update('Sampling baseline', calls[0], progress_steps)
  finally:
    progress.close()
    hook.remove()
  return samples, dict(baseline_sample_ms=elapsed_ms, actual_model_calls=calls[0],
      reported_nfe=reported, baseline_peak_allocated_bytes=peak,
      baseline_peak_reserved_bytes=reserved, call_count_hook=True)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--config', default='configs/vp/cifar10_ddpmpp_continuous.py')
  weights = parser.add_mutually_exclusive_group(required=True)
  weights.add_argument('--checkpoint')
  weights.add_argument('--random-weights', action='store_true',
                       help='Explicit performance smoke test; no sample quality claims')
  parser.add_argument('--output', help='Defaults to a new run under profiling/outputs/')
  parser.add_argument('--batch-size', type=int, default=8)
  parser.add_argument('--steps', type=int, default=100)
  parser.add_argument('--device', default='cuda:0')
  parser.add_argument('--mode', choices=['baseline', 'trace'], default='trace')
  parser.add_argument('--warmup', type=int, default=5, help='Loop steps before trace window')
  parser.add_argument('--active', type=int, default=10, help='Number of loop steps in trace')
  parser.add_argument('--warmup-forwards', type=int, default=3)
  parser.add_argument('--seed', type=int, default=42)
  parser.add_argument('--save-samples', action='store_true', help='Save output as samples.npy')
  parser.add_argument('--no-plots', action='store_true')
  parser.add_argument('--operators', action='store_true',
                      help='Save the optional PyTorch operator table in trace mode')
  parser.add_argument('--no-progress', action='store_true', help='Disable terminal progress bars')
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                      datefmt='%H:%M:%S')
  if args.batch_size < 1 or args.steps < 1 or args.warmup_forwards < 0:
    parser.error('batch-size/steps must be positive; warmup-forwards must be nonnegative')
  if args.warmup < 0 or args.active < 1:
    parser.error('warmup >= 0 and active >= 1 are required')
  if args.mode == 'trace' and args.warmup + args.active > args.steps:
    parser.error('steps must cover warmup + active')
  output = Path(args.output) if args.output is not None else default_output_dir('sample')
  if output.exists() and any(output.iterdir()):
    parser.error('output directory must be empty')
  _LOG.info('Sampling profiling (%s), batch size %d, %d steps on %s. Output directory: %s',
            args.mode, args.batch_size, args.steps, args.device, output.resolve())
  _LOG.info('Loading configuration from %s', args.config)
  config = load_config(args.config)
  if (config.training.sde.lower() != 'vpsde' or not config.training.continuous or
      config.sampling.method.lower() != 'pc' or
      config.sampling.predictor.lower() != 'euler_maruyama' or
      config.sampling.corrector.lower() != 'none' or config.sampling.probability_flow):
    parser.error('This runner targets continuous VP + EM + no corrector, as in the note')
  device = torch.device(args.device)
  if device.type == 'cuda' and torch.cuda.device_count() > 1:
    parser.error('Expose one GPU with CUDA_VISIBLE_DEVICES')
  # Fail before loading the network if the installed CUDA build cannot execute.
  torch.ones(1, device=device).add_(1)
  synchronize(device)
  config.device = device
  # Keep model buffers/checkpoint shapes and positional time indices unchanged.
  # Only the SDE below receives the requested integration step count.
  random.seed(args.seed)
  np.random.seed(args.seed)
  torch.manual_seed(args.seed)

  # Lazy import: --help and plotting do not require CUDA extension compilation.
  _LOG.info('Initializing sampling model on %s', device)
  from models import ncsnpp  # registers the note's model
  from models import utils as mutils
  import sampling
  import sde_lib
  model = mutils.create_model(config)
  if args.checkpoint:
    _LOG.info('Loading EMA weights from %s', args.checkpoint)
    checkpoint_step = load_ema(model, args.checkpoint)
  else:
    _LOG.info('Using randomly initialized weights')
    checkpoint_step = None
  model.eval()
  sde = sde_lib.VPSDE(config.model.beta_min, config.model.beta_max, N=args.steps)
  shape = (args.batch_size, config.data.num_channels,
           config.data.image_size, config.data.image_size)
  inverse_scaler = (lambda x: (x + 1.) / 2.) if config.data.centered else (lambda x: x)
  sampler = sampling.get_sampling_fn(config, sde, shape, inverse_scaler, eps=1e-3)
  if args.warmup_forwards:
    _LOG.info('Warming up the model with %d forward passes', args.warmup_forwards)
  with torch.no_grad():
    dummy = torch.randn(shape, device=device)
    labels = torch.full((args.batch_size,), 500., device=device)
    for _ in range(args.warmup_forwards):
      model(dummy, labels)
    del dummy, labels

  # Always obtain a complete unprofiled sampling baseline before tracing.
  _LOG.info('Running full sampling baseline (%d steps)', args.steps)
  torch.manual_seed(args.seed)
  samples, metrics = measure_sample(sampler, model, device,
                                    progress_steps=None if args.no_progress else args.steps)
  del samples  # avoid retaining an extra output tensor during the trace pass
  if metrics['actual_model_calls'] != args.steps:
    raise RuntimeError('EM/no-corrector model-call count is not N')
  _LOG.info('Sampling baseline finished in %.3f s (%d model calls)',
            metrics['baseline_sample_ms'] / 1000., metrics['actual_model_calls'])
  metadata = dict(batch_size=args.batch_size, sampling_steps=args.steps,
      checkpoint=args.checkpoint, checkpoint_step=checkpoint_step,
      random_weights=args.random_weights, seed=args.seed, config=config.to_dict(),
      precision='float32', baseline_step_progress_enabled=not args.no_progress, **metrics)

  session = None
  if args.mode == 'trace':
    torch.manual_seed(args.seed)
    with ProfileSession(output, 'sample', device, warmup=args.warmup,
                        active=args.active, metadata=metadata, progress=not args.no_progress,
                        operators=args.operators) as session:
      samples, _ = sampler(model)
      if args.save_samples:
        _LOG.info('Saving samples to %s', (output / 'samples.npy').resolve())
        with phase('output/d2h'):
          images = samples.detach().cpu().numpy()
        with phase('output/save'):
          np.save(output / 'samples.npy', images)
  else:
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(schema_version=1, kind='sample', mode='baseline', device=str(device),
        torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        measured_steps=0, window_wall_ms=None, complete=True, metadata=metadata,
        timing_notes=['Full-sampler baseline includes G1-G4, excludes output I/O.',
                      'With terminal progress enabled, the baseline includes display overhead.',
                      'A lightweight top-level hook counts batch model calls.'])
    (output / 'summary.json').write_text(json.dumps(summary, indent=2, default=str))
    _LOG.info('Profiling summary saved to %s', (output / 'summary.json').resolve())
    if args.save_samples:
      # Separate untimed generation, so baseline latency excludes saving.
      _LOG.info('Generating another batch to save to %s', (output / 'samples.npy').resolve())
      torch.manual_seed(args.seed)
      samples, _ = sampler(model)
      np.save(output / 'samples.npy', samples.detach().cpu().numpy())
  if session is not None:
    session.write_report(plots=not args.no_plots)
  elif not args.no_plots:
    from profiling.plot import render_run
    render_run(output)
  print(json.dumps(metrics, indent=2))
  print('Artifacts:', output.resolve())


if __name__ == '__main__':
  main()
