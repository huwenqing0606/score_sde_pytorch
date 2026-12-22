"""Generate actual CPU-only diagnostic figures using a tiny model, not DDPM++.

Run from the repository root with python -m profiling.tests.cpu_smoke.
"""
import argparse

import torch

from profiling.plot import render_comparison
from profiling.sample import measure_sample
from profiling.session import ProfileSession
from profiling.tests import smoke_output
from profiling.tests.test_profiling import TinyScore, sampler, training_state, train_steps


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output', help='Keep reports in this directory. Temporary files are cleaned up by default.')
  args = parser.parse_args()
  with smoke_output(args.output) as root:
    run(root)
  if args.output is None:
    print('CPU smoke test passed. Use --output to keep the reports.')
  else:
    print('CPU-only diagnostic reports:', root.resolve())


def run(root):
  torch.set_num_threads(1)
  metadata = dict(batch_size=2, random_weights=True, precision='float32', seed=42,
                  model='TinyScore: one 3x3 convolution; NOT DDPM++',
                  purpose='CPU instrumentation validation only')
  torch.manual_seed(42)
  with ProfileSession(root / 'train', 'train', 'cpu', warmup=2, active=4,
                      metadata=metadata) as session:
    train_steps(training_state(), 6)
  session.write_report()
  paths = []
  for batch, steps in [(2, 8), (2, 12), (4, 8), (4, 12)]:
    torch.manual_seed(42)
    model = TinyScore()
    sample = sampler(steps, batch)
    sample(model)  # unmeasured warmup
    torch.manual_seed(42)
    result, metrics = measure_sample(sample, model, torch.device('cpu'))
    del result
    path = root / 'sample-b{}-n{}'.format(batch, steps)
    with ProfileSession(path, 'sample', 'cpu', warmup=2, active=4,
        metadata=dict(metadata, batch_size=batch, sampling_steps=steps, **metrics)) as session:
      sample(model)
    session.write_report()
    paths.append(path)
  render_comparison(paths, root / 'comparison')


if __name__ == '__main__':
  main()
