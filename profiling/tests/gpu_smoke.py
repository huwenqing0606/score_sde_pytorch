"""Run the real DDPM++ training loop on GPU with generated TFDS test images.

This validates execution/measurement; it is not a real-data throughput benchmark.
No dataset downloads or checkpoint writes are needed.
"""
import argparse
import logging

import torch
import tensorflow as tf
import tensorflow_datasets as tfds

import run_lib
from configs.vp.cifar10_ddpmpp_continuous import get_config
from profiling.session import ProfileSession
from profiling.tests import smoke_output


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--output', help='Keep reports in this directory. Temporary files are cleaned up by default.')
  parser.add_argument('--batch-size', type=int, default=2)
  parser.add_argument('--mode', choices=['trace', 'baseline'], default='trace')
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                      datefmt='%H:%M:%S')
  with smoke_output(args.output) as root:
    run(root, args.batch_size, args.mode)
  if args.output is None:
    print('GPU training smoke test passed. Use --output to keep the report.')
  else:
    print('GPU training smoke report:', (root / 'report.html').resolve())


def run(root, batch_size, mode):
  torch.set_num_threads(2)
  torch.manual_seed(42)
  tf.random.set_seed(42)
  tf.config.threading.set_inter_op_parallelism_threads(2)
  tf.config.threading.set_intra_op_parallelism_threads(2)
  config = get_config()
  config.device = torch.device('cuda:0')
  config.training.batch_size = config.eval.batch_size = batch_size
  config.training.snapshot_sampling = False
  config.training.n_iters = 100
  metadata = dict(batch_size=batch_size, random_weights=True, seed=42,
      precision='float32', config=config.to_dict(),
      dataset_origin='tfds.testing.mock_data: generated CIFAR-shaped images',
      purpose='Real DDPM++ GPU execution smoke test, not real-data throughput')
  with tfds.testing.mock_data(num_examples=32):
    with ProfileSession(root, 'train', config.device, mode=mode,
                        warmup=1, active=2, metadata=metadata, progress=True) as session:
      run_lib.train(config, str(root))
  session.write_report()


if __name__ == '__main__':
  main()
