# coding=utf-8
# Copyright 2020 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Training and evaluation"""

from absl import app
from absl import flags
from ml_collections.config_flags import config_flags
import logging
import os
from contextlib import nullcontext
from profiling import check_training_output, default_output_dir

FLAGS = flags.FLAGS

config_flags.DEFINE_config_file(
  "config", None, "Training configuration.", lock_config=True)
flags.DEFINE_string("workdir", None,
                    "Training run directory. Profiling defaults to profiling/outputs/train-yymmdd-hhmmss.")
flags.DEFINE_enum("mode", None, ["train", "eval"], "Running mode: train or eval")
flags.DEFINE_string("eval_folder", "eval",
                    "The folder name for storing evaluation results")
flags.DEFINE_enum("profile", "off", ["off", "baseline", "trace"],
                  "Bounded training measurement; off preserves normal training.")
flags.DEFINE_integer("profile_warmup", 5, "Unmeasured training warmup steps.")
flags.DEFINE_integer("profile_steps", 10, "Measured training steps, then stop.")
flags.DEFINE_bool("profile_plots", True, "Generate PNG/PDF profiling figures.")
flags.DEFINE_bool("profile_operators", False, "Save the optional PyTorch operator table in trace mode.")
flags.DEFINE_bool("profile_progress", True, "Show training progress during profiling.")
flags.mark_flags_as_required(["config", "mode"])


def _training_output():
  if FLAGS.workdir:
    check_training_output(FLAGS.workdir)
    return FLAGS.workdir
  directory = default_output_dir('train', timestamp_format='%y%m%d-%H%M%S')
  directory.mkdir(parents=True)
  return str(directory)


def _train(workdir):
  logger = logging.getLogger()
  logger.setLevel(logging.INFO)
  logger.info('Loading training modules. Work directory: %s', workdir)
  import run_lib

  session = None
  if FLAGS.profile != 'off':
    from profiling.session import ProfileSession
    session = ProfileSession(workdir, 'train', FLAGS.config.device,
        mode=FLAGS.profile, warmup=FLAGS.profile_warmup, active=FLAGS.profile_steps,
        progress=FLAGS.profile_progress, operators=FLAGS.profile_operators,
        metadata=dict(batch_size=FLAGS.config.training.batch_size,
                      config=FLAGS.config.to_dict(), workdir=workdir))
  with session or nullcontext():
    run_lib.train(FLAGS.config, workdir)
  if session is not None:
    session.write_report(plots=FLAGS.profile_plots)


def main(argv):
  if FLAGS.profile != "off" and FLAGS.mode != "train":
    raise ValueError("Use python -m profiling.sample for sampling")
  if FLAGS.profile == 'off' and not FLAGS.workdir:
    raise app.UsageError('--workdir is required when profiling is off')
  if FLAGS.mode == "train":
    workdir = _training_output() if FLAGS.profile != 'off' else FLAGS.workdir
    log_path = os.path.join(workdir, 'stdout.txt')
    if FLAGS.profile != 'off':
      from profiling.terminal_log import terminal_log
      with terminal_log(log_path):
        try:
          _train(workdir)
        except (Exception, KeyboardInterrupt) as error:
          logging.exception('Training profiling interrupted')
          raise SystemExit(130 if isinstance(error, KeyboardInterrupt) else 1) from None
    else:
      import tensorflow as tf
      tf.io.gfile.makedirs(workdir)
      with open(log_path, 'w', encoding='utf-8') as log:
        handler = logging.StreamHandler(log)
        logger = logging.getLogger()
        handler.setFormatter(logging.Formatter('%(levelname)s - %(filename)s - %(asctime)s - %(message)s'))
        logger.addHandler(handler)
        try:
          _train(workdir)
        finally:
          logger.removeHandler(handler)
  elif FLAGS.mode == "eval":
    # Run the evaluation pipeline
    import run_lib
    run_lib.evaluate(FLAGS.config, FLAGS.workdir, FLAGS.eval_folder)
  else:
    raise ValueError(f"Mode {FLAGS.mode} not recognized.")


if __name__ == "__main__":
  app.run(main)
