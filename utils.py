import logging
import os

import numpy as np
import torch


def load_checkpoint(path, map_location):
  """Read model and training state, including legacy NumPy float64 learning rates."""
  if not hasattr(torch.serialization, 'safe_globals'):
    # Keep the original loader on older PyTorch releases.
    return torch.load(path, map_location=map_location)

  # The old warmup schedule stored np.float64 in Adam's parameter groups.
  legacy_types = [np.core.multiarray.scalar, np.dtype, type(np.dtype(np.float64))]
  with torch.serialization.safe_globals(legacy_types):
    return torch.load(path, map_location=map_location, weights_only=True)


def restore_checkpoint(ckpt_dir, state, device):
  import tensorflow as tf

  if not tf.io.gfile.exists(ckpt_dir):
    tf.io.gfile.makedirs(os.path.dirname(ckpt_dir))
    logging.warning(f"No checkpoint found at {ckpt_dir}. "
                    f"Returned the same state as input")
    return state
  else:
    loaded_state = load_checkpoint(ckpt_dir, map_location=device)
    for group in loaded_state['optimizer']['param_groups']:
      if isinstance(group['lr'], np.floating):
        group['lr'] = float(group['lr'])
    state['optimizer'].load_state_dict(loaded_state['optimizer'])
    state['model'].load_state_dict(loaded_state['model'], strict=False)
    state['ema'].load_state_dict(loaded_state['ema'])
    state['step'] = loaded_state['step']
    return state


def save_checkpoint(ckpt_dir, state):
  saved_state = {
    'optimizer': state['optimizer'].state_dict(),
    'model': state['model'].state_dict(),
    'ema': state['ema'].state_dict(),
    'step': state['step']
  }
  torch.save(saved_state, ckpt_dir)
