"""Mirror a WSL training run's output to its work directory."""
import fcntl
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def _mirror_stream(stream, path):
  fd = stream.fileno()
  line_buffering = stream.line_buffering
  stream.flush()
  with os.fdopen(os.dup(fd), 'wb', buffering=0) as terminal:
    # Keep draining the pipe after a terminal interrupt or a training process kill.
    with subprocess.Popen(['tee', '-a', '--', str(path)], stdin=subprocess.PIPE,
                          stdout=terminal, start_new_session=True) as recorder:
      os.dup2(recorder.stdin.fileno(), fd)
      recorder.stdin.close()
      try:
        stream.reconfigure(line_buffering=True)
        yield
      finally:
        try:
          stream.reconfigure(line_buffering=line_buffering)
        finally:
          os.dup2(terminal.fileno(), fd)


@contextmanager
def terminal_log(path):
  """Append Python and native stdout/stderr output while keeping both visible."""
  path = Path(path)
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open('a', encoding='utf-8') as log:
    try:
      fcntl.flock(log.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
      raise ValueError(f'A training run is already using {path.parent}') from None
    with _mirror_stream(sys.stdout, path), _mirror_stream(sys.stderr, path):
      yield
