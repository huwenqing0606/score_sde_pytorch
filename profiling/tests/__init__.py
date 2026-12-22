"""Profiling integration tests and smoke tests."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


@contextmanager
def smoke_output(output):
  """Keep smoke-test artifacts only when a destination is supplied."""
  if output is not None:
    yield Path(output)
    return
  with TemporaryDirectory(prefix='score-sde-smoke-') as directory:
    yield Path(directory)
