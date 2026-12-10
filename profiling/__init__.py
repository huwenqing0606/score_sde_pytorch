"""CPU and GPU profiling tools for Score SDE."""

import csv
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile


def default_output_dir(prefix, *, timestamp_format='%Y%m%d-%H%M%S-%f'):
  """Return a fresh run path inside the repository's ignored output directory."""
  run_id = datetime.now().strftime(timestamp_format)
  return Path(__file__).resolve().parent / 'outputs' / f'{prefix}-{run_id}'


def check_training_output(directory):
  """Allow an existing training checkpoint and protect earlier profiling data."""
  profiling_files = {'summary.json', 'steps.csv', 'phases.csv', 'stages.csv',
                     'trace.json', 'operators.txt', 'report.html', 'figures'}
  directory = Path(directory)
  if directory.exists() and any(path.name in profiling_files for path in directory.iterdir()):
    raise ValueError(f'Run directory already contains profiling results: {directory}')


def write_csv(path, rows, fields):
  """Replace a profiling CSV only after all rows have been written."""
  path = Path(path)
  temporary = None
  try:
    with NamedTemporaryFile(mode='w', dir=path.parent, prefix=f'.{path.name}.',
                            newline='', encoding='utf-8', delete=False) as file:
      temporary = Path(file.name)
      writer = csv.DictWriter(file, fieldnames=fields)
      writer.writeheader()
      writer.writerows(rows)
    temporary.replace(path)
  finally:
    if temporary is not None:
      temporary.unlink(missing_ok=True)
