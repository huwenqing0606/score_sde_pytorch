# CPU and GPU profiling

The examples use continuous VP/DDPM++ on CIFAR-10 with Euler–Maruyama sampling and the corrector disabled. Run the commands from the repository root.

## GPU setup on WSL

Use Python 3.10 and an NVIDIA driver with CUDA 13.0 support accessible from WSL. The [GPU requirements](../requirements-gpu.txt) include the CUDA 13.0 builds of PyTorch and torchvision and the dependencies for generating figures.

```bash
python3.10 -m venv venv-gpu
source venv-gpu/bin/activate
pip install --upgrade pip
pip install -r requirements-gpu.txt
pip check
```

To reuse the environment in a new shell, run `source venv-gpu/bin/activate` from the repository root.

## Quick start

### Profile training

This command uses a batch size of 2, warms up for 5 steps, and traces the next 10. TensorFlow Datasets prepares CIFAR-10 the first time it is needed.

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --mode=train --config=configs/vp/cifar10_ddpmpp_continuous.py --config.training.batch_size=2 --config.training.snapshot_sampling=False --profile=trace
```

Add `--profile_steps=100` for a 100-step trace. The terminal prints the run directory and the path to `report.html`.

### Profile sampling

This example uses random weights to time a complete 20-step sampling run. It then repeats sampling and traces 5 steps of the second run. To use trained weights, replace `--random-weights` with `--checkpoint=/path/to/checkpoint.pth`.

```bash
CUDA_VISIBLE_DEVICES=0 python -m profiling.sample --random-weights --batch-size=2 --steps=20 --warmup=3 --active=5 --warmup-forwards=2
```

## Run directories

Training profiling creates one `profiling/outputs/train-yymmdd-hhmmss/` directory per run. Use `--workdir` to select its location. Sampling and comparison commands use `--output`. Git ignores `profiling/outputs/`.

| Training file or directory | Contents |
| --- | --- |
| `report.html`, `figures/` | HTML report and its PNG and PDF figures |
| `summary.json`, `steps.csv`, `stages.csv` | Run settings and CPU/CUDA timings |
| `trace.json` | Full Chrome trace in trace mode |
| `stdout.txt` | Terminal output, written as the run proceeds |
| `loss.csv` | `step`, `split`, and `loss`, with `train` and `eval` rows at the configured logging and validation intervals |
| `checkpoints/`, `checkpoints-meta/`, `samples/` | Training outputs written according to the configuration |

## Training options

Use `--profile=baseline` to time training with tracing disabled. Match the configuration, batch size, and starting checkpoint when comparing runs.

```bash
CUDA_VISIBLE_DEVICES=0 python main.py --mode=train --config=configs/vp/cifar10_ddpmpp_continuous.py --config.training.batch_size=2 --config.training.snapshot_sampling=False --profile=baseline
```

- `--profile_warmup` and `--profile_steps` set the warmup length and measured window. Training stops at the end of the window. If `n_iters` ends training first, `summary.json` records an incomplete measurement.
- `--noprofile_plots` saves the raw measurements for later plotting. `--noprofile_progress` turns off per-step progress updates.
- Training follows the configured logging, validation, checkpoint, and snapshot schedule. For checkpoint comparisons, copy the same `checkpoint.pth` into `checkpoints-meta/` in each run directory and pass that directory as `--workdir`. When resuming, `loss.csv` keeps rows from before the first resumed step.

Profile one process on one GPU. The `model/call` timing includes the existing DataParallel wrapper. The example uses `model.fir=False`. FIR-enabled configurations require CUDA build tools for their custom resampling extension.

| Trace label | Work measured |
| --- | --- |
| `T1/data_wait`, `T1/framework_bridge`, `T1/h2d`, `T1/preprocess` | Batch wait, framework conversion, transfer to GPU, and batch preprocessing |
| `T1/perturb` | Sample time and noise, evaluate the marginal distribution, and perturb the input |
| `T2/score` | Full score computation, including the model and score conversion below |
| `model/set_mode`, `model/call` | Select training or evaluation mode and call the model |
| `score/time_label`, `score/std`, `score/normalize` | Prepare time labels and convert the model prediction to a score |
| `T3/loss`, `T4/backward` | Loss computation and backpropagation |
| `T5/lr_schedule`, `T5/grad_clip`, `T5/adam`, `T5/ema` | Learning rate scheduling, gradient clipping, and parameter updates |
| `aux/*` | Logging, validation, checkpointing, and periodic sampling |

`T1/data_wait` is the time the training thread spends waiting for the next batch. The trace groups validation and periodic sampling under `aux/`.

## Sampling options

```bash
CUDA_VISIBLE_DEVICES=0 python -m profiling.sample --checkpoint=PATH_TO_CHECKPOINT --steps=100 --output=profiling/outputs/sample-b8-n100
```

Replace `PATH_TO_CHECKPOINT` with the path to a saved `.pth` file. The runner loads its EMA weights and warms up the model. It times one full sampling run with tracing off, then repeats sampling with the same seed and traces `--active` steps after `--warmup` untraced steps. A forward hook counts model calls in the baseline.

The terminal shows progress through the baseline, trace warmup, measurement window, and remaining sampling steps. Step progress follows the host thread. The elapsed baseline time is reported after CUDA synchronization. Use `--no-progress` to disable step progress.

- `--steps` changes the number of integration steps. The model retains its configured `num_scales` and checkpoint buffers.
- `--mode=baseline` times the full sampler with tracing disabled.
- `--save-samples` saves floating-point outputs to `samples.npy`. The baseline times sampling before output transfers and file writes.
- `--random-weights` runs a smoke test with random weights. The report labels these runs.
- `--no-plots` saves raw measurements for later plotting.
- `--device` defaults to `cuda:0`. Use `--device=cpu` to run the full sampler on CPU.

| Trace label | Work measured |
| --- | --- |
| `G1/prior_cpu`, `G1/h2d`, `G1/time_grid` | Generate initial noise, transfer it to the device, and construct the time grid |
| `loop/*` | Prepare time labels and set up predictor and corrector calls |
| `G2/score` | Score computation inside the reverse SDE, including the model call and score conversion |
| `G3/forward_coefficients`, `G3/reverse_drift`, `G3/rng`, `G3/state_update` | Evaluate SDE coefficients and reverse drift, sample noise, and update the state |
| `G4/postprocess` | Final state selection and inverse scaling |
| `output/d2h`, `output/save` | Transfer and write samples when saving is enabled |

`phases.csv` records sampling initialization, postprocessing, and output separately from the short trace window. With the corrector disabled, the model runs once per integration step. The summary stores the counted calls as `actual_model_calls` and the sampler's legacy `N * (n_steps + 1)` value as `reported_nfe`.

## Reports and plots

Open `report.html` in the run directory. Figures are available as PNG and PDF files under `figures/`.

In a measurement window, `steps.csv` keeps every attempted step. A failed step has `completed=False` and makes the run incomplete. In `summary.json`, `measured_steps` counts successful steps. Average time per step and training throughput use that count and the full elapsed time, including time spent on failed attempts. Both metrics are `null` if no step completed.

- `stages` shows elapsed CPU time and attributed CUDA kernel time in separate panels.
- `steps` shows per-step host elapsed time and the sum of actual CUDA kernel durations. A detail panel zooms in when large spikes obscure smaller fluctuations. `steps.csv` retains both `cuda_kernel_ms` and `cuda_stream_ms`. Replotting a saved CUDA trace can fill in `cuda_kernel_ms` for older runs.
- `timeline` shows the first 50 ms of captured CPU and CUDA activity by default.
- `endpoints` shows sampling initialization and output timings.
- `sampling_baseline` shows full sampler latency and both model-call counts.

Load `trace.json` in Perfetto or Chrome tracing to inspect the full capture. CUDA activities require CUPTI. If kernel collection is unavailable, `summary.json` reports `cuda_kernel_trace_available=false` and the kernel timing fields stay blank.

To also save `operators.txt` in trace mode, use `--profile_operators` for training or `--operators` for sampling. PyTorch builds the operator table after saving the other profiling outputs and any requested figures and HTML report. The operator table can use significant host memory on long traces.

To regenerate a report from recorded files, substitute the run directory in this command. The command writes the report back to the same directory.

```bash
python -m profiling.plot profiling/outputs/train-YYMMDD-HHMMSS
```

Pass two or more run directories to `profiling.plot` to compare them. Comparison mode produces stage heatmaps and plots sampler time and peak allocated memory against the number of steps, grouped by batch size. Use completed runs with matching hardware, profiling mode, configuration, and weights. Changing the number of integration steps can also change sample quality.

## How to interpret timings

1. CPU elapsed time includes blocking waits. CPU work and GPU execution can overlap, so adding elapsed CPU and GPU times can double-count part of the run.
2. CUDA event intervals can include idle gaps. The GPU panels sum the durations of CUDA kernel events and assign them by the CPU launch location and time. Copies, memory sets, and GPU annotations are excluded. Kernels can execute concurrently on different streams, so their summed durations can exceed the time covered by those kernels on the timeline. `summary.json` records the captured and attributed kernel counts so you can check for kernels outside the stage totals.
3. Exclusive stage timings exclude nested named stages. For example, exclusive `G2/score` time excludes the separately reported `model/call` stage. The training breakdown includes kernels launched by the autograd worker during the recorded backward stage.
4. Measurement synchronizes CUDA at the window boundaries. Profiler startup, CUDA events, and progress output can affect timings. Use baseline mode with progress disabled for throughput comparisons.
5. The full sampling baseline covers G1–G4. Checkpoint loading, model warmup, and sample saving take place outside the timed region.
6. Peak CUDA memory reports the PyTorch allocator's figures. Measuring DRAM bandwidth requires a hardware profiler. The summary records the TF32 and cuDNN settings used for the run.

## Tests and smoke runs

The smoke test commands use system temporary directories and clean them up when they exit. To inspect a smoke-test report afterward, pass `--output` with a directory where you want to keep it. When using the regular training or sampling commands to validate a code change, point their output arguments at a temporary location.

```bash
python -m unittest profiling.tests.test_profiling -v
CUDA_VISIBLE_DEVICES= python -m profiling.tests.cpu_smoke
```

The tests exercise the training loss and sampler with a single-convolution model. They compare results with profiling enabled and disabled and check trace windows, model-call counts, error cleanup, and nested timing. The CPU example generates reports and comparison figures labeled with the device and weight source.

```bash
CUDA_VISIBLE_DEVICES=0 python -m profiling.tests.gpu_smoke
```

The GPU training smoke test runs the full DDPM++ training pipeline on CIFAR-shaped images generated by TFDS. It warms up for one step and measures two steps. Use the real CIFAR-10 training command to measure dataset throughput. The [sampling quick start](#profile-sampling) runs the full model with random weights and keeps a report.

