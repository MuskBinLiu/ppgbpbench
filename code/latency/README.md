# Measure inference time for the 25 model implementations

The benchmark measures one forward pass on one fixed, synthetic float32 input of shape `[1, 1, 1000]`. In [run_unified_latency.py](run_unified_latency.py), start with `child` for model setup and `run_forward_passes` for the timer. Each model has 50 warm-up calls followed by 200 timed calls. For each timed call, the wall clock starts after CUDA synchronization and stops after the forward pass and a second synchronization. Model loading, input transfer and output checks are outside that interval. The optional CUDA-event measurements use 200 additional calls. [Timing plan](latency_plan.json) · [Section 4.5](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=40) · [Table A7, p. 57](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=57)

## Run the CPU tests

From the repository root, run the following command in an environment with NumPy and CPU PyTorch. Tests create their inputs and files locally in memory or in temporary directories.

```sh
python -m unittest discover -s code/latency -p "test_latency*.py" -v
```

| Stage | What the public tests verify |
| --- | --- |
| Model selection and startup | Check all 25 plan entries, dispatch to the shared registry or the Ring-BP adapter, reject changed snapshot files and invalid single-GPU launch settings, and check how environment metadata is recorded. [Dispatch](test_latency.py) · [Preflight](test_latency_preflight.py) |
| Checkpoint loading and device transfer | Save and reload a tiny CPU model. Check the file hash, epoch, configuration, strict parameter and buffer loading, parameter count and precision. Exercise the worker up to the request to move the model to CUDA and check its failure record if the transfer stops. Detect changes to the checkpoint file or registered model state. [Checkpoint tests](test_latency_checkpoint.py) |
| Forward passes | Regenerate the seeded input, verify the 50/200 call counts, check the order of synchronization and clock reads, and reject incorrectly shaped or nonfinite outputs in each phase. The clocks in this test stay at zero. [Forward tests](test_latency_forwards.py) |
| Results and batch reporting | Summarize the primary and optional event series separately and check the difference between the first and last timed outputs. Read temporary child reports, check comparability across models, and exercise JSON and CSV export. Unreadable reports, wrong model names and unsuccessful child exits must produce a failed batch. [Run summaries](test_latency_checkpoint.py) · [Batch reports](test_latency_reporting.py) |

## What requires the study assets or a GPU

- **Original model identity.** The optional registry test needs the pinned external source to verify its file hash and registrations. Checking a study model's actual configuration, parameter count and saved state also requires its implementation and checkpoint. These checks can run on CPU where the implementation supports it.
- **CUDA execution.** Observing real synchronization, CUDA-event durations and peak GPU memory requires a CUDA-enabled PyTorch installation and a compatible GPU. A tiny model on that hardware can exercise these operations.
- **Paper measurements.** To repeat the Table 4 and Table A7 timings, use the matching study implementations and checkpoints, the fixed input and protocol, and a comparable GPU and software stack. The CPU suite produces no benchmark measurements.
