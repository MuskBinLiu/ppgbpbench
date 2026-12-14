# How personal calibration and update runs are built

Start with [canonical_manifest.py](canonical_manifest.py). Its `export` function assigns recorded dates and windows to fitting and evaluation sets. The two runners below use these assignments to answer different questions in the paper.

| Paper question | Script to read next | What happens to the model? |
| --- | --- | --- |
| RQ3 · Calibration scaling (§3.4) | [run_calibration_ft.py](run_calibration_ft.py) | For each person and budget of *k* initial dates, fine-tune a fresh copy of the source checkpoint. Reuse that fit to score the remaining dates and, where eligible, the fixed test set starting on recorded date 22. |
| RQ4 · Continual adaptation (§3.5) | [run_ft_prepost.py](run_ft_prepost.py) | Follow one ResNet fine-tuning trajectory per person. Score the day’s held-out windows before updating, fit using training windows, and score those held-out windows again. For the four-method implementation, see [adaptation methods](../adaptation/methods_004/). |

The study runners need the authorized recordings, manifests, model implementation, and checkpoint. To follow the assignments on synthetic fixtures, start with [test_calibration_protocols.py](test_calibration_protocols.py) for RQ3 and [test_protocols.py](test_protocols.py) for RQ4. [Code directory guide](../README.md)
