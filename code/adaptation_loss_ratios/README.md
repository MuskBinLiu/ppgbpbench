# Penalty-to-task loss ratios for personalization

Start with `penalty_units` in [loss_ratios.py](loss_ratios.py). It turns epoch logs into the per-fit loss ratios summarized for the development and held-out participants in the paper. [Table A20](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=67) · [Table A26](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=71)

For each completed fit, the analysis divides the sum of the coefficient-weighted penalty by the sum of the L1 blood-pressure task loss. Both sums cover all sample exposures across all executed optimization epochs, including any epochs after the restored validation checkpoint. A zero total task loss gives an undefined ratio. The output gives the number of fits, the number of undefined ratios, and quartiles of the defined fit-level ratios. Calibration budgets, initial continual fitting, and later updates have separate summaries. A participant can contribute several fits.

`penalty_units` and `aggregate_penalties` reproduce the calculation and epoch-log checks used by the benchmark. With Python and NumPy installed, run the following commands from this directory. The first command uses synthetic data. The second expects an authorized run directory containing `run_metadata.json`, `completed_units.json` and `training_losses.jsonl` in the benchmark format.

```sh
python -m unittest -v test_loss_ratios
python loss_ratios.py /path/to/verified/run
```

The command prints method- and stage-level summaries. It reads per-fit records locally and writes no per-fit files. The inputs must come from a separately verified run with the intended participant split, method configuration and fitting-window assignments. The shared code and fixtures contain no cohort records or numerical results from the held-out comparison.
