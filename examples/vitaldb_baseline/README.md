# Train a PPG-only baseline on public VitalDB waveforms

This example starts from surgical monitor waveforms, builds reference systolic and diastolic blood pressure (SBP and DBP), and evaluates a model on patients held out of training and validation. The model is a two-output ridge regression on pulse shape and frequency. This small CPU experiment uses its own subset, reference construction and model. The paper’s 25-model results and its separate four-model retraining experiment use their original protocols.

## Run

Use Python 3.11 in a virtual environment. Run the following commands from the **repository root**.

```sh
python -m pip install numpy==1.26.4 scipy==1.17.1 pandas==2.2.3
python examples/vitaldb_baseline/prepare.py --work-dir ../vitaldb-private-work --participants 36
python examples/vitaldb_baseline/train.py --work-dir ../vitaldb-private-work --seed 42
python -m unittest discover -s examples/vitaldb_baseline -p "test_*.py" -v
```

The first script downloads the public track index and bounded waveform prefixes over HTTPS. Choose a **private work directory outside the checkout**. It holds the download cache, the paired windows, and the local case-to-patient mapping. Keep that directory local. The training script runs offline and prints a group-level report. It also saves the report to `baseline_summary.json` in the work directory.

## From monitor readings to examples

1. Join the official case-to-patient mapping to cases with both `SNUADC/PLETH` and `SNUADC/ART`. A person can have more than one surgical case. Keep the lowest matching case ID per patient and shuffle the eligible patients with seed 2026. Proceed in that order until 36 patients pass the prespecified signal checks.
2. Read up to the first 30 minutes of each track on the shared case clock. At the native 500 Hz rate, each consecutive group of five samples becomes one 100 Hz bin. A missing native sample makes its bin missing. This keeps gaps in place when aligning the two signals. Inspect the first 10 seconds of each minute and discard a window if either channel has missing values or the PPG is flat.
3. Derive labels only from the aligned arterial waveform. Detect pressure peaks at least 0.30 s apart with prominence of at least 12 mmHg. For each complete peak-to-peak interval, take its initial peak and its lowest pressure. The window labels are the median of the peaks and the median of the troughs, in mmHg. The [preparation code](prepare.py) lists the beat count, spacing and pressure range checks. Retain 8–24 valid, nonoverlapping windows per patient, spaced over the passing windows when more than 24 qualify.

## From windows to a held-out score

The seed-42 split operates on unique `subjectid` values. Every window from the same patient goes into the same set. Of the 36 retained patients, 24 train the model, 6 select the ridge penalty, and 6 are reserved for the final evaluation.

The model receives only a 10-second PPG window. Apply a 0.5–8 Hz bandpass and min–max scaling within that window. Extract 13 features describing pulse amplitudes, slopes and frequency content. Fit the feature means, scales, and the two regression outputs using only training patients. Each patient receives equal total weight regardless of window count.

Choose the penalty from 0.01, 0.1, 1 and 10 by the validation patients’ mean of SBP and DBP mean absolute error (MAE). Keep that training fit frozen. On the test set, first average absolute window errors within each patient and then average across patients. Compare with a constant prediction for each target using the training patients’ equally weighted mean reference pressure. See the [training and evaluation code](train.py).

## Verified local run

The [aggregate results in JSON](summary.json) give the split sizes, patient overlap, selected ridge penalty and test errors reported below. Errors are rounded to two decimal places.

The public index contained 3,459 cases from 3,340 patients with both required tracks. Of the first 42 patients examined in the seeded order, six had fewer than eight valid windows in the recording prefix. The resulting 36 patients contributed 684 windows.

| Split | Patients | Cases | Windows |
| --- | ---: | ---: | ---: |
| Training | 24 | 24 | 453 |
| Validation | 6 | 6 | 114 |
| Test | 6 | 6 | 117 |

Every pair of splits had zero patients in common. The validation split selected a ridge penalty of 10. Test error uses the six held-out patients with equal weight per patient.

| Predictor | SBP MAE (mmHg) | DBP MAE (mmHg) |
| --- | ---: | ---: |
| PPG ridge regression | 21.84 | 13.73 |
| Training-mean reference | 23.09 | 14.38 |

The ridge model had lower error on this split. Six test patients, the early-recording time limit, and the requirement for a usable arterial reference restrict generalization. Each target is concurrent with its PPG window. The results characterize this retrospective software example.

The run used Python 3.11.3 and the package versions listed above. Replaying preparation from the local frozen index and cache with network access disabled produced a byte-identical prepared dataset. Subsequent downloads use the provider’s live API and may reflect updates to its data or availability.

## Data source

Data from Hyung-Chul Lee and Chul-Woo Jung, *VitalDB, a high-fidelity multi-parameter vital signs database in surgical patients*. This example uses the public VitalDB track API. It resamples two original waveform channels and derives new window-level labels. The provider distributes the VitalDB dataset under CC BY 4.0. [Dataset and citation](https://physionet.org/content/vitaldb/1.0.0/) · [API and waveform time format](https://vitaldb.net/dataset/?query=api) · [Data terms](https://vitaldb.net/dataset/?query=overview) · [License](https://creativecommons.org/licenses/by/4.0/)
