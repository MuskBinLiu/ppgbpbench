# Retrain four models on a patient-grouped VitalDB split

Here, `source` means VitalDB, the dataset used to train the models. `v3` identifies the protocol used for this patient-grouped rerun. ResNet1D-8, ViT1D, iTransformer and FiLM each train from scratch with three optimization seeds on the same patient split. The paper reports their systolic and diastolic errors separately. [Tables A13–A14, pp. 62–63](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=62)

1. Start with [identity.py](identity.py). `clinical_mapping` matches a surgical case to a patient, then `partition_patients` assigns that patient and all their cases to one split. The split seed is fixed at 42 for all 12 fits.
2. Follow a window through [materialize_windows.py](materialize_windows.py) and [patient_dataset.py](patient_dataset.py). The first builds indices for each new partition. The second uses those indices to retrieve the original waveform and target tensors. [preflight.py](preflight.py) checks the resulting partitions and data loaders.
3. Read `train` and `score` in [run_seed_job.py](run_seed_job.py). Training selects a checkpoint using validation error. Scoring then loads those weights and evaluates held-out patients. [common.py](common.py) checks the registered configurations and implements the validation-epoch rule. The [statistical analysis](../source_statistics_v3/) combines the completed fits.

Executing the study jobs requires the original prepared windows, manifests, external implementations and a CUDA GPU. For a small example that downloads public waveforms, splits by patient and trains on CPU, follow the [VitalDB baseline](../../examples/vitaldb_baseline/README.md).
