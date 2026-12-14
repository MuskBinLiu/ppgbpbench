# Loading and validating personalization inputs

Start with `subject_arrays` in [manifest_data.py](manifest_data.py). It loads one participant’s prepared windows in manifest order, checks each source file and row against the recorded identity and pressure labels, and returns the waveform and target arrays used by the study’s [adaptation runner](../methods_004/run_adaptation.py).

These helpers support the RQ3 calibration and RQ4 continual-update protocols in Sections 3.4 and 3.5. [validate_manifests.py](validate_manifests.py) checks the declared window and split assignments. [protocol_io.py](protocol_io.py) reads, writes and hashes protocol records. [revision_model_factory.py](revision_model_factory.py) looks up a model builder in a separately obtained implementation tree. To follow the same learning steps with generated inputs, use the [synthetic example](../../../examples/continual_adaptation/README.md). [Code directory map](../../README.md)
