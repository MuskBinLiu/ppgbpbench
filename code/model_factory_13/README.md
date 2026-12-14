# Construct the 13 models used in the calibration comparison

Start with `FACTORIES` and `build_model` in [revision_model_factory_v2.py](revision_model_factory_v2.py). The registry maps a configuration key to the function that builds that architecture in the external implementation snapshot. The loader checks the snapshot and, for the iTransformer variant in this comparison, checks that its patch length is 20. [Section 4.3, calibration scaling](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=28)

[revision_model_factory.py](revision_model_factory.py) preserves the import used by training scripts. Constructing a model requires the [recorded implementation snapshot](../../prerequisites/implementation_snapshot_files.json). To reproduce the calibration tables directly from the published group estimates, follow the [matched calibration example](../../examples/matched_calibration/README.md).
