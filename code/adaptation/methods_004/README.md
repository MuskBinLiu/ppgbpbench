# ResNet calibration and continual updates

Start with the `Adaptation` class in [methods.py](methods.py). It implements full fine-tuning, elastic weight consolidation (EWC), learning without forgetting (LwF), and low-rank adaptation (LoRA). Table A25 compares these methods on 68 held-out participants. The directory name retains the study’s experiment identifier. [Personalization methods, Section 3.2.3](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=12) · [Table A25](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=71)

| To understand | Read |
| --- | --- |
| What each update changes | In [methods.py](methods.py), `Adaptation.objective` combines blood pressure prediction error with the EWC or LwF penalty. `LoRALinear` and `LoRAConv1d` show which parameters LoRA trains. |
| How each date is evaluated | In [run_adaptation.py](run_adaptation.py), the calibration branch starts a fresh fit for each budget. The continual branch carries one model forward, scores the day's held-out windows before and after updating, and revisits each update date with the final model. |
| How to check a completed run | [audit_adaptation.py](audit_adaptation.py) checks the saved predictions and fitting records against the window manifest and settings. [campaign_scope.py](campaign_scope.py) and [config_tools.py](config_tools.py) define which development settings may enter the held-out evaluation. |

For a CPU run with generated data, follow the [synthetic continual adaptation example](../../../examples/continual_adaptation/README.md). It imports this directory’s update rules. With CPU PyTorch and NumPy installed, the following command runs the method-level tests from the repository root.

```sh
python -m unittest discover -s code/adaptation/methods_004 -p test_methods_cpu.py -v
```

A study replay needs the corresponding manifest, prepared windows, checkpoint, external model code and configuration. In this layout, pass `--utils-dir code/adaptation/utils` from the repository root to the study runner or auditor. [Selection of settings](../README.md) · [Code directory map](../../README.md)
