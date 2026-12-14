# Selecting ResNet personalization settings

Start with [campaign_tools.py](campaign_tools.py). For the paper’s calibration and continual-update experiments, 18 development participants (D18) were used to select settings. A separate set of 68 participants (E68) was held out for evaluation. Table A19 lists the development candidates and selected settings. Table A21 gives the batch-normalization control. [Published paper, Appendix tables](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=67)

In the script, read `ft_grid` to see the fine-tuning candidates, `continual_grid` for the candidates retained for repeated updates, and `select` for the participant-weighted scoring and tie rule. The selection reads the study’s registered participant split and audited development runs. The [synthetic tests](test_public_selection.py) illustrate the selection rules with generated records.

For the update equations and chronological fitting loop, continue to [methods_004](methods_004/README.md). Its [utility modules](utils/README.md) connect the runner to window manifests and external model implementations. [All code directories](../README.md)
