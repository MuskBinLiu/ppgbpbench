# Pre-update error on consecutive recorded dates

Start with [analyze_next_day.py](analyze_next_day.py). This sensitivity analysis for RQ4 keeps an update date if its prepared calendar date is exactly one day after the previous recorded date. It uses saved **pre-update** predictions to compare ResNet fine-tuning with the historical training mean and the latest labelled date’s mean on the same held-out windows. [Results, Section 4.4.1](https://www.mdpi.com/1424-8220/26/24/7848/pdf#page=37)

Follow the script from top to bottom. It selects dates from metadata, checks that predictions preceded the current update, and recomputes pressure errors before bootstrapping participants. The calendar dates come from prepared timestamps. The comparison measures retrospective error on those selected windows.

The script executes at module load, reads the study’s archived manifest, events and predictions using its expected directory layout, and writes a result beside the script. Read it as source in the public checkout. For a runnable example of pre- and post-update scoring, see the [synthetic continual adaptation example](../../examples/continual_adaptation/README.md). [Code directory map](../README.md)
