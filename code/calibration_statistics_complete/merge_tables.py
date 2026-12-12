"""Build both complete matched calibration tables from previously audited aggregate estimates."""
import argparse
import csv
import json
import math
from pathlib import Path
import tempfile

MODELS = (
    "resnet1d", "vit1d", "tsl_itransformer", "tsl_film", "tsl_autoformer",
    "tsl_dlinear", "tsl_frets", "tsl_informer", "tsl_fedformer", "tsl_patchtst",
    "tsl_timemixer", "tsl_timesnet", "mamba2",
)
COUNTS = {1: (86, 122339), 3: (86, 108141), 7: (69, 82547),
          14: (52, 49400), 21: (45, 26224), 30: (16, 8189)}
FIXED = {k: (45, 26224) for k in COUNTS if k <= 21}
PROTOCOLS = {"remaining_dates": COUNTS, "fixed22plus": FIXED}
METHODS = ("finetune", "personal_mean", "frozen_source")
CONTRASTS = ("finetune minus personal_mean", "finetune minus frozen_source",
             "personal_mean minus frozen_source")
MEASURES = ("estimate", "ci_lower", "ci_upper")
REMAINING_HEADER = ("model", "k", "participants", "test_windows", "ft_mmHg",
                    "personal_mean_mmHg", "frozen_source_mmHg", "ft_minus_mean_mmHg",
                    "ci95_lower_mmHg", "ci95_upper_mmHg")


def input_rows(path):
    """Read model-level estimates, normalizing the field names of the original ResNet run."""
    with Path(path).open(encoding="utf-8-sig") as stream:
        data = json.load(stream)
    if isinstance(data, list):
        return data
    if "estimates" in data:
        return data["estimates"]
    # The separately audited ResNet analysis used these original field names.
    normalized = []
    for row in data["summary"] + data["paired_method_differences"]:
        if row["aggregation"] != "equal_participant_window_MAE" or row["units"] != "mmHg" or row["resamples"] != 2000:
            raise ValueError("Unexpected ResNet endpoint or bootstrap setting")
        item = dict(row, model="resnet1d", n_test_windows=row["n_test_unique"])
        if "contrast" in row:
            if row["pairing"] != "same_participant_budget_and_canonical_window_UID_labels":
                raise ValueError("Unpaired ResNet method contrast")
            item["contrast"] = row["contrast"].replace("_minus_", " minus ")
        normalized.append(item)
    return normalized


def index_estimates(rows):
    """Index each estimate by model, protocol, calibration budget, endpoint and method or contrast."""
    cells = {}
    for row in rows:
        model, protocol, k, target = (row[name] for name in ("model", "protocol", "k", "target"))
        if model not in MODELS or k not in PROTOCOLS.get(protocol, {}) or target not in ("SBP", "DBP", "Mean"):
            raise ValueError("Unknown model, protocol, calibration budget or endpoint")
        if (row["n_participants"], row["n_test_windows"]) != PROTOCOLS[protocol][k]:
            raise ValueError("Aggregate participant or test-window count differs")
        is_method = "method" in row
        if is_method == ("contrast" in row):
            raise ValueError("Expected one method or one paired contrast")
        name = row["method"] if is_method else row["contrast"]
        value = tuple(row[field] for field in MEASURES)
        if (name not in (METHODS if is_method else CONTRASTS)
                or not all(math.isfinite(x) for x in value) or value[1] > value[2]
                or (is_method and min(value) < 0)):
            raise ValueError("Invalid method, contrast, estimate or interval")
        key = (model, protocol, k, target, name)
        if key in cells:
            raise ValueError(f"Duplicate aggregate cell {key}")
        cells[key] = value
    # Per model: 11 protocol/budget pairs × 3 endpoints × (3 methods + 3 paired contrasts).
    if len(cells) != len(MODELS) * 198:
        raise ValueError("Incomplete thirteen-model estimate and contrast matrix")
    for (model, protocol, k, target, name), value in cells.items():
        if name == "personal_mean":
            # This baseline uses only a participant's past reference values.
            # Holding the cohort and windows fixed makes it identical across models.
            reference = cells["resnet1d", protocol, k, target, name]
            if any(abs(a - b) > 1e-10 for a, b in zip(value, reference)):
                raise ValueError("Personal-mean estimate or interval differs across models")
        if name in CONTRASTS:
            # Paired point estimates equal the difference of the two means. The
            # interval comes from paired resampling and must be read from its own cell.
            left, right = name.split(" minus ")
            prefix = (model, protocol, k, target)
            delta = cells[prefix + (left,)][0] - cells[prefix + (right,)][0]
            if abs(delta - value[0]) > 1e-10:
                raise ValueError("Paired estimate differs from the difference of method means")
        if protocol == "fixed22plus" and k == 21:
            # Both test sets start at date 22 at this budget. Their random
            # draws use different seeds, so only the point estimates must match.
            if abs(value[0] - cells[model, "remaining_dates", k, target, name][0]) > 1e-10:
                raise ValueError("The two protocols use the same test set at k=21")
    return cells


def direction_counts(cells, protocol, budgets):
    # Count model–budget comparisons for the Mean endpoint (mmHg). Negative
    # fine-tuning minus personal mean favors fine-tuning. A percentile bound
    # exactly at zero belongs to the "includes zero" count.
    rows = [cells[model, protocol, k, "Mean", CONTRASTS[0]] for k in budgets for model in MODELS]
    points, lows, highs = zip(*rows)
    return {
        "comparisons": len(rows),
        "finetune_below_personal_mean": sum(x < 0 for x in points),
        "finetune_above_personal_mean": sum(x > 0 for x in points),
        "point_ties": sum(x == 0 for x in points),
        "interval_above_zero": sum(x > 0 for x in lows),
        "interval_below_zero": sum(x < 0 for x in highs),
        "interval_includes_zero": sum(low <= 0 <= high for low, high in zip(lows, highs)),
        "finetune_below_frozen_source": sum(cells[m, protocol, k, "Mean", CONTRASTS[1]][0] < 0
                                           for k in budgets for m in MODELS),
        "min_difference_mmHg": min(points),
        "max_difference_mmHg": max(points),
    }


def write_tables(cells, output):
    """Write the manuscript's two Mean-MAE tables and a count of comparison directions."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        complete = Path(tmp) / "tables"
        complete.mkdir()
        with (complete / "remaining_dates.csv").open("w", encoding="utf-8", newline="") as stream:
            # Later-date eligibility changes with k. Keep the matching group and
            # window counts next to the estimates for each budget.
            writer = csv.writer(stream)
            writer.writerow(REMAINING_HEADER)
            for model in MODELS:
                for k, counts in COUNTS.items():
                    prefix = (model, "remaining_dates", k, "Mean")
                    writer.writerow((model, k, *counts, *(cells[prefix + (m,)][0] for m in METHODS),
                                     *cells[prefix + (CONTRASTS[0],)]))
        with (complete / "fixed22plus_model_budgets.csv").open("w", encoding="utf-8", newline="") as stream:
            # Every budget in this table is evaluated on the same 45 participants
            # and windows from recorded date 22 onward.
            writer = csv.writer(stream)
            # The fixed-test table shows intervals for each predictor and for
            # fine-tuning versus each baseline, in a stable manuscript order.
            names = METHODS + CONTRASTS[:2]
            columns = [name.replace(" minus ", "_minus_") + "_" + stat + "_mmHg"
                       for name in names for stat in MEASURES]
            writer.writerow(("model", "k", "participants", "test_windows", *columns))
            for model in MODELS:
                for k, counts in FIXED.items():
                    values = [x for name in names for x in cells[model, "fixed22plus", k, "Mean", name]]
                    writer.writerow((model, k, *counts, *values))
        counts = {protocol: {"all": direction_counts(cells, protocol, budgets),
                             "by_k": {k: direction_counts(cells, protocol, (k,)) for k in budgets}}
                  for protocol, budgets in PROTOCOLS.items()}
        (complete / "comparison_counts.json").write_text(json.dumps(counts, indent=2) + "\n", encoding="utf-8")
        complete.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs="+", help="audited aggregate JSON input(s)")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    try:
        cells = index_estimates(row for path in args.summaries for row in input_rows(path))
        write_tables(cells, args.output)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
