"""Compare four continual updates on a shared, entirely synthetic stream."""

import argparse
import copy
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from synthetic import Batch, make_data, make_model

# Use the benchmark's update rules. Only the data, backbone and fit schedule
# are specific to this teaching example.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "code/adaptation/methods_004"))
from methods import Adaptation


INITIAL_DAYS = 3
HISTORY_DAYS = 2
EPOCHS_PER_FIT = 5
METHODS = {
    "finetune": {},
    "ewc": {"coefficient": 0.002},
    "lwf": {"coefficient": 0.25},
    "lora": {"rank": 2, "alpha": 2},
}


def loader(batch, seed, shuffle):
    # A separate generator gives every method the same minibatch order for a
    # given person and date, even though the methods use different parameters.
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(batch.x, batch.y), batch_size=16,
                      shuffle=shuffle, generator=generator)


def fit_source(source, seed):
    """Train the shared starting model on a separate synthetic source stream."""
    model = make_model()  # Fixed initial weights. The seed controls window order here.
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0)
    batches = loader(source, seed, shuffle=True)
    for _ in range(30):
        for x, y in batches:
            optimizer.zero_grad(set_to_none=True)
            loss = F.l1_loss(model(x), y)
            loss.backward()
            optimizer.step()
    return model.eval()


def fit_stage(engine, days, seed, stage):
    """Update using only the fitting windows from the supplied dates."""
    batch = Batch(
        torch.cat([day.fit.x for day in days]),
        torch.cat([day.fit.y for day in days]),
    )
    engine.start_fit()  # LwF takes its frozen teacher snapshot before any optimizer step.
    optimizer = engine.optimizer(lr=0.01, weight_decay=0.0)
    batches = loader(batch, seed, shuffle=True)
    for _ in range(EPOCHS_PER_FIT):
        engine.train_epoch(batches, optimizer)

    if engine.method == "ewc":
        # Consolidate the updated parameters on the same fitting windows.
        # The next fit uses this reference. The digest identifies this synthetic
        # fitting pool in the adaptation engine's in-memory record.
        digest = hashlib.sha256(batch.x.contiguous().numpy().tobytes()).hexdigest()
        engine.estimate_reference(loader(batch, seed, shuffle=False), digest, stage)


def predict(model, x):
    model.eval()
    with torch.inference_mode():
        return model(x).detach().cpu().numpy().copy()


def trajectory(source_model, days, method, seed):
    """Follow one person's model across dates and return three sets of held-out predictions."""
    if len(days) < INITIAL_DAYS + 2:
        raise ValueError("At least two update dates are needed to evaluate earlier dates.")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)  # Reproduce the CPU LoRA initialization.
        engine = Adaptation(copy.deepcopy(source_model), method, bn_policy="frozen", **METHODS[method])

    fit_stage(engine, days[:INITIAL_DAYS], seed, "initial")
    path = {"pre": [], "post": [], "final": []}
    for index in range(INITIAL_DAYS, len(days)):
        # Both scores use exactly the same held-out inputs. Only the model
        # changes between calls. No held-out labels are passed into a fit.
        x_test = days[index].holdout.x
        path["pre"].append(predict(engine.model, x_test))
        date = index + 1  # Report dates starting at 1; the slice ends just after today's fit.
        history = days[date - HISTORY_DAYS:date]
        fit_stage(engine, history, seed + date, f"update_{date}")
        path["post"].append(predict(engine.model, x_test))

    # Keep the final state frozen throughout this pass. For the last update
    # date the final and original post-update predictions must coincide.
    path["final"] = [predict(engine.model, day.holdout.x) for day in days[INITIAL_DAYS:]]
    return path


def daily_errors(days, path):
    """One MAE per update date and target (SBP, DBP), in mmHg."""
    references = [day.holdout.y.numpy() for day in days[INITIAL_DAYS:]]
    errors = {}
    for phase in ("pre", "post", "final"):
        if len(path[phase]) != len(references):
            raise ValueError("Expected a prediction batch for every update date.")
        daily = []
        for predictions, reference in zip(path[phase], references):
            if predictions.shape != reference.shape:
                raise ValueError("Predictions and references must cover the same windows and targets.")
            daily.append(np.abs(predictions - reference).mean(axis=0, dtype=np.float64))
        errors[phase] = np.stack(daily)
    return errors


def summarize(people, paths):
    """Average dates within each person first, then give people equal weight."""
    if not people or len(people) != len(paths):
        raise ValueError("Expected one trajectory per person.")
    per_person = []
    for days, path in zip(people, paths):
        errors = daily_errors(days, path)
        pre, post, final = (errors[key] for key in ("pre", "post", "final"))
        if len(pre) < 2:
            raise ValueError("Retention requires at least one date before the last update.")
        # Drop each person's own last date from BOTH sides of the retention
        # comparison. Its zero change would otherwise dilute the earlier-date gap.
        per_person.append({
            "pre": pre.mean(axis=0), "post": post.mean(axis=0),
            "post_minus_pre": (post - pre).mean(axis=0),
            "earlier_post": post[:-1].mean(axis=0), "earlier_final": final[:-1].mean(axis=0),
            "earlier_final_minus_post": (final[:-1] - post[:-1]).mean(axis=0),
        })
    return {key: np.mean([row[key] for row in per_person], axis=0) for key in per_person[0]}


def print_daily(method, people, paths):
    daily = [daily_errors(days, path) for days, path in zip(people, paths)]
    for offset in range(max(len(row["pre"]) for row in daily)):
        observed = [row for row in daily if offset < len(row["pre"])]
        values = [np.mean([row[phase][offset] for row in observed], axis=0)
                  for phase in ("pre", "post", "final")]
        print(f"{method:<10} {INITIAL_DAYS + 1 + offset:>4} {len(observed):>6}  "
              + "  ".join(f"{v[0]:6.2f} {v[1]:6.2f}" for v in values))


def run_example(seed=42, *, by_date=False):
    source, people = make_data(seed)
    source_model = fit_source(source, seed)
    results = {}
    if by_date:
        print("Date-level MAE (mmHg); each pair is SBP, DBP")
        print("Method      Date People      Pre            Post           Final")
    for method in METHODS:
        paths = [trajectory(source_model, days, method, seed + 1000 * (i + 1))
                 for i, days in enumerate(people)]
        results[method] = summarize(people, paths)
        if by_date:
            print_daily(method, people, paths)
    return results


def print_summary(results, title, columns):
    print(f"\n{title} (mmHg); each pair is SBP, DBP")
    print("Method     " + "  ".join(f"{heading:>15}" for heading, _ in columns))
    for method, values in results.items():
        print(f"{method:<11}" + "  ".join(
            f"{values[key][0]:8.2f} {values[key][1]:6.2f}" for _, key in columns))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--by-date", action="store_true", help="also print group MAE on each update date")
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = run_example(args.seed, by_date=args.by_date)
    print_summary(results, "Same-date MAE across all update dates",
                  [("Pre", "pre"), ("Post", "post"), ("Post - Pre", "post_minus_pre")])
    print_summary(results, "Retention MAE on earlier update dates",
                  [("Original post", "earlier_post"), ("Final", "earlier_final"),
                   ("Final - Post", "earlier_final_minus_post")])
