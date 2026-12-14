"""Generate independent synthetic pulse windows and a small CPU blood pressure regressor."""

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class Batch:
    """Pulse windows [windows, 1, 128] and paired targets [windows, 2] in SBP, DBP order."""

    x: Tensor
    y: Tensor


@dataclass(frozen=True)
class Day:
    """The update pool and an independently generated evaluation set for one date."""

    fit: Batch
    holdout: Batch


def _windows(count: int, offset: float, drift: float, generator: torch.Generator) -> Batch:
    """Draw complete, independent four-second windows at 32 Hz and their synthetic labels."""
    # Each window gets fresh pulse amplitude, harmonic strength, heart rate and phase.
    # The offset and drift are common to a date's two splits and change the target mapping.
    latent = torch.rand(count, 4, generator=generator)
    amplitude = 0.7 + 0.6 * latent[:, 0:1] + 0.018 * offset
    harmonic = 0.10 + 0.35 * latent[:, 1:2]
    frequency = 0.95 + 0.65 * latent[:, 2:3] + 0.012 * drift
    phase = 2 * math.pi * latent[:, 3:4]
    seconds = torch.arange(128, dtype=torch.float32) / 32.0
    angle = 2 * math.pi * frequency * seconds + phase
    shape = torch.sin(angle) + harmonic * torch.sin(2 * angle - math.pi / 4)
    sensor_noise = 0.035 * torch.randn(count, 128, generator=generator)
    x = (1.5 + amplitude * shape + sensor_noise).unsqueeze(1)

    # These equations define a toy regression task. Offsets and drift can move BP
    # independently of pulse morphology, so updating across dates serves a purpose.
    sbp = 120 + 16 * (amplitude - 1) + 12 * (harmonic - 0.275) + offset + drift
    dbp = 75 + 9 * (amplitude - 1) - 8 * (harmonic - 0.275) + 0.6 * offset + 0.7 * drift
    y = torch.cat((sbp, dbp), dim=1) + 0.55 * torch.randn(count, 2, generator=generator)
    return Batch(x, y)


def make_data(seed: int) -> tuple[Batch, list[list[Day]]]:
    """Return a separate source fit and four synthetic follow-ups in chronological order.

    The first three dates can initialize a personal model. The remaining three or four
    dates are available for sequential updates. List position zero represents date one.
    All generators are private to this function and all arrays stay in memory.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)
    source = _windows(128, 0.0, 0.0, generator)
    people = []
    # Use two visit lengths and different directions of drift. Reusing this exact
    # panel for every method keeps the fitting and scoring data paired across methods.
    templates = ((6, -3.0, 0.8), (7, -1.0, -0.6), (6, 1.0, -0.8), (7, 3.0, 0.6))
    for n_days, offset, slope in templates:
        days = []
        for date in range(1, n_days + 1):
            drift = slope * (date - 2)
            # Both calls draw new windows from the date's distribution. There is no
            # underlying long recording to slice, so windows cannot overlap across splits.
            fit = _windows(12, offset, drift, generator)
            holdout = _windows(16, offset, drift, generator)
            days.append(Day(fit, holdout))
        people.append(days)
    return source, people


class PulseRegressor(nn.Module):
    """Map four features of the observed pulse to systolic and diastolic BP in mmHg."""

    def __init__(self):
        super().__init__()
        # Named child layers let the benchmark attach low-rank adapters to both layers.
        self.encoder = nn.Linear(4, 8)
        self.head = nn.Linear(8, 2)
        self.register_buffer("baseline", torch.tensor([120.0, 75.0]))

    def forward(self, x: Tensor) -> Tensor:
        pulse = x[:, 0, :]
        mean = pulse.mean(dim=1)
        centered = pulse - mean[:, None]
        rms = centered.square().mean(dim=1).sqrt().clamp_min(1e-6)
        skewness = (centered / rms[:, None]).pow(3).mean(dim=1)
        step_rms = pulse.diff(dim=1).square().mean(dim=1).sqrt()
        # Features encode level, amplitude, asymmetry and relative sample-to-sample
        # variation. The constants are fixed in advance. No split statistics or labels enter.
        features = torch.stack((mean - 1.5, rms - 0.7, skewness, step_rms / rms), dim=1)
        return self.baseline + 4.0 * self.head(torch.tanh(self.encoder(features)))


def make_model() -> PulseRegressor:
    """Construct identical starting weights each time and leave the caller's RNG intact."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(8173)
        return PulseRegressor().cpu()
