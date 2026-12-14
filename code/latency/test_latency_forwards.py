"""CPU tests for input identity and measurement order. No benchmark is timed."""
import hashlib
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

import run_unified_latency as runner


class ForwardTrace:
    """Run real CPU tensor operations and record the host's requests to CUDA."""

    def __init__(self, invalid_at=None, invalid_output=None):
        self.calls = []
        self.count = 0
        self.events = []
        self.invalid_at = invalid_at
        self.invalid_output = invalid_output
        self.input = torch.ones(1, 1, 1000)

    def mark(self, operation):
        self.calls.append(operation)
        return 0  # Neither the wall clock nor the event clock advances.

    def event(self, *, enable_timing):
        if not enable_timing:
            raise AssertionError('The supplemental pass requires timing-enabled events')
        index = len(self.events)
        name = 'start event' if index % 2 == 0 else 'end event'

        def elapsed_time(other):
            if index % 2 or other is not self.events[index + 1]:
                raise AssertionError('Each start event must be matched to its own end event')
            return self.mark('event elapsed')

        event = SimpleNamespace(record=lambda: self.mark(name), elapsed_time=elapsed_time)
        self.events.append(event)
        return event

    def forward(self, value):
        if value is not self.input or torch.is_grad_enabled():
            raise AssertionError('Every forward must reuse the prepared input without gradients')
        self.mark('forward')
        self.count += 1
        if self.count == self.invalid_at:
            return self.invalid_output
        return torch.tensor([[float(self.count), 0.0]])

    def run(self, *, events):
        def isfinite(value):
            self.mark('check output')
            return torch.isfinite(value)

        cuda = SimpleNamespace(
            synchronize=lambda: self.mark('sync'),
            reset_peak_memory_stats=lambda device: self.mark('reset memory'),
            max_memory_allocated=lambda device: self.mark('read allocated'),
            max_memory_reserved=lambda device: self.mark('read reserved'),
            Event=self.event,
        )
        host = SimpleNamespace(no_grad=torch.no_grad, cuda=cuda, isfinite=isfinite)
        clock = SimpleNamespace(perf_counter_ns=lambda: self.mark('clock'))
        with patch.object(runner, 'time', clock):
            return runner.run_forward_passes(host, self.forward, self.input, include_cuda_events=events)


@unittest.skipIf(torch is None, 'CPU PyTorch required for tensor protocol tests')
class ForwardProtocolTests(unittest.TestCase):
    def test_fixed_input_bytes_are_independent_of_the_global_generator(self):
        original_rng = torch.get_rng_state()
        seed = runner.read_json(runner.HERE / 'latency_plan.json')['protocol']['input_seed']
        first, digest = runner.make_cpu_input(torch, seed)
        repeated, repeated_digest = runner.make_cpu_input(torch, seed)
        _, different_digest = runner.make_cpu_input(torch, seed + 1)
        self.assertEqual(first.device.type, 'cpu')
        self.assertEqual(first.dtype, torch.float32)
        self.assertEqual(tuple(first.shape), (1, 1, 1000))
        self.assertTrue(torch.equal(first, repeated))
        self.assertEqual(digest, hashlib.sha256(first.numpy().tobytes()).hexdigest())
        self.assertEqual(digest, repeated_digest)
        self.assertNotEqual(digest, different_digest)
        self.assertTrue(torch.equal(torch.get_rng_state(), original_rng))

    def test_warmup_primary_and_optional_events_have_separate_boundaries(self):
        for events in (False, True):
            with self.subTest(events=events):
                trace = ForwardTrace()
                primary, supplemental, _, first, last = trace.run(events=events)
                # No clock reads during warm-up. The primary clock closes only
                # after synchronization and before output validation or copying.
                expected = ['forward', 'check output'] * 50 + ['sync', 'reset memory']
                expected += ['sync', 'clock', 'forward', 'sync', 'clock', 'check output'] * 200
                expected += ['read allocated', 'read reserved']
                if events:
                    expected += ['sync', 'start event', 'forward', 'end event', 'sync',
                                 'event elapsed', 'check output'] * 200
                self.assertEqual(trace.calls, expected)
                self.assertEqual(len(primary), 200)
                self.assertEqual(len(supplemental), 200 if events else 0)
                self.assertEqual(first.tolist(), [[51.0, 0.0]])
                self.assertEqual(last.tolist(), [[250.0, 0.0]])

    def test_each_phase_rejects_invalid_output_at_the_failing_forward(self):
        for call, phase in ((1, 'warmup'), (51, 'timed'), (251, 'supplemental')):
            for invalid in (torch.zeros(2), torch.tensor([[float('nan'), 0.0]])):
                with self.subTest(phase=phase, shape=tuple(invalid.shape)):
                    trace = ForwardTrace(invalid_at=call, invalid_output=invalid)
                    with self.assertRaisesRegex(ValueError, phase):
                        trace.run(events=True)
                    self.assertEqual(trace.count, call)


if __name__ == '__main__':
    unittest.main()
