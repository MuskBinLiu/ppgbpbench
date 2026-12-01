"""Meaningful CPU tests. A missing local torch is reported as skipped, never passed."""
from __future__ import annotations
import unittest
try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch unavailable; run these CPU tests in the verified remote venv before any GPU smoke')
class MethodTests(unittest.TestCase):
    def setUp(self):
        from methods import Adaptation, snapshot
        self.Adaptation, self.snapshot = Adaptation, snapshot
        torch.set_num_threads(1)
        torch.manual_seed(123)

    def toy(self):
        class Toy(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv1d(1, 4, 3, padding=1)
                self.bn = nn.BatchNorm1d(4)
                self.drop = nn.Dropout(.3)
                self.fc = nn.Linear(4, 2)
            def forward(self, x):
                return self.fc(self.drop(self.bn(self.conv(x))).mean(dim=-1))
        return Toy()

    def data(self):
        x, y = torch.randn(8, 1, 12) + 2, torch.randn(8, 2) + 3
        return x, y, DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)

    def test_lora_initial_function_and_only_adapters_change(self):
        model = self.toy().eval()
        x, _, loader = self.data()
        expected = model(x).detach().clone()
        method = self.Adaptation(model, 'lora', 'frozen', rank=2, alpha=2)
        self.assertTrue(torch.equal(expected, model(x).detach()))
        self.assertTrue(all('lora_' in name for name in method.trainable_names))
        before = self.snapshot(model)
        method.train_epoch(loader, method.optimizer(.01))
        audit = method.audit_changes(before)
        self.assertTrue(audit['changed_parameters'])
        self.assertFalse(audit['changed_buffers'])

    def test_head_only_frozen_bn_and_matched_bn_update_control(self):
        import copy
        model = self.toy()
        control = copy.deepcopy(model)
        _, _, loader = self.data()
        frozen = self.Adaptation(model, 'head_only', 'frozen')
        updated = self.Adaptation(control, 'head_only', 'update')
        self.assertEqual(frozen.trainable_names, ['fc.weight', 'fc.bias'])
        before, control_before = self.snapshot(model), self.snapshot(control)
        frozen.train_epoch(loader, frozen.optimizer(.01))
        updated.train_epoch(loader, updated.optimizer(.01))
        self.assertEqual(frozen.audit_changes(before)['changed_buffers'], [])
        self.assertTrue(updated.audit_changes(control_before)['changed_buffers'])

    def test_lwf_teacher_eval_unchanged_no_grad_and_formula(self):
        model = self.toy()
        method = self.Adaptation(model, 'lwf', 'update', coefficient=.1)
        x, y, loader = self.data()
        method.start_fit()
        self.assertFalse(method.teacher.training)
        model.eval()
        with torch.no_grad():
            model.fc.bias.add_(1)
        terms = method.objective(x, y)
        manual = .5 * (model(x) - method.teacher(x)).square().sum(dim=1).mean()
        self.assertTrue(torch.allclose(terms['unweighted'], manual))
        self.assertTrue(torch.allclose(terms['total'], terms['task'] + .1 * manual))
        before = self.snapshot(method.teacher)
        method.train_epoch(loader, method.optimizer(.001))
        self.assertEqual(self.snapshot(method.teacher), before)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in method.teacher.parameters()))

    def test_exact_batch_mean_mse_sensitivity_weighting_and_accumulation(self):
        model = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1)
        method = self.Adaptation(model, 'ewc', 'frozen', coefficient=.01)
        x, y = torch.tensor([[1.], [2.], [3.]]), torch.zeros(3, 1)
        loader = DataLoader(TensorDataset(x, y), batch_size=2, shuffle=False)
        method.estimate_reference(loader, 'fit-only-keys', 'calibration_pretrained')
        expected = (2 * 5.0**2 + 18.0**2) / 3
        self.assertAlmostEqual(method.references[0]['sensitivity']['weight'].item(), expected, places=4)
        with torch.no_grad():
            model.weight.fill_(2)
        method.estimate_reference(loader, 'train-only-update-keys', 'continual_after_update')
        with torch.no_grad():
            model.weight.fill_(3)
        terms = method.objective(x, y)
        self.assertAlmostEqual(terms['unweighted'].item(), 4 * expected, places=3)
        self.assertEqual(len(method.references), 2)

    def test_lwf_teacher_resnapshots_current_model_between_updates(self):
        from methods import state_digest
        method = self.Adaptation(self.toy(), 'lwf', 'update', coefficient=.01)
        _, _, loader = self.data()
        method.start_fit()
        method.train_epoch(loader, method.optimizer(.001))
        current = state_digest(method.model)
        method.start_fit()
        self.assertEqual(method.teacher_initial_hash, current)
        self.assertTrue(all(p.grad is None for p in method.teacher.parameters()))
        method.train_epoch(loader, method.optimizer(.001))

    def test_loss_accounting_uses_ratio_of_cumulative_sums(self):
        from methods import LossTotals
        total = LossTotals()
        for count, task, penalty in [(2, 2., 1.), (1, 8., 4.)]:
            total.add(count, {k: torch.tensor(v) for k, v in {'task': task, 'unweighted': penalty,
                      'weighted': .1 * penalty, 'total': task + .1 * penalty}.items()})
        value = total.result()
        self.assertAlmostEqual(value['weighted_penalty_sum'] / value['task_loss_sum'], .05, places=6)
        self.assertAlmostEqual(value['total_loss'], value['task_loss'] + value['weighted_penalty'], places=6)

    def test_state_audit_rejects_frozen_parameter_or_buffer_change(self):
        model = self.toy()
        method = self.Adaptation(model, 'head_only', 'frozen')
        before = self.snapshot(model)
        with torch.no_grad():
            model.conv.weight.add_(1)
        with self.assertRaises(AssertionError):
            method.audit_changes(before)

    def test_lora_rejects_unregistered_grouped_convolution(self):
        from methods import LoRAConv1d
        with self.assertRaises(ValueError):
            LoRAConv1d(nn.Conv1d(4, 4, 3, groups=2), 2, 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
