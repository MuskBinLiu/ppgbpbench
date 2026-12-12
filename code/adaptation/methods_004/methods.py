"""Explicit ResNet adaptation objectives and auditable parameter/buffer policies.

EWC weights below are squared gradients of batch-mean MSE, averaged with batch
sample-count weights. They are not claimed to be a per-example Fisher estimate.
"""
from __future__ import annotations
import copy
import hashlib
import math
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F


def tensor_hash(value):
    value = value.detach().cpu().contiguous().numpy()
    h = hashlib.sha256()
    h.update(str(value.dtype).encode())
    h.update(str(value.shape).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def snapshot(model):
    return {'parameters': {name: tensor_hash(value) for name, value in model.named_parameters()},
            'buffers': {name: tensor_hash(value) for name, value in model.named_buffers()}}


def state_digest(model):
    import json
    return hashlib.sha256(json.dumps(snapshot(model), sort_keys=True).encode()).hexdigest()


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.rank, self.scale = base, rank, float(alpha) / rank
        # The correction is B(A(x)). Zero-initializing B starts from exactly the
        # pretrained prediction while leaving the two low-rank factors trainable.
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for parameter in base.parameters():
            parameter.requires_grad_(False)

    def forward(self, value):
        return self.base(value) + self.scale * F.linear(F.linear(value, self.lora_A), self.lora_B)


class LoRAConv1d(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        if base.groups != 1 or base.padding_mode != 'zeros':
            raise ValueError('This registered LoRA implementation requires groups1/zero-padding Conv1d')
        self.base, self.rank, self.scale = base, rank, float(alpha) / rank
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_channels, base.kernel_size[0]))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_channels, rank, 1))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        for parameter in base.parameters():
            parameter.requires_grad_(False)

    def forward(self, value):
        # A uses the original temporal kernel and stride. B mixes the rank channels
        # at each output time. The correction has the same shape as the frozen convolution.
        low = F.conv1d(value, self.lora_A, None, self.base.stride, self.base.padding, self.base.dilation, 1)
        return self.base(value) + self.scale * F.conv1d(low, self.lora_B)


def insert_lora(module, rank, alpha, prefix=''):
    replaced = []
    for name, child in list(module.named_children()):
        path = prefix + name
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank, alpha))
            replaced.append(path)
        elif isinstance(child, nn.Conv1d):
            setattr(module, name, LoRAConv1d(child, rank, alpha))
            replaced.append(path)
        else:
            replaced.extend(insert_lora(child, rank, alpha, path + '.'))
    return replaced


@contextmanager
def fixed_batchnorm(model, freeze):
    states = []
    if freeze:
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                states.append((module, module.training))
                module.eval()
    try:
        yield
    finally:
        for module, training in states:
            module.train(training)


class LossTotals:
    """Accumulate actual sample-weighted objective terms, not means of ratios."""
    def __init__(self):
        self.n = 0
        self.task = self.unweighted = self.weighted = self.total = 0.0

    def add(self, count, terms):
        self.n += int(count)
        for name in ['task', 'unweighted', 'weighted', 'total']:
            value = float(terms[name].detach().cpu())
            if not math.isfinite(value):
                raise ValueError('Nonfinite objective component')
            setattr(self, name, getattr(self, name) + count * value)

    def result(self):
        if not self.n:
            raise ValueError('No training samples')
        return {'n_objective_samples': self.n, 'task_loss': self.task / self.n,
                'unweighted_penalty': self.unweighted / self.n, 'weighted_penalty': self.weighted / self.n,
                'total_loss': self.total / self.n, 'task_loss_sum': self.task,
                'unweighted_penalty_sum': self.unweighted, 'weighted_penalty_sum': self.weighted,
                'total_loss_sum': self.total,
                'cumulative_weighted_to_task_ratio': self.weighted / self.task if self.task else None}


class Adaptation:
    def __init__(self, model, method, bn_policy='update', coefficient=0.0, rank=8, alpha=None):
        if method not in ['finetune', 'head_only', 'ewc', 'lwf', 'lora']:
            raise ValueError('Unregistered method')
        if bn_policy not in ['frozen', 'update']:
            raise ValueError('Explicit BN policy required')
        if coefficient < 0 or not math.isfinite(coefficient):
            raise ValueError('Invalid penalty coefficient')
        self.model, self.method, self.bn_policy = model, method, bn_policy
        self.coefficient, self.references, self.teacher = float(coefficient), [], None
        self.teacher_initial_hash = None
        self.lora_modules = []
        for parameter in model.parameters():
            parameter.requires_grad_(method in ['finetune', 'ewc', 'lwf'])
        if method == 'head_only':
            if not isinstance(getattr(model, 'fc', None), nn.Linear):
                raise ValueError('Head-only policy requires the explicit ResNet fc Linear head')
            for parameter in model.fc.parameters():
                parameter.requires_grad_(True)
        elif method == 'lora':
            if rank <= 0 or alpha is None or float(alpha) != float(rank):
                raise ValueError('Registered LoRA grid fixes alpha=rank>0')
            self.lora_modules = insert_lora(model, int(rank), float(alpha))
            if not self.lora_modules:
                raise ValueError('No LoRA target layers')
        self.trainable_names = [name for name, value in model.named_parameters() if value.requires_grad]
        if not self.trainable_names:
            raise ValueError('No trainable parameters')

    def declaration(self):
        return {'method': self.method, 'bn_policy': self.bn_policy, 'penalty_coefficient': self.coefficient,
                'trainable_parameter_names': self.trainable_names,
                'trainable_parameters': sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                'total_parameters': sum(p.numel() for p in self.model.parameters()),
                'lora_target_modules': self.lora_modules,
                'ewc_sensitivity_definition': 'sample-count-weighted mean of squared gradients of batch-mean MSE; eval-mode BN; not per-example Fisher',
                'ewc_unweighted_penalty': '0.5 * sum_over_accumulated_references(sum_parameters(sensitivity*(theta-theta_reference)^2))',
                'lwf_unweighted_penalty': '0.5 * mean_batch(sum_BP_components((student-frozen_eval_teacher)^2))'}

    def optimizer(self, lr, weight_decay=0.0):
        return torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)

    def start_fit(self):
        # Learning without Forgetting (LwF) freezes a teacher at the start of each fit. Later updates
        # therefore use the immediately preceding state as their teacher.
        if self.method == 'lwf':
            self.teacher = copy.deepcopy(self.model).eval()
            self.teacher.zero_grad(set_to_none=True)
            for parameter in self.teacher.parameters():
                parameter.requires_grad_(False)
            self.teacher_initial_hash = state_digest(self.teacher)

    def objective(self, inputs, target):
        prediction = self.model(inputs)
        task = F.l1_loss(prediction, target)
        penalty = task.new_zeros(())
        if self.method == 'ewc':
            # Elastic Weight Consolidation (EWC) penalizes movement away from saved weights,
            # more strongly for parameters with greater gradient sensitivity on that fit.
            parameters = dict(self.model.named_parameters())
            for reference in self.references:
                for name, theta in reference['theta'].items():
                    penalty = penalty + .5 * (reference['sensitivity'][name] * (parameters[name] - theta).square()).sum()
        elif self.method == 'lwf':
            if self.teacher is None:
                raise ValueError('LwF teacher must be frozen before fitting')
            self.teacher.eval()
            with torch.no_grad():
                teacher_prediction = self.teacher(inputs)
            # For each window sum the squared SBP and DBP deviations from the teacher,
            # then average across windows. The task loss still uses the measured pressures.
            penalty = .5 * (prediction - teacher_prediction).square().sum(dim=1).mean()
        weighted = self.coefficient * penalty
        return {'task': task, 'unweighted': penalty, 'weighted': weighted, 'total': task + weighted}

    def estimate_reference(self, loader, key_hash, phase):
        if self.method != 'ewc':
            return None
        old_mode = self.model.training
        before = snapshot(self.model)
        self.model.eval()
        parameters = [(name, p) for name, p in self.model.named_parameters() if p.requires_grad]
        weights = {name: torch.zeros_like(p) for name, p in parameters}
        count, batches = 0, 0
        device = next(self.model.parameters()).device
        try:
            for inputs, target in loader:
                inputs, target = inputs.to(device), target.to(device)
                self.model.zero_grad(set_to_none=True)
                # Sensitivity uses gradients of batch-mean MSE. The fitting task above uses L1.
                # Weight squared batch gradients by the number of windows before averaging.
                mse = F.mse_loss(self.model(inputs), target, reduction='mean')
                gradients = torch.autograd.grad(mse, [p for _, p in parameters], allow_unused=True)
                for (name, _), gradient in zip(parameters, gradients):
                    if gradient is not None:
                        weights[name].add_(gradient.detach().square(), alpha=len(inputs))
                count += len(inputs)
                batches += 1
            if not count:
                raise ValueError('Empty sensitivity pool')
            for name in weights:
                weights[name].div_(count)
                if not torch.isfinite(weights[name]).all():
                    raise ValueError('Nonfinite batch-MSE sensitivity')
            reference = {'theta': {name: p.detach().clone() for name, p in parameters},
                         'sensitivity': weights,
                         'receipt': {'phase': phase, 'keys_sha256': key_hash, 'windows': count, 'batches': batches,
                                     'definition': self.declaration()['ewc_sensitivity_definition'],
                                     'reference_state_sha256': state_digest(self.model),
                                     'sensitivity_sha256': {name: tensor_hash(value) for name, value in weights.items()}}}
            self.references.append(reference)
            return reference['receipt']
        finally:
            self.model.zero_grad(set_to_none=True)
            self.model.train(old_mode)
            if snapshot(self.model) != before:
                raise AssertionError('Sensitivity calculation changed model parameters or buffers')

    def train_epoch(self, loader, optimizer):
        self.model.train()
        device = next(self.model.parameters()).device
        totals = LossTotals()
        for inputs, target in loader:
            inputs, target = inputs.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            # Match archived singleton fallback; frozen BN is enforced on every batch.
            with fixed_batchnorm(self.model, self.bn_policy == 'frozen' or len(inputs) == 1):
                terms = self.objective(inputs, target)
            if not torch.isfinite(terms['total']):
                raise ValueError('Nonfinite adaptation objective')
            terms['total'].backward()
            optimizer.step()
            totals.add(len(inputs), terms)
        if self.teacher is not None:
            if self.teacher.training or state_digest(self.teacher) != self.teacher_initial_hash:
                raise AssertionError('Frozen LwF eval teacher changed')
            if any(p.grad is not None or p.requires_grad for p in self.teacher.parameters()):
                raise AssertionError('LwF teacher received gradients')
        return totals.result()

    def audit_changes(self, before):
        after = snapshot(self.model)
        changed_parameters = [name for name in before['parameters'] if before['parameters'][name] != after['parameters'][name]]
        changed_buffers = [name for name in before['buffers'] if before['buffers'][name] != after['buffers'][name]]
        unauthorized = sorted(set(changed_parameters) - set(self.trainable_names))
        if unauthorized:
            raise AssertionError('Frozen base parameters changed: ' + str(unauthorized))
        if self.bn_policy == 'frozen' and changed_buffers:
            raise AssertionError('Frozen BN/model buffers changed: ' + str(changed_buffers))
        return {'changed_parameters': changed_parameters, 'changed_buffers': changed_buffers,
                'unexpected_frozen_parameter_changes': unauthorized, 'bn_policy': self.bn_policy,
                'frozen_buffer_check_passed': not changed_buffers if self.bn_policy == 'frozen' else None,
                'teacher_state_sha256': self.teacher_initial_hash,
                'accumulated_sensitivity_references': [r['receipt'] for r in self.references]}
