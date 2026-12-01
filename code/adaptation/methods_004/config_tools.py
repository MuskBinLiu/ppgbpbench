"""Stdlib configuration and participant-role gates for adaptation experiments."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from campaign_scope import REGISTRY_SHA, TUNED_METHODS

SOURCE_SHA = 'ec70c2bc275ed78f2caea6edf062087157a0d47ce9bbfade166975098c5cb70e'
MANIFEST_SHA = 'ae5a73ab75caa2176fe6dc0e8ee96ddb6b57c695fb9358c8bd4b164ed8bff0bc'
METHODS = ('finetune', 'head_only', 'ewc', 'lwf', 'lora')
PRIMARY_BN = {'finetune': 'update', 'ewc': 'update', 'lwf': 'update', 'head_only': 'frozen', 'lora': 'frozen'}
MODEL_PARAMS = {'in_channels': 1, 'base_filters': 64, 'kernel_size': 5, 'stride': 2, 'groups': 1,
                'n_block': 8, 'use_bn': True, 'use_do': False, 'num_outputs': 2}


def hash_object(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def validate_config(config):
    if config.get('schema') != 'ppgbpbench.adaptation-config.v1' or config['task'] not in ('calibration', 'continual'):
        raise ValueError('Unregistered adaptation configuration')
    method = config['method']
    if method not in METHODS or config['model']['name'] != 'resnet1d':
        raise ValueError('Only the registered ResNet adaptation methods are supported')
    if config['model']['params'] != MODEL_PARAMS:
        raise ValueError('Architecture differs from the explicitly bound historical ResNet configuration')
    if config['expected_checkpoint_sha256'] != SOURCE_SHA or config['canonical_manifest_sha256'] != MANIFEST_SHA:
        raise ValueError('Source initialization or canonical split version changed')
    if config['bn_policy'] not in ('frozen', 'update'):
        raise ValueError('Explicit BN policy required')
    is_control = bool(config.get('bn_control', False))
    expected_bn = PRIMARY_BN[method]
    if config['bn_policy'] != (('update' if expected_bn == 'frozen' else 'frozen') if is_control else expected_bn):
        raise ValueError('BN policy does not match the declared primary/control condition')
    training = config['training']
    if training['batch_size'] != 32 or training['weight_decay'] != 0 or training['lr'] not in (1e-4, 1e-3):
        raise ValueError('Configuration is outside the predeclared optimization grid')
    if config['task'] == 'calibration' and training['epochs'] not in (25, 100):
        raise ValueError('Calibration epoch cap must be 25 or 100; k1 uses this fixed cap')
    if config['task'] == 'continual':
        if training['epochs'] != 5 or config['continual'] != {'initial_epochs': 5, 'update_epochs': 5}:
            raise ValueError('The predeclared same-trajectory continual budget remains initial5/update5')
    early = config['early_stopping']
    if early != {'val_ratio': .15, 'patience': 20, 'min_delta': .005, 'min_epochs': 15}:
        raise ValueError('Canonical prefix-only stopping rule changed')
    params = config['method_params']
    if method == 'ewc' and params != {'coefficient': params.get('coefficient')}:
        raise ValueError('Unregistered EWC arguments')
    if method == 'ewc' and params['coefficient'] not in (.01, .1, 1., 10.):
        raise ValueError('EWC coefficient outside the predeclared grid')
    if method == 'lwf' and (params != {'coefficient': params.get('coefficient')} or params['coefficient'] not in (.001, .01, .1, 1.)):
        raise ValueError('LwF coefficient outside the predeclared grid')
    if method == 'lora' and (params.get('rank') not in (4, 8) or params.get('alpha') != params['rank'] or set(params) != {'rank', 'alpha'}):
        raise ValueError('LoRA requires rank4/8 and alpha=rank')
    if method in ('finetune', 'head_only') and params:
        raise ValueError('Unexpected plain-FT/head penalty settings')
    return config


def check_role_gate(cohort, config, config_sha256, meta, frozen_receipt=None):
    validate_config(config)
    if cohort not in ('D18', 'E68'):
        raise ValueError('This new tuning harness requires an explicit D18 or E68 role')
    if cohort == 'E68':
        if config.get('technical_smoke_candidate_not_tuned'):
            raise ValueError('A technical-smoke candidate can never be an E68 configuration')
        if config.get('bn_control'):
            raise ValueError('BN controls are development-only')
        if frozen_receipt is None or frozen_receipt.get('schema') != 'ppgbpbench.frozen-adaptation-settings.v1':
            raise ValueError('E68 is blocked until settings are frozen from audited D18 runs')
        if config['task'] not in frozen_receipt.get('frozen_tasks_for_e68', []):
            raise ValueError('All primary methods for this task must be frozen before E68 evaluation')
        task_configs = frozen_receipt['selected_configs'].get(config['task'], {})
        if frozen_receipt.get('campaign_registry_sha256') != REGISTRY_SHA:
            raise ValueError('E68 requires the explicit campaign004 frozen settings receipt')
        if set(task_configs) != set(TUNED_METHODS):
            raise ValueError('The frozen task lacks a complete set of primary method choices')
        for name, entry in task_configs.items():
            frozen_config = validate_config(entry['config'])
            if frozen_config['method'] != name or frozen_config['task'] != config['task'] or frozen_config['bn_control']:
                raise ValueError('Malformed primary-method settings receipt')
            if entry['config_id'] != hash_object(frozen_config):
                raise ValueError('Frozen configuration identity changed')
        policy = frozen_receipt.get('seed_policy', {})
        fields = ('optimization_seed', 'construction_seed', 'inference_seed')
        if policy.get('aggregation') != 'single_common_seed_tuple' or any(type(policy.get(field)) is not int for field in fields):
            raise ValueError('Frozen receipt lacks the prespecified common-seed policy')
        if any(entry.get(field) != policy[field] for entry in task_configs.values() for field in fields):
            raise ValueError('Frozen method choices use different seed contexts')
        if frozen_receipt['canonical_manifest_sha256'] != MANIFEST_SHA or frozen_receipt['checkpoint_sha256'] != SOURCE_SHA:
            raise ValueError('Frozen settings use a different data/initialization version')
        if set(frozen_receipt['development_subjects']) != set(meta['development_selection']['selected_subjects']):
            raise ValueError('Frozen settings do not use the prespecified D18 role')
        selected = frozen_receipt['selected_configs'].get(config['task'], {}).get(config['method'])
        if selected is None or selected['config_sha256'] != config_sha256 or selected['config'] != config:
            raise ValueError('E68 config differs from the development-frozen choice')
    return meta['development_selection']['selected_subjects'] if cohort == 'D18' else meta['evaluation_subjects']


def check_frozen_run_seeds(cohort, frozen_receipt, optimization_seed, construction_seed, inference_seed):
    if cohort == 'E68':
        requested = dict(optimization_seed=optimization_seed, construction_seed=construction_seed, inference_seed=inference_seed)
        policy = frozen_receipt.get('seed_policy', {})
        if any(policy.get(field) != value for field, value in requested.items()):
            raise ValueError('E68 run seeds differ from the development-frozen optimization/construction/inference seeds')


def generate_grid(base, task, phase, selected_ft=None, include_bn_controls=False):
    import copy
    configs = []
    def emit(method, lr, epochs, params):
        value = copy.deepcopy(base)
        value.update(schema='ppgbpbench.adaptation-config.v1', task=task, method=method,
                     bn_policy=PRIMARY_BN[method], bn_control=False, method_params=params,
                     expected_checkpoint_sha256=SOURCE_SHA, canonical_manifest_sha256=MANIFEST_SHA)
        value['training'].update(lr=lr, epochs=epochs)
        if selected_ft is not None:
            value['development_ft_base_config_id'] = hash_object(selected_ft)
        if task == 'continual':
            value['continual'] = {'initial_epochs': 5, 'update_epochs': 5}
        else:
            value.pop('continual', None)
        validate_config(value)
        configs.append(value)
        if include_bn_controls:
            control = copy.deepcopy(value)
            control['bn_control'] = True
            control['bn_policy'] = 'update' if value['bn_policy'] == 'frozen' else 'frozen'
            validate_config(control)
            configs.append(control)
    if phase == 'ft':
        for lr in [1e-4, 1e-3]:
            for epochs in ([25, 100] if task == 'calibration' else [5]):
                emit('finetune', lr, epochs, {})
    else:
        if selected_ft is None:
            raise ValueError('Regularizer/LoRA/head grid must follow an explicit development-selected FT config')
        validate_config(selected_ft)
        if selected_ft['method'] != 'finetune' or selected_ft['bn_control'] or selected_ft['task'] != task:
            raise ValueError('Base FT choice must be a matching-task primary FT config')
        lr, epochs = selected_ft['training']['lr'], selected_ft['training']['epochs']
        for coefficient in [.01, .1, 1., 10.]:
            emit('ewc', lr, epochs, {'coefficient': coefficient})
        for coefficient in [.001, .01, .1, 1.]:
            emit('lwf', lr, epochs, {'coefficient': coefficient})
        for rank in [4, 8]:
            for lora_lr in [1e-4, 1e-3]:
                emit('lora', lora_lr, epochs, {'rank': rank, 'alpha': rank})
        emit('head_only', lr, epochs, {})
    return configs


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description='Generate development configs only; never launch fits or inspect E68 scores')
    p.add_argument('--base-model-config', required=True)
    p.add_argument('--task', choices=['calibration', 'continual'], required=True)
    p.add_argument('--phase', choices=['ft', 'methods'], required=True)
    p.add_argument('--selected-ft-config')
    p.add_argument('--with-bn-controls', action='store_true')
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args()
    if args.output_dir.exists():
        raise FileExistsError('Refusing existing grid directory')
    original = json.loads(Path(args.base_model_config).read_text(encoding='utf-8-sig'))
    base = {'model': original['model'], 'training': {'batch_size': 32, 'weight_decay': 0.0},
            'early_stopping': {'val_ratio': .15, 'patience': 20, 'min_delta': .005, 'min_epochs': 15}}
    selected = json.loads(Path(args.selected_ft_config).read_text(encoding='utf-8-sig')) if args.selected_ft_config else None
    configs = generate_grid(base, args.task, args.phase, selected, args.with_bn_controls)
    args.output_dir.mkdir(parents=True)
    for value in configs:
        name = value['method'] + '_' + hash_object(value)[:12] + '.json'
        (args.output_dir / name).write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'configs': len(configs), 'task': args.task, 'phase': args.phase,
                      'D18_only_until_frozen_receipt': True, 'continual_budget': 'initial5/update5' if args.task == 'continual' else None}))
