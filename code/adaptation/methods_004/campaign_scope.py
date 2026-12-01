"""Explicit authorization for the registered D18 development budgets only."""
import copy
import hashlib
import json
from pathlib import Path

REGISTRY_SHA = '0d82b525e2cbcf6ddc276ddf991b5e3a874cfc0492a1422bfda41bb447c01371'
FULL_KS = [1, 3, 7, 14, 21, 30]
TUNED_METHODS = ('finetune', 'ewc', 'lwf', 'lora')


def registry():
    path = Path(__file__).resolve().parent.parent / 'campaign_registry.json'
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REGISTRY_SHA:
        raise ValueError('Registered D18 campaign scope changed')
    return json.loads(raw)


def registered(config):
    value = config.get('_d18_campaign', {})
    return value == {'registry_sha256': REGISTRY_SHA, 'candidate_role': 'primary_search'} or value == {
        'registry_sha256': REGISTRY_SHA, 'candidate_role': 'bn_ablation'}


def register(config, role='primary_search'):
    if role not in ('primary_search', 'bn_ablation'):
        raise ValueError('Unregistered development candidate role')
    result = copy.deepcopy(config)
    result['_d18_campaign'] = {'registry_sha256': REGISTRY_SHA, 'candidate_role': role}
    return result


def required_ks(cohort, config):
    if cohort == 'D18' and registered(config):
        return [1] if config['_d18_campaign']['candidate_role'] == 'bn_ablation' else [1, 3]
    return FULL_KS


def require_formal_development(config, meta):
    value = registry()
    if not registered(config):
        raise ValueError('Nonpilot D18 requires explicit campaign004 authorization')
    if set(meta['development_selection']['selected_subjects']) != set(value['development_subjects']):
        raise ValueError('D18 subjects differ from the registered campaign')
    if config['_d18_campaign']['candidate_role'] == 'primary_search':
        if config['bn_control'] or config['method'] not in TUNED_METHODS:
            raise ValueError('A BN/head ablation cannot enter the four-method primary search')
    elif config['task'] != 'calibration' or config['method'] not in ('head_only', 'lora'):
        raise ValueError('BN ablation is limited to the registered head/LoRA k1 experiment')


def primary_eligible(pilot, cohort, config):
    return not pilot and (cohort != 'D18' or registered(config) and config['_d18_campaign']['candidate_role'] == 'primary_search')


def pilot_for_scope(cohort, config, ks, explicit_pilot=False, subjects=None, epoch_cap=None, max_stream_dates=None):
    return bool(explicit_pilot or config.get('technical_smoke_candidate_not_tuned') or subjects or epoch_cap is not None or max_stream_dates is not None
                or config['task'] == 'calibration' and sorted(set(ks)) != required_ks(cohort, config)
                or cohort == 'D18' and not registered(config))


def expected_fit_seed(optimization_seed, subject_id, unit):
    if unit.startswith('k'):
        key = ['calibration-optimization-v1', optimization_seed, subject_id, int(unit[1:])]
    elif unit == 'initial_calibration':
        key = ['optimization-seed-v1', optimization_seed, subject_id]
    else:
        key = ['adaptation-continual-update-v1', optimization_seed, subject_id, int(unit[3:])]
    raw = json.dumps(key, sort_keys=True, separators=(',', ':')).encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)
