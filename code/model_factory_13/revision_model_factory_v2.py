"""Versioned 13-model factory; corrected iTransformer-p20 is a distinct key.

The repo argument must point at the verified A06 code_snapshot directory.
No registry alias, checkpoint-key surgery, backend retry or alternate factory
is attempted after an import/load/forward failure.
"""
from __future__ import annotations
import hashlib
import importlib
import json
from pathlib import Path
import sys

FACTORY_VERSION = 'calibration13-corrected-p20-v2'
SOURCE_MANIFEST_SHA = '873d77bef6d202d467fdf9f10c0c6aa23135230585018a1522e929e9f5e3a2a0'
FACTORIES = {
    'resnet1d': ('models.adapters.resnet1d', 'build_resnet1d'),
    'vit1d': ('models.adapters.vit1d', 'build_vit1d'),
    'mamba2': ('models.mamba2_adapter', 'build_mamba2'),
    'tsl_itransformer_patch': ('models.adapters.tsl_adapter', 'build_tsl_itransformer_patch'),
    **{('tsl_' + name): ('models.adapters.tsl_adapter', 'build_tsl_' + name) for name in
       ['autoformer', 'dlinear', 'fedformer', 'film', 'frets', 'informer', 'patchtst', 'timemixer', 'timesnet']},
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_source(stage):
    stage = Path(stage).resolve()
    manifest = stage / 'snapshot_manifest.json'
    if sha(manifest) != SOURCE_MANIFEST_SHA:
        raise ValueError('A06 v2 snapshot manifest differs')
    rows = json.loads(manifest.read_text(encoding='utf-8'))['files']
    for row in rows:
        path = (stage / row['path']).resolve()
        if stage not in path.parents or sha(path) != row['sha256']:
            raise ValueError('Frozen source snapshot changed: ' + row['path'])
    return {'snapshot_manifest_sha256': SOURCE_MANIFEST_SHA, 'verified_files': len(rows)}


def build_model(repo, model_config):
    repo = Path(repo).resolve()
    if repo.name != 'code_snapshot':
        raise ValueError('Use the verified A06 package/code_snapshot path explicitly')
    verify_source(repo.parent)
    name = model_config['name']
    if name not in FACTORIES:
        raise ValueError('No registered v2 calibration implementation: ' + name)
    if name == 'tsl_itransformer_patch' and model_config.get('params', {}).get('adapter_params', {}).get('patchify') != 20:
        raise ValueError('The corrected source iTransformer requires patchify=20')
    for entry in [repo / 'Time-Series-Library', repo / 'src']:
        value = str(entry)
        while value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    module_name, factory_name = FACTORIES[name]
    module = importlib.import_module(module_name)
    if (repo / 'src').resolve() not in Path(module.__file__).resolve().parents:
        raise ValueError('A cached/imported adapter escaped the frozen source snapshot')
    return getattr(module, factory_name)(model_config.get('params', {}))
