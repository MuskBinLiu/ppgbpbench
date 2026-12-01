"""New patient partition adapter around unchanged legacy PPG/target readers."""
from __future__ import annotations
import bisect
from pathlib import Path
import numpy as np
from identity import PARTITIONS, integer_identity, read, require, sha
from materialize_windows import csv_rows, verified_cases


class PatientGroupedDataset:
    dataset_name = 'patient_grouped_ppg_bp'

    def __init__(self, config):
        from torch.utils.data import ConcatDataset, Subset
        from data.sharded_dataset import ShardedPPG2BPDataset
        root = Path(config['materialized_dir']).resolve()
        self.manifest = read(root / 'windows_manifest.json')
        self.partition = config['split']
        require(self.partition in PARTITIONS, 'Unregistered new patient partition')
        require(self.manifest['identity_manifest_sha256'] == config['identity_manifest_sha256'], 'Dataset identity split changed')
        self.identity, self.cases = verified_cases(self.manifest['identity_dir'], config['identity_manifest_sha256'])
        require(Path(self.manifest['data_dir']).resolve() == Path(config['legacy_data_dir']).resolve(), 'Dataset legacy data root differs')
        index_path = root / (self.partition + '_indices.npy')
        require(sha(index_path) == self.manifest['artifacts'][index_path.name]['sha256'], 'Patient subset index changed')
        self.indices = np.load(index_path, mmap_mode='r', allow_pickle=False)
        require(self.indices.dtype == np.int64 and self.indices.ndim == 1 and len(self.indices) == self.manifest['partitions'][self.partition]['windows'], 'Invalid subset index array')
        datasets = [ShardedPPG2BPDataset({'data_dir': config['legacy_data_dir'], 'split': split, 'cache_size': config.get('cache_size', 2), 'include_metadata': True}) for split in PARTITIONS]
        lengths = [len(dataset) for dataset in datasets]
        require(lengths == [self.manifest['legacy_split_lengths'][s] for s in PARTITIONS], 'Legacy dataset lengths changed')
        self.boundaries = np.cumsum(lengths).tolist()
        self.concat = ConcatDataset(datasets)
        self.subset = Subset(self.concat, self.indices)

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, index):
        sample = self.subset[index]
        position = int(self.indices[index])
        split_index = bisect.bisect_right(self.boundaries, position)
        legacy_split = PARTITIONS[split_index]
        legacy_row = position - (0 if split_index == 0 else self.boundaries[split_index - 1])
        case = integer_identity(sample.metadata['subject_id'])
        assigned = self.cases[case]
        require(assigned['partition'] == self.partition and assigned['legacy_split'] == legacy_split, 'Retrieved window is outside its patient partition')
        metadata = dict(sample.metadata, legacy_subject_id=sample.metadata['subject_id'], caseid=case, patient_id=assigned['patient_id'],
                        subject_id=assigned['patient_id'], partition=self.partition, legacy_split=legacy_split, legacy_split_row=legacy_row,
                        legacy_global_row=position, window_uid='v3:' + legacy_split + ':' + str(legacy_row))
        # Return the exact tensors produced by the original reader; only metadata
        # identifies true patients. No filtering, normalization or label change.
        return type(sample)(ppg=sample.ppg, target_bp=sample.target_bp, metadata=metadata)


def build_patient_dataset(config):
    return PatientGroupedDataset(config)


def install_registry():
    import training.factories as factories
    require(not getattr(factories, '_patient_v3_installed', False), 'Patient-v3 registry already installed in this process')
    original = factories.build_dataset_registry
    def extended_registry():
        registry = original()
        registry.register('patient_grouped_ppg_bp', build_patient_dataset)
        return registry
    factories.build_dataset_registry = extended_registry
    factories._patient_v3_installed = True
    # Install before importing training.train; it imports the factory function.
    require('training.train' not in __import__('sys').modules, 'Install patient registry before frozen training.train import')
