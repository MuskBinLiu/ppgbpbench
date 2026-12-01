"""Synthetic only; do not open incomplete campaign scores."""
import unittest
import numpy as np
from v3_statistics_common import PINS, N_WINDOWS, N_PATIENTS, N_CASES, completed_twelve_gate, conditional_summary, patient_endpoints, selected_complete_budget, shared_patient_weights, summarize_three_fits
from export_v3_reference_cpu import converted_metadata, identity
import pandas as pd
import copy


class V3StatisticsTests(unittest.TestCase):
    def test_incomplete_budget_and_training_past_earlystop_rejected(self):
        with self.assertRaises(ValueError): selected_complete_budget([10,9], 200, 3)
        with self.assertRaises(ValueError): selected_complete_budget([10,10,10,10,9], 200, 3)
        self.assertEqual(selected_complete_budget([10,10,10,10], 200, 3), (1,10))
        self.assertEqual(selected_complete_budget([10,9,8], 3, 3), (3,8))

    def test_minimum_improvement_matches_declared_rule(self):
        self.assertEqual(selected_complete_budget([10,9.998,9.997,9.996], 200, 3), (1,10))
        self.assertEqual(selected_complete_budget([10,9.99,9.99], 3, None), (2,9.99))

    def test_patient_pooling_and_mean_component(self):
        result = patient_endpoints([4,2], [[-8,-4],[2,4]], [[16,8],[2,4]])
        np.testing.assert_allclose(result['patient_mean_BP_absolute_error'], [[2,1,1.5],[1,2,1.5]])
        np.testing.assert_allclose(result['patient_macro_window_MAE'], [[4,2,3],[1,2,1.5]])

    def test_three_seed_sd_is_descriptive_and_bootstrap_is_patient_cluster(self):
        weights, _ = shared_patient_weights(['p1','p2'], 2000)
        errors = np.array([[[1,2,1.5],[3,4,3.5]], [[2,3,2.5],[4,5,4.5]], [[3,4,3.5],[5,6,5.5]]])
        result = summarize_three_fits(errors, weights)
        np.testing.assert_allclose(result['point'], [3,4,3.5])
        np.testing.assert_allclose(result['seed_SD_ddof1'], [1,1,1])
        expected = conditional_summary(errors.mean(axis=0), weights)
        np.testing.assert_allclose(result['bootstrap'], expected[2])

    def test_errors_are_averaged_not_predictions_or_signed_bias(self):
        # Opposite fit biases do not cancel when averaging fitted-model errors.
        weights, _ = shared_patient_weights(['p1','p2'])
        errors = np.array([[[4,4,4]]*2, [[4,4,4]]*2, [[0,0,0]]*2])
        result = summarize_three_fits(errors, weights)
        np.testing.assert_allclose(result['point'], 8/3)

    def test_shared_draws_give_exact_paired_patient_shift(self):
        weights, first = shared_patient_weights(['1','2','3'])
        x=np.array([[1,2,1.5],[2,4,3],[3,6,4.5]])
        a=conditional_summary(x,weights)[2];b=conditional_summary(x+2,weights)[2]
        np.testing.assert_allclose(b-a,2,rtol=0,atol=1e-15)
        self.assertEqual(first,shared_patient_weights(['1','2','3'])[1])

    def test_missing_fit_or_wrong_patient_dimension_rejected(self):
        weights,_=shared_patient_weights(['a','b'])
        with self.assertRaises(ValueError):summarize_three_fits(np.ones((2,2,3)),weights)
        with self.assertRaises(ValueError):summarize_three_fits(np.ones((3,3,3)),weights)

    def test_reference_preserves_frozen_pandas_metadata_conversion(self):
        row=pd.Series({'subject_id':np.float64(12),'window_id':np.float64(4),'omitted':np.nan,'source_path':'case.pkl'})
        meta=converted_metadata(row)
        self.assertNotIn('omitted',meta)
        value=identity({'legacy_split':'val','legacy_split_start':100,'legacy_global_start':2000},3,meta,{'12':{'partition':'test','legacy_split':'val','patient_id':'44'}},8)
        self.assertEqual(value,[8,2003,'44','12','v3:val:103','4.0'])

    def test_reference_refuses_training_patient_in_test(self):
        with self.assertRaises(ValueError):
            identity({'legacy_split':'train','legacy_split_start':0,'legacy_global_start':0},0,{'subject_id':'12'},{'12':{'partition':'train','legacy_split':'train','patient_id':'44'}},0)

    def audit_fixture(self):
        queue={'jobs':[{'id':'synthetic_job_'+str(i)} for i in range(12)]}
        audits=[]
        for slot in (0,1):
            ids=[r['id'] for r in queue['jobs'][slot::2]]
            audits.append({'schema':'ppgbpbench.A06v3-six-independent-scores-audit.v1','status':'passed','label_identity_independently_checked_against_original_source_arrays':True,'source_test_performance_values_used_for_selection':False,
                'fit_audit':{'schema':'ppgbpbench.A06v3-six-fit-audit.v1','status':'passed','from_scratch_fits':6,'queue_sha256':PINS['queue'],'preflight_sha256':PINS['preflight'],'identity_manifest_sha256':PINS['identity_manifest'],'jobs':[{'job_id':x} for x in ids]},
                'scores':[{'job_id':x,'windows':N_WINDOWS,'true_patients':N_PATIENTS,'cases':N_CASES} for x in ids],'common_scoring_key_and_target_sha256':'synthetic_guard_fixture_stream'})
        return queue,audits

    def test_all12_gate_requires_disjoint_complete_worker_inventories(self):
        queue,audits=self.audit_fixture()
        fits,scores,_=completed_twelve_gate(audits,queue)
        self.assertEqual((len(fits),len(scores)),(12,12))
        with self.assertRaises(ValueError):completed_twelve_gate(audits[:1],queue)
        with self.assertRaises(ValueError):completed_twelve_gate([audits[0],audits[0]],queue)

    def test_all12_gate_refuses_missing_seed_fit_or_noncompleted_audit(self):
        queue,audits=self.audit_fixture()
        for key in ('jobs','scores'):
            changed=copy.deepcopy(audits)
            (changed[1]['fit_audit'][key] if key=='jobs' else changed[1][key]).pop()
            with self.assertRaises(ValueError):completed_twelve_gate(changed,queue)
        audits[1]['status']='running'
        with self.assertRaises(ValueError):completed_twelve_gate(audits,queue)

    def test_old_cohort_or_different_test_stream_refused(self):
        queue,audits=self.audit_fixture()
        changed=copy.deepcopy(audits);changed[0]['scores'][0]['windows']=193531
        with self.assertRaises(ValueError):completed_twelve_gate(changed,queue)
        changed=copy.deepcopy(audits);changed[1]['common_scoring_key_and_target_sha256']='different'
        with self.assertRaises(ValueError):completed_twelve_gate(changed,queue)
        changed=copy.deepcopy(audits);changed[0]['fit_audit']['queue_sha256']='old_A06v2'
        with self.assertRaises(ValueError):completed_twelve_gate(changed,queue)


if __name__ == '__main__':unittest.main()
