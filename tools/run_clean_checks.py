"""Copy to a clean temporary tree; run synthetic/unit/help only, no GPU/data."""
from pathlib import Path
import json,os,shutil,subprocess,sys,tempfile,re
ROOT=Path(__file__).resolve().parents[1]
GROUPS=[
 ('core','test_protocols test_calibration_protocols test_matched_ft_analysis'.split()),
 ('adaptation/methods_004',['test_audit_synthetic','test_methods_cpu']),
 ('adaptation',['test_public_selection']),
 ('latency', ['test_latency', 'test_latency_checkpoint', 'test_latency_forwards',
              'test_latency_preflight', 'test_latency_reporting']),
 ('source_v3',['test_v3']),
 ('historical_source_patient',['test_patient_cluster_statistics','test_identity_subset','test_historical_analysis_guards']),
 ('calibration_statistics',['test_calibration_statistics']),
 ('calibration_statistics_partial',['test_aggregate']),
 ('calibration_statistics_complete',['test_merge_tables','test_verify_fedformer']),
 ('adaptation_loss_ratios',['test_loss_ratios']),
 ('e68_aggregate',['test_e68_aggregate']),
 ('prepared_time_group',['test_audit']),('ewc_history_audit',['test_audit']),
 ('source_statistics_v3',['test_v3_statistics'])]
HELPS=[('core','canonical_manifest.py',['--help']),('core','validate_manifests.py',['--help']),
 ('core','run_ft_prepost.py',['--help']),('core','audit_prepost_run.py',['--help']),
 ('core','run_calibration_ft.py',['--help']),('core','audit_calibration_run.py',['--help']),
 ('adaptation/methods_004','run_adaptation.py',['--help']),('adaptation/methods_004','audit_adaptation.py',['--help']),
 ('adaptation','campaign_tools.py',['--help']),('latency','run_unified_latency.py',['--help']),
 ('source_v3','identity.py',['--help']),('source_v3','materialize_windows.py',['--help']),
 ('source_v3','preflight.py',['--help']),('source_v3','run_seed_job.py',['--help']),
 ('historical_source_patient','prepare_identity_subset.py',['--help']),
 ('historical_source_patient','analyze_historical_source_patient.py',['--help']),
 ('calibration_statistics','analyze_calibration_full.py',['--help']),
 ('source_statistics_v3','export_v3_reference_cpu.py',['--help']),
 ('source_statistics_v3','analyze_source12_v3.py',['--help']),
 ('portable','configure_paths.py',['--self-test']),
 ('calibration_statistics_complete','merge_tables.py',['--help']),
 ('calibration_statistics_complete','verify_fedformer.py',['--help']),
 ('adaptation_loss_ratios','loss_ratios.py',['--help']),
 ('e68_aggregate','e68_aggregate.py',['--help'])]
def main():
 report={'status':'passed','real_data_GPU_network_access_requested':False,'tests':[],'smokes':[],'local_python':sys.version}
 with tempfile.TemporaryDirectory(prefix='ppgbp_candidate_clean_') as tmp:
  clean=Path(tmp)/'candidate';shutil.copytree(ROOT,clean,ignore=shutil.ignore_patterns('.git','__pycache__','*.pyc'))
  env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1');env.pop('PYTHONPATH',None)
  for group,modules in GROUPS:
   cwd=clean/'code'/group
   env['PYTHONPATH']=os.pathsep.join([str(cwd),str(clean/'code/adaptation/utils')])
   cmd=[sys.executable,'-m','unittest','-v']+modules
   p=subprocess.run(cmd,cwd=cwd,env=env,text=True,encoding='utf-8',errors='replace',capture_output=True,timeout=60)
   text=p.stdout+p.stderr
   match=re.search(r'Ran (\d+) tests?',text)
   skipped=len(re.findall(r'\.\.\. skipped ',text))
   row={'group':group,'modules':modules,'exit_code':p.returncode,'tests_run':int(match.group(1)) if match else None,'skipped':skipped,'skip_reasons':re.findall(r"\.\.\. skipped ['\"](.*?)['\"]",text),'stdout_stderr_sha256':__import__('hashlib').sha256(text.encode()).hexdigest()}
   report['tests'].append(row)
   if p.returncode:print(text);report['status']='failed';print(json.dumps(report,indent=2));return1=1;break
  else:return1=0
  if not return1:
   for group,file,args in HELPS:
    cwd=clean/'code'/group;env['PYTHONPATH']=os.pathsep.join([str(cwd),str(clean/'code/adaptation/utils')])
    p=subprocess.run([sys.executable,file]+args,cwd=cwd,env=env,text=True,encoding='utf-8',errors='replace',capture_output=True,timeout=30)
    report['smokes'].append({'group':group,'file':file,'args':args,'exit_code':p.returncode})
    if p.returncode:print(p.stdout+p.stderr);report['status']='failed';return1=1;break
 print(json.dumps(report,indent=2));return return1
if __name__=='__main__':sys.exit(main())
