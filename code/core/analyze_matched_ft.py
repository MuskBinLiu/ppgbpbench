"""Participant-cluster intervals and paired differences for an audited full FT replay."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np

SEED=20261127
REPLICATES=2000
METRICS=('sbp_mae','dbp_mae','mean_mae')

def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as handle:
  for block in iter(lambda:handle.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()

def estimate(values,counts,draws,aggregation):
 """values holds per-participant sums of equally weighted date statistics."""
 # Each row of values contains one person's summed daily errors for all three
 # endpoints. counts gives the number of observed dates for each person.
 if aggregation=='participant_date_equal':
  point=values.sum(axis=0)/counts.sum()
  samples=values[draws].sum(axis=1)/counts[draws].sum(axis=1)[:,None]
 elif aggregation=='participant_equal':
  # Normalize each person by their own number of dates before averaging people.
  means=values/counts[:,None]
  point=means.mean(axis=0);samples=means[draws].mean(axis=1)
 else:raise ValueError(aggregation)
 lower,upper=np.percentile(samples,[2.5,97.5],axis=0)
 return {metric:{'estimate':float(point[i]),'ci95':[float(lower[i]),float(upper[i])]} for i,metric in enumerate(METRICS)}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
 a=p.parse_args();run=a.run_dir.resolve();out=a.output_dir.resolve()
 meta=json.loads((run/'full_run/run_metadata.json').read_text());audit=json.loads((run/'full_audit.json').read_text())
 if meta['status']!='completed' or meta['pilot'] or audit['status']!='passed':raise ValueError('Complete audited non-pilot run required')
 if audit.get('run_metadata_sha256')!=sha(run/'full_run/run_metadata.json') or audit.get('run_id')!=meta['run_id'] or audit.get('pilot') is not False:
  raise ValueError('Passed audit is not bound to this exact completed nonpilot run')
 if audit.get('canonical_manifest_sha256')!=meta['canonical_manifest_sha256'] or meta['canonical_manifest_sha256']!='ae5a73ab75caa2176fe6dc0e8ee96ddb6b57c695fb9358c8bd4b164ed8bff0bc':
  raise ValueError('Analysis requires the frozen canonical manifest version')
 if meta['initialization_checkpoint_sha256']!='ec70c2bc275ed78f2caea6edf062087157a0d47ce9bbfade166975098c5cb70e':
  raise ValueError('Unexpected initialization checkpoint in this fixed replay analysis')
 source=run/'full_run/participant_date_metrics.csv'
 if sha(source)!=meta['output_hashes'][source.name]:raise ValueError('Completed metric hash changed')
 with source.open(newline='') as handle:rows=list(csv.DictReader(handle))
 groups={}
 for row in rows:
  key=(row['method'],row['phase']);date=(row['subject_id'],row['day_index'])
  group=groups.setdefault(key,{})
  if date in group:raise ValueError('Duplicate participant-date method row')
  group[date]=row
 model=groups[('resnet_ft','pre_update')];keys=set(model)
 if any(set(group)!=keys for group in groups.values()):raise ValueError('Unmatched participant-date coverage')
 # A method difference is paired only when both errors came from the same test windows.
 for key in keys:
  if len({(group[key]['n_test'],group[key]['test_keys_sha256']) for group in groups.values()})!=1:raise ValueError('Unmatched test windows')
 subjects=sorted({key[0] for key in keys});index={sid:i for i,sid in enumerate(subjects)}
 if len(subjects)!=86 or len(keys)!=1862:raise ValueError('Unexpected full L86 coverage')
 counts=np.zeros(len(subjects),dtype=np.int64)
 for sid,day in keys:counts[index[sid]]+=1
 values={}
 for group_key,group in groups.items():
  sums=np.zeros((len(subjects),len(METRICS)))
  for (sid,day),row in group.items():sums[index[sid]]+=[float(row[m]) for m in METRICS]
  values[group_key]=sums
 # Each draw selects whole participants and reuses those indices for every method
 # and phase, retaining dependence between repeated dates within a participant.
 rng=np.random.default_rng(SEED);draws=rng.integers(0,len(subjects),(REPLICATES,len(subjects)))
 summaries=[];contrasts=[]
 for aggregation in ('participant_date_equal','participant_equal'):
  for group_key,sums in sorted(values.items()):
   summaries.append({'method':group_key[0],'phase':group_key[1],'aggregation':aggregation,'metrics':estimate(sums,counts,draws,aggregation)})
  for baseline_key in sorted(key for key in groups if key[0]!='resnet_ft'):
   model_key=('resnet_ft',baseline_key[1])
   contrasts.append({'model':model_key[0],'model_phase':model_key[1],'reference':baseline_key[0],'reference_phase':baseline_key[1],'aggregation':aggregation,'difference':'model minus reference; negative favors model','metrics':estimate(values[model_key]-values[baseline_key],counts,draws,aggregation)})
  contrasts.append({'model':'resnet_ft','model_phase':'post_update','reference':'resnet_ft','reference_phase':'pre_update','aggregation':aggregation,'difference':'post minus pre on identical test windows','metrics':estimate(values[('resnet_ft','post_update')]-values[('resnet_ft','pre_update')],counts,draws,aggregation)})
 report={'schema':'ppgbpbench.matched-ft-cluster-statistics.v1','run_id':meta['run_id'],'source_metrics_sha256':sha(source),'run_metadata_sha256':sha(run/'full_run/run_metadata.json'),'run_audit_sha256':sha(run/'full_audit.json'),'analysis_program_sha256':sha(Path(__file__)),'participants':len(subjects),'participant_dates':len(keys),'windows_per_model_phase':sum(int(row['n_test']) for row in model.values()),'bootstrap':{'unit':'participant retaining all recorded dates and windows','replicates':REPLICATES,'seed':SEED,'rng':'numpy.default_rng PCG64','interval':'percentile 2.5 and 97.5','draws_shared_across_all_groups_and_differences':True,'numpy_version':np.__version__},'primary_aggregation':'participant_date_equal','sensitivity_aggregation':'participant_equal','summaries':summaries,'paired_differences':contrasts,'limits':['One source checkpoint and one optimization-seed trajectory; intervals condition on these fitted states.','Prepared-date replay; actual reference-event independence and label-availability time remain unverified.','Historical submitted FT/DANN test identities remain unverified; no paired difference is taken against those historical values.','Window overlap and reused reference labels can affect absolute errors; this audit does not establish clinical accuracy.']}
 out.mkdir(parents=True,exist_ok=True)
 (out/'matched_ft_statistics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
 print(json.dumps({'output':str(out/'matched_ft_statistics.json'),'participants':len(subjects),'participant_dates':len(keys)}))

if __name__=='__main__':main()
