"""Audit pre-update replay on consecutive UTC-naive prepared dates, not new training.
Date selection uses only metadata, before prediction scores are inspected.
"""
from pathlib import Path
from collections import defaultdict,Counter
from datetime import date,datetime,timezone
import csv,gzip,hashlib,json,sys
import numpy as np
R=Path(__file__).resolve().parents[2]
M=R/'experiments/completed_runs/c86_complete_download_001/canonical_manifest'
RUN=R/'experiments/completed_runs/ft_full_a7d4c82b3d7a'
OUT=Path(__file__).resolve().parent/'results';OUT.mkdir(exist_ok=True)
SEED=20261129;DRAWS=2000
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def obj(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def read(p):
 op=gzip.open if p.suffix=='.gz' else open
 with op(p,'rt',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
meta=json.loads((RUN/'full_run/run_metadata.json').read_text());audit=json.loads((RUN/'full_audit.json').read_text())
assert meta['status']=='completed' and meta['pilot'] is False and audit['status']=='passed'
assert audit['run_metadata_sha256']==sha(RUN/'full_run/run_metadata.json')
assert meta['canonical_manifest_sha256']==sha(M/'manifest_metadata.json')==audit['canonical_manifest_sha256']
for name,h in meta['output_hashes'].items():assert sha(RUN/'full_run'/name)==h,name
windows=read(M/'windows.csv.gz'); membership=read(M/'rq4_membership.csv.gz');steps=read(M/'rq4_steps.csv')
uid={r['window_uid']:r for r in windows};assert len(uid)==len(windows)==208734
subject_days=defaultdict(dict);window_counts=defaultdict(int)
for w in windows:
 sid=w['subject_id'];i=int(w['l86_date_index']);day=w['recorded_date']
 assert datetime.fromtimestamp(float(w['source_measure_utc']),timezone.utc).date().isoformat()==day
 if i in subject_days[sid]:assert subject_days[sid][i]==day
 subject_days[sid][i]=day;window_counts[(sid,i)]+=1
roles=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
for x in membership:
 sid=x['subject_id'];di=int(x['date_index']);key=x['window_uid']
 assert uid[key]['subject_id']==sid and uid[key]['recorded_date']==x['recorded_date']
 roles[sid][di][x['role']].append(key)
assert len(steps)==1862
chosen={};gaps=Counter()
for r in steps:
 sid=r['subject_id'];j=int(r['day_index']);di=j+3
 assert r['recorded_date']==subject_days[sid][di]
 before=date.fromisoformat(subject_days[sid][di-1]);current=date.fromisoformat(subject_days[sid][di]);gap=(current-before).days
 assert gap>=1;gaps[str(gap)]+=1
 if gap==1:chosen[(sid,j)]=(di,r)
assert chosen
# Event logs must lock pre-update predictions before any update on the test date.
events=defaultdict(list)
for line in (RUN/'full_run/events.jsonl').read_text(encoding='utf8').splitlines():
 x=json.loads(line);events[(x['subject_id'],int(x['day_index']))].append(x)
repeat_pairs=0;all_test_windows=0;time_overlap=0;matched_states=0;first_stream=0
for (sid,j),(di,step) in chosen.items():
 ev=events[(sid,j)];names=[x['event'] for x in ev]
 a=names.index('pre_update_predictions_locked');b=names.index('update_begin');c=names.index('post_update_predictions_locked');assert a<b<c
 pre=ev[a];assert pre['current_date_labels_used_for_model_fitting'] is False
 assert pre['test_keys_sha256']==step['test_keys_sha256']
 previous=[]
 for index in range(1,di):
  previous.extend(roles[sid][index].get('calibration' if index<=3 else 'train',[]))
 assert previous and obj(previous)==pre['prior_training_keys_sha256']
 today=set(roles[sid][di].get('train',[]))|set(roles[sid][di].get('test',[]))
 assert not (set(previous)&today)
 if j>1:
  prior=[e for e in events[(sid,j-1)] if e['event']=='post_update_predictions_locked']
  assert len(prior)==1 and prior[0]['state_sha256']==pre['state_sha256'];matched_states+=1
 else:first_stream+=1
 # Pair equality is only a warning proxy, never an asserted reference-event join.
 priorpairs={(uid[z]['sbp'],uid[z]['dbp']) for z in previous}
 for key in roles[sid][di].get('test',[]):
  all_test_windows+=1
  if (uid[key]['sbp'],uid[key]['dbp']) in priorpairs:repeat_pairs+=1
  if any(uid[key]['source_measure_utc']==uid[z]['source_measure_utc'] for z in roles[sid][di-1].get('train',[])):time_overlap+=1
assert all_test_windows==sum(int(s['n_test']) for _,s in chosen.values())
# Recompute all three predictors on exact paired keys from saved per-window predictions.
methods=['resnet_ft','history_train_mean','latest_labelled_date_mean']
groups=defaultdict(lambda:{'n':0,'sbp':0.,'dbp':0.,'keys':[]})
for r in read(RUN/'full_run/predictions.csv.gz'):
 key=(r['subject_id'],int(r['day_index']))
 if key not in chosen or r['phase']!='pre_update' or r['method'] not in methods:continue
 window=r['window_uid'];assert window in uid and uid[window]['recorded_date']==r['recorded_date']
 assert float(r['sbp'])==float(uid[window]['sbp']) and float(r['dbp'])==float(uid[window]['dbp'])
 g=groups[(key,r['method'])];g['n']+=1;g['sbp']+=abs(float(r['sbp_pred'])-float(r['sbp']));g['dbp']+=abs(float(r['dbp_pred'])-float(r['dbp']));g['keys'].append(window)
assert len(groups)==len(chosen)*len(methods)
metric_rows=read(RUN/'full_run/participant_date_metrics.csv');metrics={(r['subject_id'],int(r['day_index']),r['method'],r['phase']):r for r in metric_rows}
subjects=sorted({x[0] for x in chosen});indices={s:i for i,s in enumerate(subjects)}
sums={m:np.zeros((len(subjects),3)) for m in methods};counts=np.zeros(len(subjects),dtype=int)
for key,(di,step) in chosen.items():
 sid,j=key;counts[indices[sid]]+=1;expected=None
 for method in methods:
  g=groups[(key,method)];assert len(g['keys'])==len(set(g['keys']))==int(step['n_test'])
  assert obj(g['keys'])==step['test_keys_sha256']
  if expected is None:expected=g['keys']
  else:assert expected==g['keys']
  sbp=g['sbp']/g['n'];dbp=g['dbp']/g['n'];mean=(sbp+dbp)/2
  m=metrics[(sid,j,method,'pre_update')];assert m['test_keys_sha256']==step['test_keys_sha256'] and int(m['n_test'])==g['n']
  assert max(abs(sbp-float(m['sbp_mae'])),abs(dbp-float(m['dbp_mae'])),abs(mean-float(m['mean_mae'])))<1e-8
  sums[method][indices[sid]]+=np.array([sbp,dbp,mean])
rng=np.random.default_rng(SEED);draw=rng.integers(0,len(subjects),size=(DRAWS,len(subjects)))
def calc(v,aggregation):
 if aggregation=='participant_date_equal':point=v.sum(0)/counts.sum();samples=v[draw].sum(axis=1)/counts[draw].sum(axis=1)[:,None]
 else:point=(v/counts[:,None]).mean(0);samples=(v/counts[:,None])[draw].mean(axis=1)
 lo,hi=np.percentile(samples,[2.5,97.5],axis=0)
 return {n:{'estimate':float(point[i]),'ci95':[float(lo[i]),float(hi[i])]} for i,n in enumerate(['SBP_MAE','DBP_MAE','Mean_MAE'])}
report={'schema':'ppgbpbench.next-prepared-calendar-date-sensitivity.v1','status':'computed_audited_pending_independent_review',
 'design':'Reuse audited saved pre-update predictions, restrict to consecutive UTC-naive prepared dates; no new model training or prospective study.',
 'prior_fit':'Initial three recorded dates for first stream step; previous recorded-date update thereafter.',
 'date_definition':'pandas to_datetime(measure_utc, unit=s) UTC-naive date; date of PPG recording and reference event timing unverified',
 'participants':len(subjects),'participant_dates':len(chosen),'test_windows_per_predictor':all_test_windows,'all_stream_steps':len(steps),'calendar_gap_distribution':dict(sorted(gaps.items(),key=lambda x:int(x[0]))),
 'first_stream_steps':first_stream,'previous_update_state_hashes_verified':matched_states,'pre_update_no_current_date_training_key_overlap':True,'prediction_window_keys_identical_across_methods':True,'per_date_metrics_recomputed_from_predictions':True,
 'windows_with_BP_pair_also_in_prior_training':repeat_pairs,'same_source_measure_utc_previous_date_train_matches':time_overlap,
 'pair_equality_warning':'BP pair equality does not establish that the same reference event was reused or that it was independent.',
 'bootstrap':{'unit':'participant, retaining all selected dates','draws':DRAWS,'seed':SEED,'shared_draws_for_paired_differences':True},
 'summaries':{a:{m:calc(sums[m],a) for m in methods} for a in ['participant_date_equal','participant_equal']},
 'paired_differences':{a:{'FT_minus_history_mean':calc(sums['resnet_ft']-sums['history_train_mean'],a),'FT_minus_latest_mean':calc(sums['resnet_ft']-sums['latest_labelled_date_mean'],a)} for a in ['participant_date_equal','participant_equal']},
 'input_sha256':{str(p.relative_to(R)):sha(p) for p in [M/'manifest_metadata.json',M/'windows.csv.gz',M/'rq4_membership.csv.gz',M/'rq4_steps.csv',RUN/'full_audit.json',RUN/'full_run/run_metadata.json',RUN/'full_run/predictions.csv.gz',RUN/'full_run/participant_date_metrics.csv',RUN/'full_run/events.jsonl']},
 'limits':['Not independently verified next calendar day of raw PPG acquisition.','Label-availability time and independent reference-event identity remain unverified.','30% same-date holdout windows only, rather than all windows.','Retrospective subset selection after original analysis; one checkpoint and one optimization seed.','No evidence of prospective clinical accuracy.']}
(OUT/'next_day_analysis.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf8')
print(json.dumps({'participants':len(subjects),'participant_dates':len(chosen),'test_windows':all_test_windows,'gaps':dict(gaps),'FT':report['summaries']['participant_date_equal']['resnet_ft']['Mean_MAE'],'history_mean':report['summaries']['participant_date_equal']['history_train_mean']['Mean_MAE'],'FT_minus_history':report['paired_differences']['participant_date_equal']['FT_minus_history_mean']['Mean_MAE'],'repeat_pair_windows':repeat_pairs}))
