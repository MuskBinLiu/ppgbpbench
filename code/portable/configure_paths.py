"""Expand portable roots in a numerical JSON template, into a NEW file only.

This does not rebind or bypass any original production SHA/identity gate.
"""
import argparse,hashlib,json
from pathlib import Path
def expand(value,roots):
 if isinstance(value,dict):return {k:expand(v,roots) for k,v in value.items()}
 if isinstance(value,list):return [expand(v,roots) for v in value]
 if isinstance(value,str):
  for k,v in roots.items():value=value.replace('${'+k+'}',str(v))
  if '${' in value:raise ValueError('Unconfigured template placeholder')
 return value
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--template',type=Path);p.add_argument('--output',type=Path)
 for k in ['data-root','checkpoint-root','output-root']:p.add_argument('--'+k,type=Path)
 p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  assert expand({'x':['${DATA_ROOT}/a',42]}, {'DATA_ROOT':'/synthetic'})=={'x':['/synthetic/a',42]}
  try:expand('${UNKNOWN}',{});raise AssertionError('Unconfigured placeholder accepted')
  except ValueError:pass
  print(json.dumps({'status':'passed','synthetic_path_expansion_checks':2,'production_SHA_gates_modified':False}));return
 if a.template is None or a.output is None:p.error('--template and --output are required')
 if a.output.exists():raise FileExistsError('Refuse to replace an existing configuration')
 roots={k:getattr(a,k.lower()).resolve() for k in ['DATA_ROOT','CHECKPOINT_ROOT','OUTPUT_ROOT'] if getattr(a,k.lower()) is not None}
 raw=(json.dumps(expand(json.loads(a.template.read_text(encoding='utf-8-sig')),roots),indent=2)+'\n').encode()
 with a.output.open('xb') as f:f.write(raw)
 print(json.dumps({'status':'new_numerical_template_expanded_not_original_production_config','sha256':hashlib.sha256(raw).hexdigest(),'production_SHA_gates_modified':False}))
if __name__=='__main__':main()
