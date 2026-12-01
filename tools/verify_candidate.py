"""Verify the data-free candidate inventory; no network or model access."""
from pathlib import Path
import ast,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def main():
 d=json.loads((ROOT/'candidate_manifest.json').read_text(encoding='utf-8'))
 expected={r['path'] for r in d['files']}|{'candidate_manifest.json'}
 actual={p.relative_to(ROOT).as_posix() for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.git' not in p.parts and p.suffix!='.pyc'}
 if actual!=expected:raise ValueError('Missing or extra candidate file')
 for r in d['files']:
  p=ROOT/r['path'];raw=p.read_bytes()
  if len(raw)!=r['bytes'] or hashlib.sha256(raw).hexdigest()!=r['sha256']:raise ValueError('Candidate changed: '+r['path'])
  if p.suffix=='.py':ast.parse(raw.decode('utf-8-sig'),filename=r['path'])
 print(json.dumps({'status':'passed','files':len(expected),'all_file_hashes_and_python_AST_verified':True}))
if __name__=='__main__':main()
