"""Statistical core for matched calibration summaries.

The caller must supply participant-level metrics and groups that have already
passed the original identity, label, provenance and input audits. This module
does not perform those audits, train models or supply restricted inputs.
"""
import numpy as np

KS = [1, 3, 7, 14, 21, 30]
METHODS = ['finetune', 'personal_mean', 'frozen_source']
TARGETS = ['SBP', 'DBP', 'Mean']
COUNTS = {1:(86,122339), 3:(86,108141), 7:(69,82547), 14:(52,49400), 21:(45,26224), 30:(16,8189)}


def require(ok, why):
    if not ok: raise ValueError(why)


def paired_bootstrap(matrix,code):
    require(matrix.ndim==3 and matrix.shape[1:]==(3,3) and np.isfinite(matrix).all(),'Invalid bootstrap matrix')
    n=len(matrix)
    rng=np.random.default_rng(np.random.SeedSequence([20261127,code]))
    weights=rng.multinomial(n,np.full(n,1/n),size=2000).astype(np.int32)
    return matrix.mean(axis=0),(weights@matrix.reshape(n,-1)/n).reshape((2000,3,3))


def stats(name,values,groups):
    summary=[]
    for protocol,ks in [('remaining_dates',KS),('fixed22plus',KS[:-1])]:
        for k in ks:
            ids=sorted(s for p,s,b in groups if p==protocol and b==k)
            matrix=np.stack([np.stack([values[(protocol,s,k,m)] for m in METHODS]) for s in ids])
            expected_n,expected_test=COUNTS[k] if protocol=='remaining_dates' else (45,26224)
            require(len(ids)==expected_n and sum(len(groups[(protocol,s,k)]['test']) for s in ids)==expected_test,'Summary coverage mismatch')
            code=100000+k if protocol=='remaining_dates' else 220045
            # Identical multinomial weight stream to the registered ResNet analysis.
            point,boot=paired_bootstrap(matrix,code)
            for j,method in enumerate(METHODS):
                for t,target in enumerate(TARGETS):
                    lo,hi=np.quantile(boot[:,j,t],[.025,.975],method='linear')
                    summary.append({'model':name,'protocol':protocol,'k':k,'n_participants':len(ids),
                                    'n_test_windows':expected_test,'method':method,'target':target,
                                    'estimate':float(point[j,t]),'ci_lower':float(lo),'ci_upper':float(hi)})
            for left,right in [(0,1),(0,2),(1,2)]:
                for t,target in enumerate(TARGETS):
                    paired=boot[:,left,t]-boot[:,right,t]
                    lo,hi=np.quantile(paired,[.025,.975],method='linear')
                    summary.append({'model':name,'protocol':protocol,'k':k,'n_participants':len(ids),
                                    'n_test_windows':expected_test,'contrast':METHODS[left]+' minus '+METHODS[right],
                                    'target':target,'estimate':float(point[left,t]-point[right,t]),
                                    'ci_lower':float(lo),'ci_upper':float(hi)})
    return summary
