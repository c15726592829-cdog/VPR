"""Post-hoc diagnostic for VPR #42. Stdlib + numpy. No refitting on test questions.

Usage: python fit_cost_check.py PATH_TO_VPR_REPO > check.json
The two low-temperature arms were picked after seeing the original study, so
this cannot be a confirmatory comparison. Only the mixture weights use fit alone.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

commit = '936ceb785fe4f50500037e64d0b748d989629181'
root = Path(sys.argv[1]) / 'validation/RQ03_S3_GEOMETRY_E002_LLMVAR01'
evidence = root / 'export'
def read(path):
    return json.loads(path.read_bytes())
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
files = read(root / 'artifact_manifest.json')['files']
for name in ('fit.json', 'policies.json', 'test.json'):
    assert sha(evidence / name) == files['validation/RQ03_S3_GEOMETRY_E002_LLMVAR01/export/'+name]['sha256']

ds = ('gsm8k', 'math')
def tab(split):
    rows = read(evidence / (split + '.json'))
    lookup = {(r['ds'], r['id'], r['rep'], r['a']): (r['v0'], r['v1'], r['input'] + r['out']) for r in rows}
    assert len(lookup) == len(rows) == {'fit':1024, 'test':3072}[split]
    tables = []
    for d in ds:
        qids = sorted({r['id'] for r in rows if r['ds'] == d})
        tables.append(np.array([[[lookup[d,q,i,a] for a in range(4)] for i in range(2)]
                                for q in qids], dtype=float).mean(1))
    return tables

weights, fit_meta = {}, {}
policies = read(evidence / 'policies.json')
for d, z in zip(ds, tab('fit')):
    fit = z.mean(0)
    c = fit[:,2]
    kl = np.asarray(policies[d]['weights']['KL'])
    assert np.allclose(c, policies[d]['c']) and np.allclose(fit[:,0],policies[d]['s'])
    # Single data set level random choice before observing any answer.
    alpha = ((kl @ c)-c[3])/(c[1]-c[3])
    assert 0 <= alpha <= 1
    simple = np.array([0,alpha,0,1-alpha])
    assert abs(simple @ c - kl @ c) < 1e-10
    weights[d] = np.stack([kl,simple])
    fit_meta[d] = dict(probability_standard_prompt_at_temperature_055=float(alpha),
                       KL=(kl @ fit).tolist(), low_temp=(simple @ fit).tolist())
samples = np.stack([np.einsum('pa,qak->qpk',weights[d],x) for d,x in zip(ds,tab('test'))])
assert samples.shape == (2,192,2,3)
effect = samples[:,:,1,:] - samples[:,:,0,:]
rng = np.random.default_rng(295331153913261361)
draws = sum(y[rng.integers(192,size=(10000,192))].mean(1)/2 for y in effect)
ci = np.quantile(draws,[.025,.975],axis=0)
print(json.dumps(dict(status='POST_HOC_EXPLORATORY_ONLY', commit=commit, columns=['V0_rate','V1_rate','total_tokens'],
    fit=fit_meta, heldout_KL=samples[:,:,0,:].mean((0,1)).tolist(),
    heldout_low_temp=samples[:,:,1,:].mean((0,1)).tolist(),
    low_temp_minus_KL=effect.mean((0,1)).tolist(),
    paired_question_bootstrap_95_lower_upper=ci.tolist(),
    conditional_on_fixed_fit=True, correction_for_model_selection=False),
    indent=2,allow_nan=False))
