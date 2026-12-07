import numpy as np
from scipy.special import softmax
rng=np.random.default_rng(20261204)
err={}
def record(name,x):err[name]=max(err.get(name,0.),float(np.max(np.abs(x))))
for k in range(1000):
    # binary tree depth 3 with positive branch probabilities, integer edge costs
    q=np.ones(1); past=np.zeros(1); probs=[]; costs=[]; qlevels=[q]; clevels=[past]
    for lev in range(3):
        a=rng.uniform(.05,.95,2**lev); pr=np.stack([a,1-a],1); c=rng.integers(1,15,(2**lev,2)); probs.append(pr); costs.append(c)
        q=(q[:,None]*pr).ravel(); past=(past[:,None]+c).ravel(); qlevels.append(q); clevels.append(past)
    r=rng.integers(0,2,8);r[0]=1;r[-1]=0;u=rng.uniform(.01,.1);p=q@r; z=(q*r)@np.exp(-u*past)/p
    w=1-r+r*np.exp(-u*past)/z; target=q*w
    P=[None]*4; Z=[None]*4;P[3]=r.astype(float);Z[3]=P[3].copy()
    for lev in (2,1,0):
        P[lev]=np.sum(probs[lev]*P[lev+1].reshape(-1,2),axis=1)
        Z[lev]=np.sum(probs[lev]*np.exp(-u*costs[lev])*Z[lev+1].reshape(-1,2),axis=1)
    H=[1-P[l]+np.exp(-u*clevels[l])*Z[l]/z for l in range(4)]
    qnew=np.ones(1)
    for l in range(3):
        pr=probs[l]*H[l+1].reshape(-1,2)/H[l][:,None]
        record('local_normalization',pr.sum(1)-1);qnew=(qnew[:,None]*pr).ravel()
    record('root_H',H[0]-1);record('leaf_measure',qnew-target);record('root_success_mass',qnew@r-p)
    # probability amplitudes and imaginary-time derivative, analytic equality
    qplus=q[r==1]/p; c= past[r==1]; qu=softmax(np.log(qplus)-u*c); mu=qu@c; psi=np.sqrt(qu)
    h=1e-6
    def amp(x):return np.sqrt(softmax(np.log(qplus)-x*c))
    record('amplitude_derivative', (amp(u+h)-amp(u-h))/(2*h)+.5*(c-mu)*psi)
    # low-dimensional softmax parameterization; exact Fisher, damped metric
    n=12;d=5; X=rng.normal(size=(n,d)); th=rng.normal(scale=.3,size=d); q=softmax(X@th); r=rng.integers(0,2,n);r[0]=1;r[-1]=0; c=rng.uniform(0,100,n);p=q@r;mu=(q*r)@c/p
    S=X-q@X; F=(S.T*q)@S; g=(q*r)@S; b=(q*r*(mu-c))@S; A=F+.1*np.eye(d)
    ag=np.linalg.solve(A,g); ab=np.linalg.solve(A,b); lam=g@ab/(g@ag);v=ab-ag*lam
    record('single_constraint',g@v);record('KKT',A@v-b+lam*g)
    grad_mu=(q*r*(c-mu))@S/p; deriv=grad_mu@v;record('cost_identity',deriv+v@A@v/p);assert deriv<=1e-9
    # two independent equality constraints with true success gradient included
    G=np.column_stack([g,rng.normal(size=d)]); AG=np.linalg.solve(A,G); L=np.linalg.solve(G.T@AG,G.T@ab);v2=ab-AG@L
    record('multi_constraint',G.T@v2);record('multi_KKT',A@v2-b+G@L);record('multi_cost_identity',grad_mu@v2+v2@A@v2/p);assert grad_mu@v2<=1e-9
    # finite difference of true p and mu along parameter direction (scaled to avoid cancellation/large steps)
    vunit=v/max(1,np.linalg.norm(v));hh=1e-5
    def stats(t):
        qq=softmax(X@(th+t*vunit));pp=qq@r; return np.array([pp,(qq*r)@c/pp])
    deriv_fd=(stats(hh)-stats(-hh))/(2*hh)
    record('finite_difference_p',deriv_fd[0]);record('finite_difference_cost',deriv_fd[1]-grad_mu@vunit)
for key,val in err.items():print(key, f'{val:.8e}')
assert max(err[k] for k in err if 'finite_difference' not in k and k!='amplitude_derivative')<1e-8
assert err['amplitude_derivative']<1e-6 and err['finite_difference_cost']<1e-6 and err['finite_difference_p']<1e-6
