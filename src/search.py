"""Random search for good parameters of the exponential theorem (only a search: the result is checked by final.py and check/conditions.py).
python search.py ../results/nf_<name>_<n0>.pkl K0 seconds seed ["{start parameters}"]"""
import os, sys, ast, pickle, random, time
from theorem2 import *
mp.prec=100
f=lambda x: mp.nstr(x,5)
def feasible(tw,par,kap,K0,a):
    try: t=Thm2(tw,par,kap,K0,a); return t if t.ok() else None
    except AssertionError: return None
def best_kap(tw,par,K0,a,floor):
    """largest feasible kap >= floor (None if floor itself fails)"""
    good=feasible(tw,par,floor,K0,a)
    if good is None: return None
    lo=floor; hi=floor*2
    while True:
        t=feasible(tw,par,hi,K0,a)
        if t is None: break
        good=t; lo=hi; hi*=2
        if hi>1e6: return good
    while hi/lo>1.01:
        mid=(lo*hi)**.5; t=feasible(tw,par,mid,K0,a)
        if t is None: hi=mid
        else: lo=mid; good=t
    return good
RNG=dict(lam=(.03,2.),g=(.1645,.6),sig=(.1,3.),sf=(.003,.5),se=(.003,.5),vs=(.02,.95),t1=(.5,3e3),Lam=(1.,1e10),cube=(.05,.98),th=(.02,.95),ew=(.003,.8),b=(.01,.9))
def optimise(tw,K0,a,secs,seed=1,par=None):
    rnd=random.Random(seed);t0=time.time();bst=None;it=0;par=dict(DEF,**(par or {}))
    while bst is None and time.time()-t0<secs:                        # find a feasible start
        q=dict(par)
        if it:
            for k in RNG: q[k]=min(RNG[k][1],max(RNG[k][0],q[k]*math.exp(rnd.gauss(0,.8 if k!='Lam' else 2.5))))
        it+=1; t=best_kap(tw,q,K0,a,1e-12)
        if t is not None: bst=(float(t.kap)*q['lam'],q,t)
    n=0;w=.5
    while bst is not None and time.time()-t0<secs:
        q=dict(bst[1]); ks=rnd.sample(list(RNG),rnd.choice((1,1,2,3,5)))
        for k in ks: q[k]=min(RNG[k][1],max(RNG[k][0],q[k]*math.exp(rnd.gauss(0,w))))
        n+=1; t=best_kap(tw,q,K0,a,bst[0]*1.001/q['lam'])
        if t is not None: bst=(float(t.kap)*q['lam'],q,t); w=min(.8,w*1.3)
        else: w=max(.02,w*.985)
    return bst,n

if __name__ == '__main__':
    av = sys.argv; d = pickle.load(open(av[1], 'rb')); tw = Twist(d[0], d[1]); K0 = float(av[2]); par = ast.literal_eval(av[5]) if len(av) > 5 else None
    b, n = optimise(tw, K0, Fr(2, 3), float(av[3]), int(av[4]), par)
    if b is None: print('nothing feasible', av[1], K0); sys.exit()
    v, q, t = b
    print(os.path.basename(av[1]), 'definite', t.definite, 'K0', K0, 'evals', n, 'c', f(v), 'kap', f(t.kap), 'r0', f(t.r0), 'C', f(mp.sqrt(t.R2.at(t.K0)) / t.r0 ** (mpf(1) / 3)), {k: float('%.5g' % x) for k, x in q.items()})
    print('   ', ' | '.join('%s %.3g (%s)' % (k, float(x.at(t.K0)), x.top()) for k, x in sorted(t.Q.items(), key=lambda z: -z[1].at(t.K0))[:5]))
