# float64 exploration of the nine orbits: period, collinear crossings, symmetry, section data
import numpy as np, sys
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve, brentq
ORB={'eight':(0.347117,0.532725,1.),'moth1':(0.464445,0.396060,1.),'moth2':(0.439166,0.452968,1.),'butterfly3':(0.405916,0.230163,1.),
'bumblebee':(0.184278,0.587188,1.),'h9':(0.230257,0.569655,1.),'h10':(0.423263,0.566236,1.),'m97_80':(0.354551,0.586349,97/80),'m31_16':(0.669159,0.793482,31/16)}
KS=dict(eight=3,moth1=8,moth2=14,butterfly3=12,bumblebee=33,h9=24,h10=24,m97_80=8,m31_16=7)
def rhs(t,s,m):
    A=s[0:2];B=s[2:4];p2=s[4:6];p3=s[6:8];C=B-A
    a=A/np.hypot(*A)**3;b=B/np.hypot(*B)**3;c=C/np.hypot(*C)**3
    return np.concatenate([2*p2+p3,p2+(1+1/m)*p3,-a+m*c,-m*b-m*c])
def ini(u,w,m):
    # bodies 1,2 at -+1 with velocity (u,w); body 3 at 0 with velocity -2(u,w)/m : momenta p2=(u,w), p3=-2(u,w)
    return np.array([2,0,1,0,u,w,-2*u,-2*w],float)
def cross(s): return s[0]*s[3]-s[1]*s[2]
def section(s):
    A=s[0:2];r=np.hypot(*A);e=A/r;n=np.array([-e[1],e[0]])
    return np.array([r,s[2:4]@e,s[4:6]@e,s[6:8]@e]),(s[6:8]@n)
def run(u,w,m,ncr,rtol=1e-13):
    s=ini(u,w,m);t=0;out=[(0,s)]
    ev=lambda t,s,m:cross(s)
    ev.terminal=True
    for i in range(ncr):
        # step off the section
        sol=solve_ivp(rhs,(0,1e-3),s,args=(m,),method='DOP853',rtol=rtol,atol=1e-15);s=sol.y[:,-1];t+=1e-3
        sol=solve_ivp(rhs,(0,60),s,args=(m,),method='DOP853',rtol=rtol,atol=1e-15,events=ev);s=sol.y[:,-1];t+=sol.t[-1];out.append((t,s))
    return out
if __name__=='__main__':
    for nm in (sys.argv[1:] or ORB):
        u,w,m=ORB[nm];K=KS[nm];out=run(u,w,m,2*K)
        x0,w0=section(out[0][1]);x1,w1=section(out[-1][1])
        # closest approach along the orbit
        sol=solve_ivp(rhs,(0,out[-1][0]),out[0][1],args=(m,),method='DOP853',rtol=1e-10,atol=1e-12,max_step=.01)
        d=np.min([np.hypot(sol.y[0],sol.y[1]),np.hypot(sol.y[2],sol.y[3]),np.hypot(sol.y[2]-sol.y[0],sol.y[3]-sol.y[1])])
        print('%-10s K=%2d T=%.6f closure %.1e  sign %.0f  min dist %.4f  gaps min/max %.3f/%.3f'%(nm,K,out[-1][0],np.abs(x1-x0).max(),np.sign(w0*w1),d,np.diff([o[0] for o in out]).min(),np.diff([o[0] for o in out]).max()))
