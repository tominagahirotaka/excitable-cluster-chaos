"""Independent fixed-step check of reduced trajectories, an unprojected collective
tangent and every physical internal block of Paper123. Run at project root with
python3 scripts/paper123_variational_check.py [--case census|s8]. No input files changed.
Numba, numpy. Coefficients per Eqs. (1), (4), (5), with the two offsets in S6 B.
"""
from pathlib import Path
import numpy as np
from numba import njit
D=Path('analysis/paper123_n100_census')
@njit
def deriv(s,out,p,e,K,offset):
    m=p.size
    mean=0.
    tangent_mean=0.
    for a in range(m):
        i=2*a
        x=s[i]
        if offset and (a==1 or a==3):
            x+=s[i-2]
        mean+=p[a]*x
        tangent_mean+=p[a]*s[4*m+i]
    for a in range(m):
        i=2*a
        x,y=s[i],s[i+1]
        if offset and (a==1 or a==3):
            b=s[i-2]
            out[i]=((1-b*b-b*x-x*x/3)*x-y)/e-K*x
            out[i+1]=e*(x-.5*y)
            x+=b
        else:
            out[i]=((1-x*x/3)*x-y)/e+K*(mean-x)
            out[i+1]=e*(x+.7-.5*y)
        # Both types of tangent are in absolute coordinates, even for offset state variables.
        for j in (i+2*m,i+4*m):
            out[j]=((1-x*x)*s[j]-s[j+1])/e-K*s[j]
            out[j+1]=e*(s[j]-.5*s[j+1])
        out[i+4*m]+=K*tangent_mean

@njit
def integrate(u,p,e,K,offset,step,T):
    m=len(p)
    h=1./step
    v=np.zeros(6*m)
    v[:2*m]=u
    for i in range(m):
        v[2*m+2*i]=1.
        v[4*m+2*i]=1./np.sqrt(m)
    k1,k2,k3,k4,w=[np.empty_like(v) for i in range(5)]
    logs=np.zeros(m+1)
    results=np.zeros((T//10000,m+1))
    crossings=np.zeros((T//3+1,2*m+1))
    nc=0
    mins=np.array([1e4,1e4])
    for n in range(1,step*T+1):
        deriv(v,k1,p,e,K,offset)
        for i in range(6*m): w[i]=v[i]+h*.5*k1[i]
        deriv(w,k2,p,e,K,offset)
        for i in range(6*m): w[i]=v[i]+h*.5*k2[i]
        deriv(w,k3,p,e,K,offset)
        for i in range(6*m): w[i]=v[i]+h*k3[i]
        deriv(w,k4,p,e,K,offset)
        for i in range(6*m): w[i]=v[i]+(h/6)*(k1[i]+2*(k2[i]+k3[i])+k4[i])
        if v[0]<0. and w[0]>=0.:
            # Cubic Hermite interpolation using endpoint derivatives
            deriv(w,k2,p,e,K,offset)
            a=-v[0]/(w[0]-v[0])
            for it in range(4):
                b=1-a
                val=(1+2*a)*b*b*v[0]+a*b*b*h*k1[0]+(1+2*b)*a*a*w[0]-b*a*a*h*k2[0]
                a-=val/(w[0]-v[0])
            b=1-a
            crossings[nc,0]=(n-1+a)*h
            for i in range(2*m):
                crossings[nc,i+1]=(1+2*a)*b*b*v[i]+a*b*b*h*k1[i]+(1+2*b)*a*a*w[i]-b*a*a*h*k2[i]
            nc+=1
        v,w=w,v
        if offset:
            mins[0]=min(mins[0],max(abs(v[2]),abs(v[3])))
            mins[1]=min(mins[1],max(abs(v[6]),abs(v[7])))
        if n%step==0:
            for a in range(m+1):
                i=2*m+2*a
                end=i+2 if a<m else 6*m
                mag=0.
                for j in range(i,end): mag+=v[j]*v[j]
                mag=np.sqrt(mag)
                for j in range(i,end): v[j]/=mag
                logs[a]+=np.log(mag)
            if n%(step*10000)==0:
                results[n//(step*10000)-1]=logs/10000
                logs[:]=0.
    return results,crossings[:nc],mins

def check(name,u,sizes,e,K,offset,step,T):
    p=np.array(sizes)/sum(sizes)
    res,c,mins=integrate(u,p,e,K,offset,step,T)
    avg=res.mean(0)
    print(name,'h',1/step,'T',T,'eps, K',e,K,'order',list(map(int,sizes)),flush=True)
    print(' internal by group (exclude singletons)',np.where(np.array(sizes)>1,avg[:-1],np.nan),'collective',avg[-1])
    print(' largest physical internal',max(avg[:-1][np.array(sizes)>1]),'crossings',len(c))
    if offset:
        print(' min over steps (d12, d5)',mins,'log10 contraction per 19947.6',avg[:-1]*19947.6/np.log(10))
        y=c[:,1:]
        L=827
        dif=y[1+L:-1]-y[1:-1-L]
        vel=(y[2:-L]-y[:-2-L])/2
        phi=np.sum(dif*vel,axis=1)/np.sum(vel**2,axis=1)
        print(' 827-crossing elapsed time',np.median(c[L:,0]-c[:-L,0]),'phase drift (quartiles)',np.percentile(phi,[25,50,75]))
    if name in ('7634','0_c6_r10','31','36','1577'):
        print(' 10000-unit collective',res[:,-1], 'internal for least stable member group',res[:,np.argmax(np.where(np.array(sizes)>1,avg[:-1],-np.inf))])
    print(flush=True)

def check_s8():
    start=np.load('analysis/paper123_run88_po/offset_sections.npz')['y'][1332]
    for step in (400,800):
        check('S8',start,[125,12,127,5,131],.2,-4.5,True,step,80000)

def check_census():
    import json
    from paper123_paths import ensemble
    rows=json.loads(ensemble("nz0_100").read_text())
    r=next(r for f in D.glob('c*_*.json') for r in json.loads(f.read_text()) if r['index']==1577)
    s=np.array([c[2] for c in rows[1577]['centroids']])
    v=np.array(r['state']).reshape(2,-1).T.ravel()
    check('1577',v,s,r['eps'],r['epsK']/r['eps'],False,400,20000)
    for name in ['31','36','0_c6_r10','7634','3326_long','3376_long','3849_long']:
        a=np.load(D/f'torus_{name}.npz')
        v=a['end'].reshape(2,-1).T.ravel()
        for step in ([200,400] if name in ['31','0_c6_r10','7634'] else [400]):
            check(name,v,a['sizes'],float(a['eps']),float(a['K']),False,step,100000 if name=='7634' else 50000)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=["s8", "census", "both"], default="both",
                        help="s8 for switching, census for chaos, both for the combined project")
    case = parser.parse_args().case
    if case in ("s8", "both"):
        check_s8()
    if case in ("census", "both"):
        check_census()
