"""Like-for-like comparisons: minimax vs doubling ladder, each sized on worst case and on realized infidelity; equal-pulse power-cosine filter (Jo 2026) with and without early abort. Run from the levers work dir (spectra/, writes fair.csv)."""
import json, glob, numpy as np, pandas as pd, sys
sys.path.insert(0,'/home/user/claude_repo/ORNL')
from j1j2.lever_dyadic import delta_star
from j1j2.lever_exact import ea_time
EPS=(1e-2,1e-3,1e-4); rows=[]
for fn in sorted(glob.glob('spectra/*.npz')):
    S=np.load(fn); N=int(S['N']); gt=str(S['gap_target']); W=float(S['W']); D=float(S['gap_singlet'])
    lam=S['E']-S['E'][0]; x=lam/W; meta=json.loads(str(S['meta']))
    bank={k:v for k,v in json.load(open(f'/mnt/project-files/manuscript/levers_exact/bank/bank_N{N}_gap{gt}_singlet.json'))['bank'].items() if k.startswith('mm_nocap_c')}
    F={k:np.prod(np.cos(np.outer(x,np.asarray(d['times']))),axis=1) for k,d in bank.items()}
    t0=np.pi/(W+D); th=t0*D
    lad={}
    for m in range(1,9):
        f=np.ones_like(lam)
        for k in range(m): f*=np.cos(2**k*t0*lam)
        lad[m]=f
    pc=np.cos(t0*lam)   # power-cosine (Jo 2026) with optimal shift and step
    for mt,w in zip(meta,S['trials']):
        if mt['knob']!='singlet': continue
        gam=float(w[0])
        for eps in EPS:
            ds=delta_star(gam,eps)
            def best(fs_times):
                b=None
                for f,Tb in fs_times:
                    for R in range(1,200):
                        a2=f**(2*R); p=w@a2; inf=1-w[0]*a2[0]/p
                        if inf<=eps:
                            v=R*Tb/p
                            if b is None or v<b: b=v
                            break
                return b
            mm_act=best([(F[k],d['T']/W) for k,d in bank.items()])
            # minimax sized on worst case: max_leak^R <= ds  (bank max_leak is |f| max on stop band, f0=1)
            mm_wc=min(int(np.ceil(np.log(ds)/np.log(np.sqrt(d['max_leak']))))*d['T']/W/gam for d in bank.values() if d['max_leak']<1)
            lad_act=best([(lad[m],(2**m-1)*t0) for m in lad])
            lad_wc=min(int(np.ceil(np.log(1/ds)/np.log(2**m*np.sin(th))))*(2**m-1)*t0/gam for m in lad if 2**m*np.sin(th)>1)
            # power cosine: actual (min d) and worst case cos(theta)^d <= ds; with early abort too (each step measured)
            a=pc**2; dd=1; reach=w.copy(); tea=0.0
            while True:
                tea+=t0*reach.sum(); reach=reach*a
                p=reach.sum(); inf=1-reach[0]/p
                if inf<=eps or dd>200000: break
                dd+=1
            pc_act=dd*t0/p; pc_ea=tea/p
            pc_wc=np.ceil(np.log(ds)/np.log(np.cos(th)))*t0/gam
            rows.append(dict(N=N,gap_target=gt,Delta=D,W=W,g=D/W,gamma=gam,eps=eps,mm_act=mm_act,mm_wc=mm_wc,lad_act=lad_act,lad_wc=lad_wc,pc_act=pc_act,pc_wc=pc_wc,pc_ea=pc_ea,pc_d=dd))
pd.DataFrame(rows).to_csv('fair.csv',index=False)
