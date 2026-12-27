"""Protocol-based MPPI tuning. Logs each candidate; tuning starts only, no test starts."""
import argparse, json, time
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'simulator'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'linear_mpc'))
import numpy as np
from scipy.linalg import toeplitz
from scipy.optimize import linprog
from cartpole import DEFAULT_PARAMS
from simulator import simulate, Disturbance
from linear_mpc import linearise_upright, zoh
from mppi import MPPI

DT, DUR, WIN = .005, 5., 1.
NOMINAL = dict(x_max=.4, F_max=10., delay=1, push=0.)
CORNER = dict(x_max=.3, F_max=6., delay=3, push=4.)
TUNE = [(x, th) for th in (.1,-.1,.2,-.2) for x in (-.15,.15)]

def feasible(x0, th0, xmax, fmax):
    nh=400; A,B=linearise_upright(DEFAULT_PARAMS); ad,bd=zoh(A,B,DT)
    resp=np.zeros((nh+1,4)); free=np.zeros((nh+1,4)); v=bd.copy(); s=np.array([x0,0,th0,0.])
    for k in range(nh+1): resp[k],free[k]=v,s; v,s=ad@v,ad@s
    G=np.tril(toeplitz(resp[:nh,0])); AN=np.column_stack([resp[nh-1-j] for j in range(nh)])
    box=np.array([.02,.05,.005,.05]); A_ub=np.vstack([G,-G,AN,-AN]); b=np.r_[xmax-.03-free[1:,0],xmax-.03+free[1:,0],box-free[nh],box+free[nh]]
    r=linprog(np.zeros(nh),A_ub=A_ub,b_ub=b,bounds=[(-.8*fmax,.8*fmax)]*nh,method='highs')
    return r.status==0

def starts(setting):
    return [(x,t) for x,t in TUNE if setting is NOMINAL or feasible(x,t,setting['x_max'],setting['F_max'])]

def evaluate(c, tag, logfile):
    result={}
    for name,st in [('nominal',NOMINAL),('corner',CORNER)]:
        p=dict(DEFAULT_PARAMS,x_max=st['x_max'],F_max=st['F_max']); rows=[]
        for x,th in starts(st):
            ctrl=MPPI(p,**c,seed=0); d=Disturbance(2.,st['push'],.05) if st['push'] else None
            t,X,F,info=simulate([x,0,th,0],ctrl,p,DUR,DT,delay_steps=st['delay'],disturbance=d)
            contact=info['contact_time'] is not None; tail=X[max(0,len(X)-201):]
            rows.append(dict(ok=not contact and np.max(np.abs(tail[:,2]))<.02 and np.max(np.abs(tail[:,0]))<.05,
                             contact=contact,sat=float(np.mean(np.abs(info['raw_cmds'])>=p['F_max']-1e-6)),
                             settle=float(t[-1])))
        result[name]=dict(n=len(rows),success=float(np.mean([r['ok'] for r in rows])),sat=float(np.mean([r['sat'] for r in rows])),contacts=sum(r['contact'] for r in rows))
    rec=dict(tag=tag,candidate=c,nominal=result['nominal'],corner=result['corner'],primary=min(result['nominal']['success'],result['corner']['success']))
    with open(logfile,'a') as f: f.write(json.dumps(rec)+'\n')
    print(tag,rec['primary'],result,flush=True); return rec

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--budget',type=int,default=12); ap.add_argument('--log',default='mppi_tune_log.jsonl'); ap.add_argument('--out',default='mppi_tuned.json'); a=ap.parse_args()
    candidates=[]
    for h in (20,30,40):
      for sig in (1.,2.,3.):
       for temp in (0.5,1.): candidates.append(dict(horizon=h,samples=128,temperature=temp,noise_sigma=sig))
    budget=min(60,max(1,a.budget)); recs=[]
    for i,c in enumerate(candidates[:budget]): recs.append(evaluate(c,f'grid_{i+1}',a.log))
    best=max(recs,key=lambda r:(r['primary'],-r['nominal']['sat']))
    json.dump(dict(controller='MPPI',params=best['candidate'],protocol='tuning_protocol.md',candidates_evaluated=len(recs),nominal=best['nominal'],corner=best['corner'],test_set='NOT RUN'),open(a.out,'w'),indent=2)
    print('CHOSEN',best['candidate'],'saved',a.out)
if __name__=='__main__': main()
