import sys, time
from pathlib import Path
ROOT = Path(r"d:/SEM 5/mppi/FPGA-Accelerated-MPPI-Controller-main")
sys.path.insert(0, str(ROOT/'simulator')); sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.linalg import solve_discrete_are, expm
from cartpole import plant
import mppi.tune_mppi as T
from mppi.mppi import MPPI
wrap = lambda a: (a+np.pi)%(2*np.pi)-np.pi

def lin(params, eps=1e-6):
    A=np.zeros((4,4))
    for j in range(4):
        d=np.zeros(4); d[j]=eps
        A[:,j]=(plant(np.zeros(4)+d,0.,params)-plant(np.zeros(4)-d,0.,params))/(2*eps)
    B=((plant(np.zeros(4),eps,params)-plant(np.zeros(4),-eps,params))/(2*eps)).reshape(4,1)
    return A,B
def zoh(A,B,dt):
    n=A.shape[0]; M=np.zeros((n+1,n+1)); M[:n,:n]=A; M[:n,n:]=B
    E=expm(M*dt); return E[:n,:n],E[:n,n:]

class TermP(MPPI):
    """MPPI with an LQR cost-to-go terminal cost.

    A finite horizon makes the controller myopic about cart position: recentring
    the cart requires first tilting the pole the *wrong* way, which raises cost
    before it lowers it. The terminal quadratic P from the discrete Riccati
    equation supplies the infinite-horizon value of the end state, so a rollout
    that commits to that maneuver is scored on where it ends up, not only on the
    penalty it pays getting there.
    """
    def __init__(self, *a, beta=0.0, p_scale=1.0, **kw):
        super().__init__(*a, **kw)
        self.beta=float(beta); self.p_scale=float(p_scale)
        A,B = lin(self.params); ad,bd = zoh(A,B,self.plan_dt)
        self.P = solve_discrete_are(ad, bd, np.diag(self.Q), np.array([[max(self.R,1e-4)]]))
    def _draw(self):
        w = self.rng.normal(0.,self.noise_sigma,(self.samples,self.horizon))
        if self.beta<=0: return w
        b=self.beta; s=np.sqrt(1-b*b); o=np.empty_like(w); o[:,0]=w[:,0]
        for k in range(1,self.horizon): o[:,k]=b*o[:,k-1]+s*w[:,k]
        return o
    def _roll(self, state, actions):
        x,xd = state[:,0].copy(), state[:,1].copy()
        th,thd = state[:,2].copy(), state[:,3].copy()
        cost=np.zeros(len(x)); h=self.plan_dt/self.inner_steps
        J,ml,Mm,mgl,bx,bth = self.J,self.ml,self.Mm,self.mgl,self.bx,self.bth
        rail=self.x_max-0.02
        def dv(x,xd,th,thd,u):
            s_,c_=np.sin(th),np.cos(th); mlc=ml*c_
            R1=u-bx*xd+ml*thd*thd*s_; R2=mgl*s_-bth*thd; D=Mm*J-mlc*mlc
            return xd,(J*R1-mlc*R2)/D,thd,(Mm*R2-mlc*R1)/D
        for u in actions.T:
            for _ in range(self.inner_steps):
                a1,b1,c1,d1=dv(x,xd,th,thd,u)
                a2,b2,c2,d2=dv(x+.5*h*a1,xd+.5*h*b1,th+.5*h*c1,thd+.5*h*d1,u)
                a3,b3,c3,d3=dv(x+.5*h*a2,xd+.5*h*b2,th+.5*h*c2,thd+.5*h*d2,u)
                a4,b4,c4,d4=dv(x+h*a3,xd+h*b3,th+h*c3,thd+h*d3,u)
                x=x+(h/6)*(a1+2*a2+2*a3+a4); xd=xd+(h/6)*(b1+2*b2+2*b3+b4)
                th=th+(h/6)*(c1+2*c2+2*c3+c4); thd=thd+(h/6)*(d1+2*d2+2*d3+d4)
            thw=wrap(th); ax=np.abs(x)
            cost += (self.q0*x*x+self.q1*xd*xd+self.q2*thw*thw+self.q3*thd*thd+self.R*u*u)
            cost += 2e4*np.maximum(ax-rail,0.)**2 + 1e5*(ax>=self.x_max)
            cost += 2e4*np.maximum(np.abs(thw)-0.5,0.)**2
        f=np.stack([x,xd,wrap(th),thd],-1)
        return cost + self.p_scale*np.einsum('ij,jk,ik->i', f, self.P, f)
    def act(self, y):
        x=np.asarray(y,float).copy(); x[2]=wrap(x[2])
        noise=self._draw()
        cand=np.clip(self.plan[None,:]+noise,-self.F_max,self.F_max)
        costs=self._roll(np.repeat(x[None,:],self.samples,0),cand)
        s=costs-costs.min(); good=s[s<=np.median(s)]
        w=np.exp(np.clip(-s/(max(self.temperature,1e-9)*max(float(good.std()),1e-9)),-80.,0.)); w/=w.sum()
        self.ess=float(1.0/np.sum(w*w))
        self.plan=np.clip(self.plan+w@noise,-self.F_max,self.F_max)
        out=float(self.plan[0]); self._phase+=1
        if self._phase>=self.decim:
            self._phase=0; self.plan[:-1]=self.plan[1:]; self.plan[-1]=0.
        return out

T.MPPI = TermP
starts={'nominal':T.screened_starts(T.NOMINAL),'corner':T.screened_starts(T.CORNER)}
print(f"{'cfg':<44} {'nom':>7} {'cor':>7} {'rail':>5} {'sat%':>6} {'sec':>5}", flush=True)
for ps, beta, H in ((1.0,0.0,40),(1.0,0.9,40),(10.0,0.0,40),(1.0,0.0,75)):
    cfg=dict(Q=(8.,.3,100.,.5), horizon=H, samples=512, noise_sigma=1.0,
             temperature=1.0, plan_dt=.02, R=0.1, beta=beta, p_scale=ps)
    t0=time.time(); row,_=T.evaluate(cfg,'p',starts)
    print(f"P x{ps:<5} beta={beta:<5} H{H:<4}{'':<18} {row['nominal_successes']:>4}/{row['nominal_cases']:<2} "
          f"{row['corner_successes']:>4}/{row['corner_cases']:<2} {row['rail_contacts']:>5} "
          f"{row['nominal_saturation_pct']:>6.2f} {time.time()-t0:>5.0f}", flush=True)
