"""Plot recorded LQR tuning and stress results (no resimulation)."""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def rows(path):
    with path.open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--training",type=Path,default=Path("tuning_results_lqr"))
    p.add_argument("--stress",type=Path,default=Path("robustness_lqr"))
    p.add_argument("--out",type=Path,default=Path("figures_lqr"))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    colors={"original_lqr":"#b85c37","tuned_lqr":"#176b92"}
    fig,ax=plt.subplots(3,2,figsize=(11,8),sharex="col",layout="constrained")
    for j,(regime,rail,force) in enumerate([("nominal",.4,10),("corner",.3,6)]):
        for name,label in [("original_lqr","Original"),("tuned_lqr","Tuned")]:
            r=rows(a.training/"selected_traces"/f"{name}__core__{regime}__A_pilot_000.csv")
            t=[float(x["t_s"]) for x in r]
            ax[0,j].plot(t,[float(x["x_m"]) for x in r],label=label,color=colors[name],lw=1.6)
            ax[1,j].plot(t,np.rad2deg([float(x["wrapped_angle_rad"]) for x in r]),color=colors[name],lw=1.5)
            ax[2,j].plot(t,[float(x["motor_force_N"]) if x["motor_force_N"] else np.nan for x in r],color=colors[name],lw=1.0)
        ax[0,j].axhspan(-.05,.05,color="#83af90",alpha=.15)
        ax[0,j].axhline(rail,color="gray",ls="--",lw=1)
        ax[0,j].axhline(-rail,color="gray",ls="--",lw=1)
        ax[1,j].axhspan(-np.rad2deg(.02),np.rad2deg(.02),color="#83af90",alpha=.15)
        ax[2,j].axhline(force,color="gray",ls=":",lw=1)
        ax[2,j].axhline(-force,color="gray",ls=":",lw=1)
        ax[0,j].set_title(regime.capitalize())
        for aa in ax[:,j]:
            aa.grid(alpha=.2)
            if regime=="corner":aa.axvspan(2,2.05,color="#f2bd60",alpha=.4)
        ax[2,j].set_xlabel("Simulation time (s)")
    ax[0,0].set_ylabel("Cart position (m)");ax[1,0].set_ylabel("Wrapped angle (deg)");ax[2,0].set_ylabel("Motor force (N)")
    ax[0,0].legend(loc="upper right")
    fig.suptitle("Task A: same initial condition, original vs tuned LQR\nInitial x = −0.15 m, θ = +0.10 rad, velocities = 0")
    fig.savefig(a.out/"lqr_matched_trajectories.png",dpi=160);plt.close(fig)
    data=rows(a.stress/"summary.csv")
    fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
    for name,label,color in [("lqr","Original LQR","#b85c37"),("tuned_lqr","Tuned LQR","#176b92")]:
        r=sorted([v for v in data if v["controller"]==name and v["suite"]=="delay"],key=lambda v:int(v["condition"].split("_")[1]))
        ax.plot([5*int(v["condition"].split("_")[1]) for v in r],[float(v["success_pct"]) for v in r],"-o",label=label,color=color,ms=4)
    ax.axvline(45,color="gray",ls="--",label="45 ms target")
    ax.set(xlabel="Actuation delay (ms)",ylabel="Safe success rate (%)",ylim=(-4,104),title="Task A — delay sweep on eight tuning starts")
    ax.grid(alpha=.2);ax.legend()
    fig.savefig(a.out/"lqr_delay_sweep.png",dpi=160);plt.close(fig)
if __name__=="__main__":main()
