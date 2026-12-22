"""Generate figures from the recorded, not resimulated, pilot comparisons."""
from pathlib import Path
import csv
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def read_csv(p):
    with p.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--training",type=Path,default=Path("tuning_results_v3"))
    parser.add_argument("--stress",type=Path,default=Path("robustness_v2_v3"))
    parser.add_argument("--out",type=Path,default=Path("figures"))
    a=parser.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    colors={"V2":"#bb4934","V3":"#136f9b"}
    fig,ax=plt.subplots(3,2,figsize=(11,8),sharex="col",layout="constrained")
    for i,(condition,rail,force) in enumerate((("nominal",.4,10),("corner",.3,6))):
        for name in ("V2","V3"):
            rows=read_csv(a.training/"selected_traces"/f"{name}__core__{condition}__B_pilot_000.csv")
            t=np.array([float(r["t_s"]) for r in rows])
            x=np.array([float(r["x_m"]) for r in rows])
            angle=np.rad2deg([float(r["wrapped_angle_rad"]) for r in rows])
            u=np.array([float(r["motor_force_N"]) if r["motor_force_N"] else np.nan for r in rows])
            ax[0,i].plot(t,x,color=colors[name],label=name,lw=1.6)
            ax[1,i].plot(t,angle,color=colors[name],lw=1.5)
            ax[2,i].plot(t,u,color=colors[name],lw=1.2)
            if name=="V2":ax[0,i].plot(t[-1],x[-1],"x",ms=9,mew=2,color=colors[name])
        ax[0,i].axhline(rail,ls="--",color="gray",lw=1,label="Rail")
        ax[0,i].axhline(-rail,ls="--",color="gray",lw=1)
        ax[1,i].axhspan(-np.rad2deg(.05),np.rad2deg(.05),color="#77a889",alpha=.17,label="Angle tolerance")
        ax[2,i].axhline(force,ls=":",color="gray",lw=1)
        ax[2,i].axhline(-force,ls=":",color="gray",lw=1)
        ax[0,i].set_title(condition.capitalize()+f" (rail ±{rail:.2f} m)")
        if condition=="corner":
            for aa in ax[:,i]:aa.axvspan(2,2.05,color="#f2bd60",alpha=.4)
        for aa in ax[:,i]:aa.grid(alpha=.22);aa.set_xlim(0,10)
        ax[2,i].set_xlabel("Simulation time (s)")
    ax[0,0].set_ylabel("Cart position (m)")
    ax[1,0].set_ylabel("Wrapped angle (deg)")
    ax[2,0].set_ylabel("Motor force (N)")
    ax[0,0].legend(loc="upper right",fontsize=9)
    fig.suptitle("Same tuning start: V2 collides; V3 completes swing-up\nInitial x = −0.20 m, θ = π − 0.05 rad, velocities = 0",fontsize=14)
    fig.savefig(a.out/"matched_trajectories.png",dpi=170)
    plt.close(fig)

    rows=read_csv(a.stress/"summary.csv")
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for name,label,color in (("energy","V2",colors["V2"]),("v3","V3",colors["V3"])):
        rail=[r for r in rows if r["controller"]==name and r["suite"]=="rail"]
        rail.sort(key=lambda r:float(r["condition"].split("_")[1][:-1]))
        ax[0].plot([float(r["condition"].split("_")[1][:-1]) for r in rail],[float(r["success_pct"]) for r in rail],"-o",label=label,color=color)
        delays=[r for r in rows if r["controller"]==name and r["suite"]=="delay"]
        delays.sort(key=lambda r:int(r["condition"].split("_")[1]))
        ax[1].plot([5*int(r["condition"].split("_")[1]) for r in delays],[float(r["success_pct"]) for r in delays],"-o",ms=4,label=label,color=color)
    ax[0].set(xlabel="Rail half-length (m)",ylabel="Safe success rate (%)",title="Rail sweep")
    ax[1].set(xlabel="Actuation delay (ms)",title="Delay sweep")
    ax[1].axvline(45,color="gray",ls="--",lw=1,label="Proposed 45 ms target")
    for aa in ax:aa.set_ylim(-4,104);aa.grid(alpha=.25);aa.legend()
    fig.suptitle("Development stress tests — six protocol starts per condition")
    fig.savefig(a.out/"rail_delay_sweeps.png",dpi=170)
    plt.close(fig)

if __name__=="__main__":main()
