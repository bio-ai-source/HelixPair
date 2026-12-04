"""Rebuild main Figure 8 from the deposited contrast tables."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parents[1]
D=P/"data/occupancy"
TEAL="#00675e";NAVY="#345785";MUTED="#58626a";ORANGE="#a34d23"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8.3,
                     "axes.titlesize":9,"xtick.labelsize":7.3,"ytick.labelsize":7.6,
                     "pdf.fonttype":42,"svg.fonttype":"none","axes.linewidth":.65,
                     "axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":"white"})

def title(ax,key,name):
    ax.set_title(key+"   "+name,loc="left",fontweight="bold",pad=9)
    ax.tick_params(length=3,width=.6)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#e5e8e9",linewidth=.55)
def point(ax,x,y,lo,hi,color,marker="o"):
    ax.errorbar(x,y,xerr=np.array([[x-lo],[hi-x]]),fmt=marker,ms=4.2,color=color,elinewidth=1.1,
                capsize=2.3,capthick=.8,zorder=3)
def main():
    fig=plt.figure(figsize=(7.25,5.2),layout="constrained")
    grid=fig.add_gridspec(2,2,wspace=.085,hspace=.16)
    a,b,c,d=[fig.add_subplot(grid[i,j]) for i,j in [(0,0),(0,1),(1,0),(1,1)]]
    m=pd.read_csv(D/"mutation_summary.csv").query("minimum==50 and offset==0.5").set_index(["rep","component"])
    title(a,"a","Adding E46L to Sox2 K57E")
    for r,dy,color,sym in [(1,.11,NAVY,"o"),(2,-.11,TEAL,"s")]:
        for y,key in enumerate(["interaction","monomers","total"]):
            row=m.loc[r,key]
            point(a,row.estimate,y+dy,row.lower,row.upper,color,sym)
    a.axvline(0,color=MUTED,linewidth=.7);a.set(yticks=[0,1,2],yticklabels=["Interaction","Monomers","Total"],
                                                xlim=(-1.35,2.9),ylim=(-.55,2.85),xlabel="Compressed − canonical change (log units)")
    a.legend(handles=[Line2D([],[],marker="o",ms=4,color=NAVY,ls="",label="R1"),Line2D([],[],marker="s",ms=4,color=TEAL,ls="",label="R2")],
             loc="upper center",ncol=2,frameon=False,fontsize=7,handletextpad=.1,borderaxespad=0)
    t=pd.read_csv(D/"transfer_metrics.csv").query("metric=='direction' and lineage=='all' and subset=='all'").set_index("predictor")
    title(b,"b","Sox and geometry holdout")
    keys=["target_anchored","anchor_only","donor_residual","donor_total"]
    for i,k in enumerate(keys):
        z=t.loc[k];point(b,100*z.estimate,3-i,100*z.lower,100*z.upper,TEAL if i==0 else NAVY)
    b.set(yticks=range(4),yticklabels=["Donor total","Donor interaction","Target monomers","Donor total −\ntarget monomers"],
          xlabel="Correct edit directions (%)",xlim=(36,83),ylim=(-.55,3.55),xticks=[40,50,60,70,80])
    b.axvline(50,color=MUTED,ls="--",linewidth=.8)
    e=pd.read_csv(D/"emsa_transport.csv")
    title(c,"c","Transfer to single-probe EMSA")
    cells=[("Sox15Oct4","A"),("Sox18Oct4","A"),("Sox5Oct4","A"),("Sox5Oct4","B"),("Sox2K57EOct4","B")]
    arr=[]
    for p,panel in cells:
        s=e[(e.pair==p)&e.panel.str.startswith(panel)].set_index("rep")
        arr.append([s.at[1,"coop_log_ratio"],s.at[2,"coop_log_ratio"],s.at[1,"external_log_ratio"]])
    for i,row in enumerate(arr):
        for j,number in enumerate(row):
            c.scatter(j,4-i,s=40,marker="^" if number>0 else "v",color=TEAL if number>0 else ORANGE,linewidths=0)
    c.grid(False)
    c.set(xlim=(-.45,2.45),ylim=(-.5,4.5),xticks=range(3),xticklabels=["Coop R1","Coop R2","EMSA"],
          yticks=range(5),yticklabels=["Sox2 K57E · Nanog","Sox5 · Nanog","Sox5 · ideal","Sox18 · ideal","Sox15 · ideal"])
    c.tick_params(axis="x",length=0)
    c.set_xlabel("▲ compressed preferred     ▼ canonical preferred",fontsize=7.1)
    z=pd.read_csv(D/"chip_estimates.csv").query("layout=='primary' and precision=='primary'").set_index("endpoint")
    title(d,"d","HOXB13 after ERG knockdown")
    for y,k in enumerate(["GSM2537236","GSM2537235","GSM2537234","retention"]):
        v=z.loc[k];point(d,100*v.difference,y,100*v.lower,100*v.upper,TEAL if y==3 else NAVY)
    d.set(yticks=range(4),yticklabels=["siERG 3","siERG 2","siERG 1","Mean"],xlim=(-11,.8),ylim=(-.6,3.6),
          xlabel="Retention difference (percentage points)",xticks=[-10,-8,-6,-4,-2,0])
    d.axvline(0,color=MUTED,linewidth=.7)
    output=P/"latex/figures/fig8_biological_transport.pdf"
    fig.savefig(output,metadata={"Title":"Molecular attribution and transfer","CreationDate":None,"ModDate":None})
    plt.close(fig)
if __name__=="__main__":main()
