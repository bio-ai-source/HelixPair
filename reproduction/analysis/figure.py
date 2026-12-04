"""Draw Supplementary Figure 11 and export its underlying data, including all plotted families."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parents[1];D=P/"data/transfer"
BLUE="#2f5378";TEAL="#00776d";ORANGE="#a44b24";GREY="#59636a"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,"axes.titlesize":9,
                     "xtick.labelsize":7.2,"ytick.labelsize":7.5,"pdf.fonttype":42,
                     "axes.spines.right":False,"axes.spines.top":False,"axes.linewidth":.6})
def title(ax,t):
    ax.set_title(t,loc="left",weight="bold",pad=8);ax.tick_params(length=2.5,width=.6)
def main():
    fig,axes=plt.subplots(2,2,figsize=(7.15,5.25),layout="constrained",gridspec_kw={"wspace":.08,"hspace":.13});a,b,c,d=axes.ravel()
    source=[]
    def add(panel,group,series,x,y,lo=None,hi=None,unit=""):
        source.append(dict(panel=panel,group=group,series=series,x=x,y=y,lower_95=lo,upper_95=hi,unit=unit))
    fac=pd.read_csv(D/"gc_factorial.csv").query("technical_set=='common_three'").set_index(["tf","metric"])
    names=["partner_effect","target_absent","both_sites"]
    title(a,"a   Partner-site disruption")
    for j,(tf,col,mk) in enumerate([("ETS1",BLUE,"o"),("RUNX1",TEAL,"s")]):
        for y,k in enumerate(names):
            r=fac.loc[tf,k];off=(1-2*j)*.12
            a.errorbar(r.estimate,2-y+off,xerr=[[r.estimate-r.lower],[r.upper-r.estimate]],color=col,fmt=mk,ms=4,capsize=2)
            add("S11a",tf,k,y,r.estimate,r.lower,r.upper,"log-fluorescence contrast")
    a.set(yticks=[0,1,2],yticklabels=["Difference","Target site absent","Target site intact"],xlabel="Change in partner response (log units)",xlim=(0,.40),ylim=(-.5,2.72))
    handles=[Line2D([],[],color=col,ls="",marker=mk,ms=4,label=tf) for tf,col,mk in [("ETS1",BLUE,"o"),("RUNX1",TEAL,"s")]]
    a.legend(handles=handles,frameon=False,loc="upper center",fontsize=7,ncol=2,handletextpad=.2,borderaxespad=0)
    raw=pd.read_csv(D/"gc_parent_contrasts.csv.gz").query("spots=='common_three'")
    both=raw.groupby(["component","tf"]).partner_effect.mean().unstack()
    title(b,"b   Reciprocal detection")
    for name,r in both.iterrows():add("S11b",name,"component",r.ETS1,r.RUNX1,unit="log-fluorescence contrast")
    b.scatter(both.ETS1,both.RUNX1,s=4,color=TEAL,alpha=.23,linewidth=0,rasterized=True)
    b.axvline(0,color="#80868a",lw=.55);b.axhline(0,color="#80868a",lw=.55)
    b.set(xlabel="ETS1 readout (log units)",ylabel="RUNX1 readout (log units)")
    m=pd.read_csv(D/"gc_calibration_results.csv").query("split=='A_to_B'").set_index(["tf","method"])
    title(c,"c   Prediction on held-out DNA families")
    for j,(tf,col,mk) in enumerate([("ETS1",BLUE,"o"),("RUNX1",TEAL,"s")]):
        for i,key in enumerate(["direct_response","anchored","train_mean_response"]):
            r=m.loc[tf,key];v=r.mae_or_difference
            c.errorbar(v,2-i+(1-2*j)*.12,xerr=[[v-r.lower],[r.upper-v]],fmt=mk,color=col,ms=4,capsize=2)
            add("S11c",tf,key,i,v,r.lower,r.upper,"mean absolute error (log units)")
    c.set(yticks=[0,1,2],yticklabels=["Training mean","Full correction","Direct response"],ylim=(-.5,2.55),xlim=(.22,.303),
          xlabel="Mean absolute error (log units)",xticks=[.22,.24,.26,.28,.30])
    title(d,"d   Preferred 7-bp configuration")
    q=pd.read_csv(D/"geometry_opportunity.csv").set_index(["cohort","mismatches"])
    cases=[("control_hg19",0),("independent_DHT",0),("control_hg19",1),("independent_DHT",1)]
    for i,case in enumerate(cases):
        r=q.loc[case]
        d.plot(r.observed_windows,3-i+.09,"o",color=BLUE,ms=4)
        d.plot(r.expected_windows,3-i-.09,"D",mfc="white",mec=ORANGE,ms=4)
        add("S11d",str(case),"observed",i,r.observed_windows,unit="windows")
        add("S11d",str(case),"conditional expectation",i,r.expected_windows,unit="windows")
    d.set(yticks=range(4),yticklabels=["DHT · 1-bp mismatch","hg19 · 1-bp mismatch","DHT · exact","hg19 · exact"],
          xlabel="Number of windows",xlim=(-.65,10.3),ylim=(-.45,3.9),xticks=[0,2,4,6,8,10])
    d.legend(handles=[Line2D([],[],marker="o",ms=4,color=BLUE,ls="",label="Observed"),Line2D([],[],marker="D",ms=4,mfc="white",mec=ORANGE,ls="",label="Expected")],
             frameon=False,ncol=2,fontsize=7,loc="upper right",borderaxespad=0,handletextpad=.2)
    for ax in [a,c,d]:ax.set_axisbelow(True);ax.grid(axis="x",lw=.45,color="#dce1e1")
    fig.savefig(P/"latex/figures/figS11_transfer.pdf",dpi=240,metadata={"Title":"Partner-dependent binding and genome sequence opportunity","CreationDate":None,"ModDate":None})
    plt.close(fig);pd.DataFrame(source).to_csv(P/"Source_Data_Supplementary_Figure_11.csv",index=False)
if __name__=="__main__":main()
