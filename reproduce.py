
import sys, pathlib, json
sys.path.insert(0,str(pathlib.Path(__file__).parent/"src"))
import numpy as np
from xva import *
HW=HullWhite(a=0.10,sigma=0.010,r0=0.035); GRID=np.linspace(0,10,41)
BOOK=[Swap(100e6,0.035,0,10,True),Swap(60e6,0.032,0,7,False),Swap(40e6,0.038,2,12,True)]
out={}
un=exposure_profile(HW,BOOK,CSA(threshold=1e18),GRID,40000,seed=42)
col=exposure_profile(HW,BOOK,CSA(threshold=1e6,mta=5e5),GRID,40000,seed=42)
gross=sum(exposure_profile(HW,[t],CSA(threshold=1e18),GRID,40000,seed=42)["ee"] for t in BOOK)
out["peak_ee_netted"]=float(un["ee"].max()); out["peak_ee_gross"]=float(gross.max())
out["netting_benefit_pct"]=float(100*(1-un["ee"].max()/gross.max()))
out["epe"]=un["epe"]; out["peak_pfe95"]=float(un["pfe95"].max()); out["peak_pfe99"]=float(un["pfe99"].max())
out["peak_ee_se"]=float(un["ee_se"].max())
out["cva_uncollateralized"],out["dva"]=cva_dva(un,0.02,0.01)
out["cva_collateralised"]=cva_dva(col,0.02,0.01)[0]
for beta in (-1.0,0.0,1.0):
    out[f"cva_beta_{beta:+.0f}"]=cva_wrong_way(HW,BOOK,CSA(threshold=1e18),GRID,0.02,beta,40000,seed=42)
for n in (5000,20000,80000):
    p=exposure_profile(HW,BOOK,CSA(threshold=1e18),GRID,n,seed=7)
    out[f"peak_ee_n{n}"]=float(p["ee"].max()); out[f"peak_ee_se_n{n}"]=float(p["ee_se"].max())
rates,dfs=simulate(HW,GRID,40000,seed=42)
out["df10_sim"]=float(dfs[-1].mean()); out["df10_curve"]=float(np.exp(-0.35))
pathlib.Path("results/results.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
