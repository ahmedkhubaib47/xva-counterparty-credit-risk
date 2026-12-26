
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parents[1]/"src"))
import numpy as np
from xva import *
HW=HullWhite(); GRID=np.linspace(0,10,41)
BOOK=[Swap(100e6,0.035,0,10,True),Swap(60e6,0.032,0,7,False),Swap(40e6,0.038,2,12,True)]
def test_par_swap_zero():
    # par rate on flat 3.5% curve for 10y semiannual
    dates=np.arange(0.5,10.01,0.5); ann=sum(0.5*np.exp(-0.035*d) for d in dates)
    par=(1-np.exp(-0.035*10))/ann
    v=Swap(100e6,par,0,10,True).value(HW,0.0,np.array([0.035]))[0]
    assert abs(v)<1.0
def test_discount_factor_matches_curve():
    rates,dfs=simulate(HW,GRID,40000,seed=1)
    assert abs(dfs[-1].mean()-np.exp(-0.035*10))<0.004
def test_netting_reduces_exposure():
    net=exposure_profile(HW,BOOK,CSA(threshold=1e18),GRID,8000,seed=2)
    gross=sum(exposure_profile(HW,[t],CSA(threshold=1e18),GRID,8000,seed=2)["ee"] for t in BOOK)
    assert net["ee"].max() < gross.max()
def test_collateral_reduces_cva():
    un=exposure_profile(HW,BOOK,CSA(threshold=1e18),GRID,8000,seed=3)
    col=exposure_profile(HW,BOOK,CSA(threshold=0.0),GRID,8000,seed=3)
    assert cva_dva(col,0.02,0.01)[0] < cva_dva(un,0.02,0.01)[0]
def test_cva_increases_with_hazard():
    p=exposure_profile(HW,BOOK,CSA(threshold=1e18),GRID,8000,seed=4)
    assert cva_dva(p,0.04,0.01)[0] > cva_dva(p,0.01,0.01)[0] > 0
def test_wrong_way_direction():
    payer=[Swap(100e6,0.035,0,10,True)]
    wwr=cva_wrong_way(HW,payer,CSA(threshold=1e18),GRID,0.02,1.0,12000,seed=5)
    rwr=cva_wrong_way(HW,payer,CSA(threshold=1e18),GRID,0.02,-1.0,12000,seed=5)
    assert wwr>rwr
def test_exposure_hump_shape():
    p=exposure_profile(HW,[Swap(100e6,0.035,0,10,True)],CSA(threshold=1e18),GRID,12000,seed=6)
    assert p["ee"].max()>p["ee"][0] and p["ee"].max()>p["ee"][-1] and p["pfe95"].max()>p["ee"].max()
