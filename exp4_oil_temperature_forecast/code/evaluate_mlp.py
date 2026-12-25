import sys,time,json
sys.path.insert(0,'work/pylibs'); sys.path.insert(0,'code')
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(2)
from features import raw_mode_design, poly_design
X=np.load('extracted_student/train_x.npy').astype(np.float32); Y=np.load('extracted_student/train_y.npy').astype(np.float32); XT=np.load('extracted_student/test_x.npy').astype(np.float32); S=np.load('work/split.npz'); tr,va,te=S['tr'],S['va'],S['te']; ym=float(Y[tr].mean()); yc=Y-ym
class MLPraw(nn.Module):
    def __init__(self): super().__init__(); self.net=nn.Sequential(nn.Linear(1008,1024),nn.GELU(),nn.Dropout(.10),nn.Linear(1024,512),nn.GELU(),nn.Dropout(.05),nn.Linear(512,96))
    def forward(self,x): return self.net(x)
class MLPnl(nn.Module):
    def __init__(self): super().__init__(); self.net=nn.Sequential(nn.Linear(3024,512),nn.GELU(),nn.Dropout(.20),nn.Linear(512,256),nn.GELU(),nn.Dropout(.10),nn.Linear(256,96))
    def forward(self,x): return self.net(x)
def predict(model,A,bs=1024):
    model.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(A),bs): out.append(model(torch.from_numpy(A[i:i+bs])).numpy())
    return np.concatenate(out)+ym
def prep(F):
    return F
def scale(F,mu,sd):
    return ((F-mu)/sd).astype(np.float32)
res={}
for name,Cls,design,path in [('mlp_raw',MLPraw,raw_mode_design,'work/mlp_raw_best.pt'),('mlp_poly18',MLPnl,poly_design,'work/mlp_nl_best.pt')]:
    F=design(X); mu=F[tr].mean(0); sd=F[tr].std(0); sd[sd<1e-6]=1; F=scale(F,mu,sd); Ft=scale(design(XT),mu,sd); Fte=scale(design(X)[te],mu,sd); model=Cls(); model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); pv=predict(model,F[va]); ph=predict(model,Fte); pt=predict(model,Ft)
    r={'model':name,'family':'MLP','val_mae':float(np.abs(yc[va]+ym-pv).mean()),'val_rmse':float(np.sqrt(((yc[va]+ym-pv)**2).mean())),'test_mae':float(np.abs(yc[te]+ym-ph).mean()),'test_rmse':float(np.sqrt(((yc[te]+ym-ph)**2).mean()))}
    print(r,flush=True); res[name]=r
    # Test prediction in submission uses train-split-only model; retained for comparison.
    np.savez('work/pred_'+name+'.npz',val=pv,test_trainonly=ph,test=pt)
json.dump(res,open('results/mlp_metrics.json','w'),indent=2)

