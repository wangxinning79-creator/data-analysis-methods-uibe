import sys,time,json,copy
sys.path.insert(0,'work/pylibs')
import numpy as np, torch, torch.nn as nn
torch.set_num_threads(20); torch.manual_seed(20261221); np.random.seed(20261221)
X=np.load('extracted_student/train_x.npy').astype(np.float32); Y=np.load('extracted_student/train_y.npy').astype(np.float32); S=np.load('work/split.npz'); tr,va=S['tr'],S['va']; N=len(X)
e=X[:,:,4].copy(); idx=np.maximum.accumulate(np.where(e!=0,np.arange(168)[None,:],-1),axis=1); E=np.take_along_axis(e,idx,axis=1)
l,c,d,a,aux=X[:,:,0],X[:,:,1],X[:,:,2],X[:,:,3],X[:,:,5]
arr=[l,c,d,a,E,aux,l*l,l*l*l,l*E,l*l*E,l*c,l*d,d*d,l*l*c,c*aux,c*a,c*d,aux**3]
F=np.stack(arr,axis=2).reshape(N,-1); del arr
mx=F[tr].mean(0); sx=F[tr].std(0); sx[sx<1e-6]=1; F=(F-mx)/sx; ym=float(Y[tr].mean()); Yc=Y-ym
Xt=torch.from_numpy(F[tr]); Yt=torch.from_numpy(Yc[tr]); Xv=torch.from_numpy(F[va]); Yv=Y[va]; D=F.shape[1]; print('dim',D,flush=True)
def predict(model,A,bs=1024):
    model.eval(); out=[]
    with torch.no_grad():
        for i in range(0,len(A),bs): out.append(model(A[i:i+bs]).numpy())
    return np.concatenate(out)+ym
class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(D,512),nn.GELU(),nn.Dropout(.20),nn.Linear(512,256),nn.GELU(),nn.Dropout(.10),nn.Linear(256,96))
    def forward(self,x): return self.net(x)
model=MLP(); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=3e-3); sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,patience=5,factor=.5,min_lr=1e-5); lossfn=nn.L1Loss(); bs=256; best=(999,None,0); t0=time.time(); hist=[]
for ep in range(1,101):
    model.train(); perm=torch.randperm(len(Xt)); tot=0
    for i in range(0,len(Xt),bs):
        idx=perm[i:i+bs]; pred=model(Xt[idx]); loss=lossfn(pred,Yt[idx]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step(); tot+=loss.item()*len(idx)
    trmae=tot/len(Xt); pv=predict(model,Xv); vmae=float(np.abs(pv-Yv).mean()); vrmse=float(np.sqrt(((pv-Yv)**2).mean())); sched.step(vmae); hist.append((ep,trmae,vmae,vrmse))
    if vmae<best[0]: best=(vmae,copy.deepcopy(model.state_dict()),ep); np.savez('work/mlp_nl_pred.npz',pv=pv)
    if ep<=5 or ep%5==0: print(f'ep {ep:03d} train {trmae:.4f} val {vmae:.4f} rmse {vrmse:.4f} lr {opt.param_groups[0]["lr"]:.1e} sec {time.time()-t0:.1f}',flush=True)
    if ep-best[2]>=22: print('early stop'); break
print('BEST ep',best[2],'val MAE',best[0],'sec',time.time()-t0); torch.save(best[1],'work/mlp_nl_best.pt'); json.dump({'hist':hist,'best_val':best[0],'best_ep':best[2]},open('work/mlp_nl_hist.json','w'))
