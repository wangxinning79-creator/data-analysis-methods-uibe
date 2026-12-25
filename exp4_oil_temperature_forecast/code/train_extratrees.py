import sys,time,json
sys.path.insert(0,'work/pylibs')
import numpy as np, joblib
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
X=np.load('extracted_student/train_x.npy').astype(np.float32); Y=np.load('extracted_student/train_y.npy').astype(np.float32); S=np.load('work/split.npz'); tr,va=S['tr'],S['va']; N=len(X)
e=X[:,:,4].copy(); idx=np.maximum.accumulate(np.where(e!=0,np.arange(168)[None,:],-1),axis=1); E=np.take_along_axis(e,idx,axis=1)
F=np.concatenate([X[:,:,:4],E[:,:,None],X[:,:,5:6]],axis=2).reshape(N,-1)
t=time.time(); model=ExtraTreesRegressor(n_estimators=160,max_features=.35,min_samples_leaf=2,n_jobs=20,random_state=20261221,verbose=0); model.fit(F[tr],Y[tr]); print('fit sec',time.time()-t)
pv=model.predict(F[va]); R=Y[va]-pv; print('ExtraTrees raw_eff val MAE',np.abs(R).mean(),'RMSE',np.sqrt((R**2).mean())); np.savez('work/extratrees_raw_pred.npz',pv=pv)
joblib.dump(model,'work/extratrees_raw.joblib',compress=0)
