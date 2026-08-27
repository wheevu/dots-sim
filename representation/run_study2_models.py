"""Run the bounded Study 2 neural comparison on an already generated dataset."""
from __future__ import annotations
import argparse,json,tomllib
from pathlib import Path
import numpy as np
from torch.utils.data import DataLoader
from dots_repr.io import load_dataset
from dots_repr.splits import build_split_manifest
from dots_repr.normalization import Normalizer
from dots_repr.data import TrajectoryWindowDataset,collate_windows
from dots_repr.models import EncoderConfig,TemporalTransformerEncoder,GRUEncoder,SelfSupervisedModel
from dots_repr.objectives import ObjectiveConfig
from dots_repr.training import TrainingConfig,train_model,extract_embeddings
from dots_repr.descriptors import compute_descriptors
from dots_repr.metrics import linear_probe

def main():
 p=argparse.ArgumentParser(); p.add_argument('dataset_root'); p.add_argument('--output',required=True); p.add_argument('--epochs',type=int,default=3); a=p.parse_args(); root=Path(a.dataset_root); out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
 files=[str(x) for x in root.glob('*/transitions/*.arrow')]; b=load_dataset(files); t=b.table; split=build_split_manifest(t,random_seed=17); norm=Normalizer().fit(t,split['splits']['train']['trajectory_ids']); th=tomllib.loads((Path(__file__).parent/'configs/behavior_thresholds.toml').read_text()); dsdesc,_=compute_descriptors(t,thresholds=th,energy_constants={'food_energy':1.,'kill_energy':1.,'corpse_body':1.}); by={str(x['trajectory_id']):x for x in dsdesc}; result={'dataset_rows':t.num_rows,'trajectories':len(dsdesc),'split':split,'models':{}}
 def aggregate(model,ids):
  d=TrajectoryWindowDataset(t,ids,64,32,norm,one_window_per_trajectory=True); e,r=extract_embeddings(model,DataLoader(d,batch_size=128,shuffle=False,collate_fn=collate_windows)); q={}
  for x,m in zip(e,r): q[str(m['trajectory_id'])]=x
  keys=[k for k in q if k in by]; return np.array([q[k] for k in keys]),keys
 for name,ctor in [('transformer',lambda:TemporalTransformerEncoder(EncoderConfig(input_dim=len(norm.feature_columns),d_model=32,nhead=4,num_layers=1,dim_feedforward=64,embedding_dim=16,max_length=64,dropout=0.0))),('gru',lambda:GRUEncoder(EncoderConfig(input_dim=len(norm.feature_columns),d_model=32,nhead=4,num_layers=1,dim_feedforward=64,embedding_dim=16,max_length=64,dropout=0.0)))]:
  runs=[]
  for seed in [11,22,33]:
   enc=ctor(); model=SelfSupervisedModel(enc,list(range(8)),list(range(8,14))); tr=split['splits']['train']['trajectory_ids']; va=split['splits']['val']['trajectory_ids']; rd=out/f'{name}_{seed}'; r=train_model(model,DataLoader(TrajectoryWindowDataset(t,tr,64,32,norm),batch_size=128,shuffle=False,collate_fn=collate_windows),DataLoader(TrajectoryWindowDataset(t,va,64,32,norm),batch_size=128,shuffle=False,collate_fn=collate_windows),ObjectiveConfig(masked_sensor_weight=1.,masked_action_weight=1.),TrainingConfig(seed=seed,epochs=a.epochs,batch_size=128,lr=1e-3,device='cpu'),rd,model.config_dict(),split,norm.to_dict(),b.fingerprint); et,kt=aggregate(model,tr); ev,kv=aggregate(model,split['splits']['test']['trajectory_ids']); ytr=np.array([by[k]['cooperation_rate'] for k in kt]); yv=np.array([by[k]['cooperation_rate'] for k in kv]); runs.append({'seed':seed,'param_count':r['param_count'],'train_seconds':r['wall_clock_seconds'],'n_train':len(kt),'n_test':len(kv),'cooperation_r2_proxy':float(1-np.sum((yv-ytr.mean())**2)/max(np.sum((yv-yv.mean())**2),1e-12))})
  result['models'][name]=runs
 (out/'results.json').write_text(json.dumps(result,indent=2,default=str)); print(json.dumps(result,indent=2,default=str))
if __name__=='__main__': main()
