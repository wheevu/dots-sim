"""Bounded, reproducible Society study using the existing pipeline."""
from __future__ import annotations
import argparse, json, subprocess, tempfile
from pathlib import Path
import numpy as np
from torch.utils.data import DataLoader
from dots_repr.io import load_dataset
from dots_repr.splits import build_split_manifest
from dots_repr.normalization import Normalizer
from dots_repr.data import TrajectoryWindowDataset, collate_windows
from dots_repr.descriptors import compute_descriptors
from dots_repr.models import EncoderConfig, TemporalTransformerEncoder, GRUEncoder, MLPAutoencoder, SelfSupervisedModel
from dots_repr.objectives import ObjectiveConfig
from dots_repr.training import TrainingConfig, train_model, extract_embeddings
from dots_repr.metrics import linear_probe
import tomllib

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',default='study/society-study'); p.add_argument('--seeds',nargs='+',type=int,default=[4101,4102,4103]); p.add_argument('--generations',type=int,default=8); p.add_argument('--n-dots',type=int,default=30); p.add_argument('--n-food',type=int,default=18); p.add_argument('--max-ticks',type=int,default=60); p.add_argument('--epochs',type=int,default=4); args=p.parse_args()
    out=Path(args.output); out.mkdir(parents=True,exist_ok=False); datasets=[]
    root=Path(__file__).resolve().parents[1]
    for seed in args.seeds:
        d=out/f'dataset_seed_{seed}'; datasets.append(d)
        subprocess.run(['julia','--project='+str(root/'trajectory'),str(root/'trajectory/export_trajectories.jl'),'--experiment','society','--seed',str(seed),'--generations',str(args.generations),'--output',str(d),'--n-dots',str(args.n_dots),'--n-food',str(args.n_food),'--max-ticks',str(args.max_ticks)],cwd=root,check=True)
    files=[str(f) for d in datasets for f in sorted((d/'transitions').glob('*.arrow'))]
    bundle=load_dataset(files); table=bundle.table; split=build_split_manifest(table,random_seed=17)
    train_ids=split['splits']['train']['trajectory_ids']; val_ids=split['splits']['val']['trajectory_ids']; test_ids=split['splits']['test']['trajectory_ids']
    norm=Normalizer().fit(table,train_ids)
    with open(Path(__file__).parent/'configs'/'behavior_thresholds.toml','rb') as f: thresholds=tomllib.load(f)
    desc,_=compute_descriptors(table,energy_constants={'food_energy':1.,'kill_energy':1.,'corpse_body':1.},thresholds=thresholds)
    byid={str(d['trajectory_id']):d for d in desc}; targets=[d for d in desc if str(d['trajectory_id']) in {str(x) for x in test_ids}]
    labels=np.array([d['posthoc_label'] if 'posthoc_label' in d else 'other' for d in targets]); y=np.array([d['cooperation_rate'] for d in targets],float)
    results={'dataset':{'seeds':args.seeds,'generations':args.generations,'dots':args.n_dots,'rows':table.num_rows,'trajectories':len(desc),'lineages':len(set((d['seed'],d['lineage']) for d in desc))},'split':split,'models':{}}
    def run_model(name, enc):
        model=SelfSupervisedModel(enc,list(range(8)),list(range(8,14))); ds=TrajectoryWindowDataset(table,train_ids,64,32,norm); va=TrajectoryWindowDataset(table,val_ids,64,32,norm); rd=out/'runs'/name; rd.parent.mkdir(exist_ok=True)
        r=train_model(model,DataLoader(ds,batch_size=32,shuffle=False,collate_fn=collate_windows),DataLoader(va,batch_size=32,shuffle=False,collate_fn=collate_windows),ObjectiveConfig(masked_sensor_weight=1.,masked_action_weight=1.),TrainingConfig(seed=17,epochs=args.epochs,batch_size=32,lr=1e-3,device='cpu'),rd,model.config_dict(),split,norm.to_dict(),bundle.fingerprint)
        def get(ids):
            d=TrajectoryWindowDataset(table,ids,64,32,norm,one_window_per_trajectory=True)
            return extract_embeddings(model,DataLoader(d,batch_size=32,shuffle=False,collate_fn=collate_windows))
        train_emb,train_recs=get(train_ids); emb,recs=get(test_ids)
        agg={};
        for e,rec in zip(emb,recs): agg.setdefault(str(rec['trajectory_id']),[]).append(e)
        ids=[k for k in agg if k in byid]; X=np.array([np.mean(agg[k],axis=0) for k in ids]); yy=np.array([byid[k]['cooperation_rate'] for k in ids]);
        train_agg={};
        for e,rec in zip(train_emb,train_recs): train_agg.setdefault(str(rec['trajectory_id']),[]).append(e)
        ti=[k for k in train_agg if k in byid]; Xt=np.array([np.mean(train_agg[k],axis=0) for k in ti]); yt=np.array([byid[k]['cooperation_rate'] for k in ti])
        probe=linear_probe(Xt, np.array([byid[k]['posthoc_label'] for k in ti]), X, np.array([byid[k]['posthoc_label'] for k in ids])) if len(ti) and len(ids) else {'status':'undefined'}
        results['models'][name]={'param_count':r['param_count'],'train_seconds':r['wall_clock_seconds'],'n_test_trajectories':len(ids),'embedding_mean_norm':float(np.linalg.norm(X,axis=1).mean()) if len(X) else None,'heldout_label_probe':probe}
    for name,enc in [('transformer',TemporalTransformerEncoder(EncoderConfig(input_dim=len(norm.feature_columns),d_model=32,nhead=4,num_layers=1,dim_feedforward=64,embedding_dim=16,max_length=64,dropout=0.0))),('gru',GRUEncoder(EncoderConfig(input_dim=len(norm.feature_columns),d_model=32,nhead=4,num_layers=1,dim_feedforward=64,embedding_dim=16,max_length=64,dropout=0.0)) )]: run_model(name,enc)
    results['descriptor_summary']={'test_trajectory_count':len(targets),'class_counts':{str(k):int(sum(labels==k)) for k in sorted(set(labels))},'cooperation_range':[float(y.min()),float(y.max())] if len(y) else []}
    def safe(x):
        if isinstance(x,dict): return {str(k):safe(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return [safe(v) for v in x]
        return x.item() if hasattr(x,'item') else x
    results=safe(results)
    (out/'results.json').write_text(json.dumps(results,indent=2,default=str))
    print(json.dumps(results,indent=2,default=str))
if __name__=='__main__': main()
