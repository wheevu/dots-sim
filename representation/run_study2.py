"""Generate and evaluate the frozen Study 2 Society matrix."""
from __future__ import annotations
import argparse, json, subprocess, tomllib
from pathlib import Path
import numpy as np
from dots_repr.io import load_dataset
from dots_repr.descriptors import compute_descriptors

def main():
    p=argparse.ArgumentParser(); p.add_argument('--output',default='study/society-study2'); p.add_argument('--matrix',default='configs/study2_matrix.toml'); args=p.parse_args()
    root=Path(__file__).resolve().parent; repo=root.parent; matrix=tomllib.loads(Path(args.matrix).read_text()); out=Path(args.output); out.mkdir(parents=True,exist_ok=False)
    files=[]; run_records=[]; scenario_events={}
    for si,scenario in enumerate(matrix['scenario']):
        for j in range(matrix['seeds_per_family']):
            seed=6000+si*100+j; d=out/f"{scenario['name']}_seed_{seed}"
            cmd=['julia','--project='+str(repo/'trajectory'),str(repo/'trajectory/export_trajectories.jl'),'--experiment','society','--seed',str(seed),'--generations',str(matrix['generations']),'--output',str(d),'--n-dots',str(matrix['n_dots']),'--n-food',str(matrix['n_food']),'--max-ticks',str(matrix['max_ticks'])]
            for key,flag in [('social_radius','--social-radius'),('social_bonus','--social-bonus'),('social_steal','--social-steal'),('social_reward','--social-reward'),('comm_bonus','--comm-bonus')]: cmd += [flag,str(scenario[key])]
            subprocess.run(cmd,cwd=repo,check=True); run_files=sorted(str(x) for x in (d/'transitions').glob('*.arrow')); files += run_files
            rt=load_dataset(run_files).table
            scenario_events.setdefault(scenario['name'],{c:0.0 for c in ['cooperation_interactions','defection_interactions','deception_interactions','attacks_attempted']})
            for c in scenario_events[scenario['name']]: scenario_events[scenario['name']][c]+=float(np.sum(rt[c].to_numpy()))
            run_records.append({'scenario':scenario['name'],'seed':seed,'dataset':str(d)})
    table=load_dataset(files).table
    thresholds=tomllib.loads((root/'configs/behavior_thresholds.toml').read_text())
    desc,_=compute_descriptors(table,energy_constants={'food_energy':1.,'kill_energy':1.,'corpse_body':1.},thresholds=thresholds)
    event_cols=['cooperation_interactions','defection_interactions','deception_interactions','attacks_attempted']
    summary={'matrix':matrix,'runs':run_records,'rows':table.num_rows,'trajectories':len(desc),'seeds':sorted(set(r['seed'] for r in run_records)),'lineages':len(set((d['seed'],d['lineage']) for d in desc)),'events':{c:float(np.sum(table[c].to_numpy())) for c in event_cols},'scenario_events':scenario_events,'labels':{},'trajectory_lengths':{'mean':float(np.mean([d['observed_steps'] for d in desc])),'min':int(min(d['observed_steps'] for d in desc)),'max':int(max(d['observed_steps'] for d in desc))}}
    summary['labels']={str(k):sum(1 for d in desc if d.get('posthoc_label')==k) for k in sorted(set(d.get('posthoc_label','other') for d in desc))}
    (out/'dataset_diagnostics.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
