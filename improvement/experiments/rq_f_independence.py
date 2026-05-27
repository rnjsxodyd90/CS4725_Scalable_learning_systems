import argparse, sys
from pathlib import Path
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1] / 'src'))

from improvement.src.analysis import grouped_summary, grouped_worst_case, worst_case_maximal_accuracy
from improvement.src.config import TrainConfig
from improvement.src.trainer import run_training
from improvement.src.utils import ensure_dir, save_json

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['mnist','fashion_mnist','kmnist'], default='mnist')
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--seeds', type=int, nargs='+', default=[1,2,3,4,5])
    p.add_argument('--device', default='cpu')
    p.add_argument('--outdir', default='results/rq_f_independence')
    p.add_argument('--f-true-values', type=int, nargs='+', default=[1,2,3,4,5])
    p.add_argument('--arc-fixed-f', type=int, default=3)
    p.add_argument('--attacks', nargs='+', default=['sign_flip','label_flip','mimic','foe_adaptive','alie_adaptive'])
    p.add_argument('--heterogeneity', nargs='+', default=['high','extreme'])
    p.add_argument('--methods', nargs='+', default=['arc_correct','arc_fixed','fa_mad','fa_iqr','fa_gap','fa_cos_mad','none'])
    p.add_argument('--mad-lambda', type=float, default=2.5)
    p.add_argument('--iqr-lambda', type=float, default=1.5)
    p.add_argument('--gap-z', type=float, default=3.0)
    p.add_argument('--min-clip-quantile', type=float, default=0.5)
    return p.parse_args()

def alpha_for(h):
    return 1.0 if h=='moderate' else 0.1 if h=='high' else 0.0 if h=='extreme' else (_ for _ in ()).throw(ValueError(h))

def method_to(m, f_true, fixed):
    if m=='arc_correct': 
        return 'arc', f_true
    if m=='arc_fixed': 
        return 'arc', fixed
    return m, None

def main():
    args = parse_args(); 
    outdir = ensure_dir(args.outdir)
    save_json(vars(args), outdir/'args.json')
    
    all_results=[]
    all_curves=[]
    all_clip=[]
    for seed in args.seeds:
        for f_true in args.f_true_values:
            for heterogeneity in args.heterogeneity:
                for attack in args.attacks:
                    for method in args.methods:
                        clipping, f_arc = method_to(method, f_true, args.arc_fixed_f)
                        cfg = TrainConfig(dataset=args.dataset, heterogeneity=heterogeneity, 
                                          alpha=alpha_for(heterogeneity), attack=attack, 
                                          seed=seed, f_true=f_true, clipping=clipping, 
                                          f_arc=f_arc, steps=args.steps, device=args.device, 
                                          mad_lambda=args.mad_lambda, iqr_lambda=args.iqr_lambda, 
                                          gap_z=args.gap_z, min_clip_quantile=args.min_clip_quantile)
                        
                        result, curve, clip_records = run_training(cfg)
                        result['reported_method'] = method
                        all_results.append(result)
                        run_id = len(all_results) - 1
                        
                        for row in curve: 
                            all_curves.append({
                                'run_id':run_id,
                                'reported_method':method,
                                'dataset':result['dataset'],
                                'heterogeneity':result['heterogeneity'],
                                'attack':result['attack'],
                                'seed':result['seed'],
                                'f_true':result['f_true'],
                                'clipping':result['clipping'],
                                'resolved_f_arc':result['resolved_f_arc'], 
                                **row})
                            
                        for row in clip_records: 
                            all_clip.append({
                                'run_id':run_id,
                                'reported_method':method,
                                'dataset':result['dataset'],
                                'heterogeneity':result['heterogeneity'],
                                'attack':result['attack'],
                                'seed':result['seed'],
                                'f_true':result['f_true'],
                                'clipping':result['clipping'], 
                                **row})
                            
                        pd.DataFrame(all_results).to_csv(outdir/'summary_raw.csv', index=False)
                        pd.DataFrame(all_curves).to_csv(outdir/'learning_curves.csv', index=False)
                        pd.DataFrame(all_clip).to_csv(outdir/'clip_diagnostics.csv', index=False)
    
    summary = pd.DataFrame(all_results)
    grouped = grouped_summary(summary, ['dataset','heterogeneity','attack',
                                        'f_true','reported_method','clipping',
                                        'resolved_f_arc'])
    grouped.to_csv(outdir/'summary_grouped.csv', index=False)

    worst = worst_case_maximal_accuracy(summary, ['dataset','heterogeneity','f_true',
                                                  'seed','reported_method','clipping',
                                                  'resolved_f_arc'])
    worst.to_csv(outdir/'worst_case_maximal_accuracy_per_seed.csv', index=False)
    
    wc_group = grouped_worst_case(worst, ['dataset','heterogeneity','f_true',
                                          'reported_method','clipping','resolved_f_arc'])
    wc_group.to_csv(outdir/'worst_case_maximal_accuracy_grouped.csv', index=False)
    print(wc_group)

if __name__=='__main__': main()
