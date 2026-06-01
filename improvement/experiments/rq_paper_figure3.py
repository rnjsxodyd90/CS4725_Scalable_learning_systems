import argparse
from pathlib import Path
import pandas as pd

from improvement.src.config import TrainConfig
from improvement.src.trainer import run_training
from improvement.src.utils import ensure_dir, save_json


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='mnist', choices=['mnist', 'fashion_mnist', 'kmnist'])
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    p.add_argument('--device', default='cpu')
    p.add_argument('--outdir', default='results/rq_paper_figure3')
    return p.parse_args()


def main():
    args = parse_args()
    outdir = ensure_dir(args.outdir)
    save_json(vars(args), outdir / 'args.json')

    all_results = []
    all_curves = []

    hetero_cells = [('low', 0.5), ('high', 0.1), ('extreme', 0.0)]
    method_cells = [
        ('dsgd', 10, 0, 'none'),
        ('cwtm_nnm_noclip', 11, 1, 'none'),
        ('cwtm_nnm_arc', 11, 1, 'arc'),
    ]

    for seed in args.seeds:
        for hetero_label, alpha in hetero_cells:
            for method_label, n_workers, f_true, clipping in method_cells:
                cfg = TrainConfig(
                    dataset=args.dataset,
                    heterogeneity='extreme' if hetero_label == 'extreme' else 'high',
                    alpha=alpha,
                    attack='foe_adaptive',
                    seed=seed,
                    n_workers=n_workers,
                    f_true=f_true,
                    clipping=clipping,
                    f_arc=f_true if clipping == 'arc' else None,
                    steps=args.steps,
                    device=args.device,
                )
                result, curve, _ = run_training(cfg)
                result['method_label'] = method_label
                result['hetero_label'] = hetero_label
                all_results.append(result)
                run_id = len(all_results) - 1
                for row in curve:
                    all_curves.append({
                        'run_id': run_id,
                        'method_label': method_label,
                        'hetero_label': hetero_label,
                        'seed': seed,
                        **row,
                    })
                pd.DataFrame(all_results).to_csv(outdir / 'summary_raw.csv', index=False)
                pd.DataFrame(all_curves).to_csv(outdir / 'learning_curves.csv', index=False)

    print('done')


if __name__ == '__main__':
    main()
