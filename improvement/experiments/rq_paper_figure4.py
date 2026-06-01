import argparse
from pathlib import Path
import pandas as pd

from improvement.src.analysis import grouped_worst_case, worst_case_maximal_accuracy
from improvement.src.config import TrainConfig
from improvement.src.trainer import run_training
from improvement.src.utils import ensure_dir, save_json

ATTACKS = ['sign_flip', 'label_flip', 'mimic', 'foe_adaptive', 'alie_adaptive']


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', default='mnist', choices=['mnist', 'fashion_mnist', 'kmnist'])
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    p.add_argument('--device', default='cpu')
    p.add_argument('--outdir', default='results/rq_paper_figure4')
    p.add_argument('--panels', nargs='+', default=['a', 'b'], choices=['a', 'b'])
    return p.parse_args()


def cells_for_panel(panel):
    if panel == 'a':
        for hetero_label, alpha in [('low', 0.5), ('high', 0.1), ('extreme', 0.0)]:
            yield (hetero_label, alpha, 1, 11)
    if panel == 'b':
        for f in [1, 2, 3, 5, 7]:
            yield ('low', 0.5, f, 10 + f)


def main():
    args = parse_args()
    outdir = ensure_dir(args.outdir)
    save_json(vars(args), outdir / 'args.json')

    methods = [('cwtm_nnm_noclip', 'none'), ('cwtm_nnm_arc', 'arc')]

    all_results = []
    all_curves = []

    for panel in args.panels:
        for seed in args.seeds:
            for hetero_label, alpha, f_true, n_workers in cells_for_panel(panel):
                for attack in ATTACKS:
                    for method_label, clipping in methods:
                        cfg = TrainConfig(
                            dataset=args.dataset,
                            heterogeneity='extreme' if hetero_label == 'extreme' else 'high',
                            alpha=alpha,
                            attack=attack,
                            seed=seed,
                            n_workers=n_workers,
                            f_true=f_true,
                            clipping=clipping,
                            f_arc=f_true if clipping == 'arc' else None,
                            steps=args.steps,
                            device=args.device,
                        )
                        result, curve, _ = run_training(cfg)
                        result['panel'] = panel
                        result['hetero_label'] = hetero_label
                        result['method_label'] = method_label
                        all_results.append(result)
                        run_id = len(all_results) - 1
                        for row in curve:
                            all_curves.append({
                                'run_id': run_id,
                                'panel': panel,
                                'method_label': method_label,
                                'hetero_label': hetero_label,
                                'seed': seed,
                                'f_true': f_true,
                                'attack': attack,
                                **row,
                            })
                        pd.DataFrame(all_results).to_csv(outdir / 'summary_raw.csv', index=False)
                        pd.DataFrame(all_curves).to_csv(outdir / 'learning_curves.csv', index=False)

    summary = pd.DataFrame(all_results)
    wc = worst_case_maximal_accuracy(
        summary,
        ['panel', 'hetero_label', 'f_true', 'method_label', 'seed'],
    )
    wc.to_csv(outdir / 'worst_case_maximal_accuracy_per_seed.csv', index=False)

    wc_group = grouped_worst_case(
        wc,
        ['panel', 'hetero_label', 'f_true', 'method_label'],
    )
    wc_group.to_csv(outdir / 'worst_case_maximal_accuracy_grouped.csv', index=False)
    print(wc_group)


if __name__ == '__main__':
    main()
