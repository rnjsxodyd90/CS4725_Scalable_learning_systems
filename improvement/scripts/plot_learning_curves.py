import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    
    p.add_argument('--curves', required=True)
    p.add_argument('--out', default=None)
    p.add_argument('--filter', nargs='*', default=[])
    
    args = p.parse_args()
    df = pd.read_csv(args.curves)

    for filt in args.filter:
        key, value = filt.split('=', 1)
        try:
            value_cast = float(value)
            df = df[df[key].astype(float) == value_cast]
        except ValueError:
            df = df[df[key].astype(str) == value]

    out = Path(args.out) if args.out else Path(args.curves).with_suffix('.png')
    label_cols=[c for c in ['reported_method','clipping','static_c','resolved_f_arc',
                            'attack','heterogeneity'] if c in df.columns]
    plt.figure(figsize=(10,6))
    
    for keys,group in df.groupby(label_cols):
        if not isinstance(keys, tuple): 
            keys=(keys,)
        label = ', '.join(f'{c}={v}' for c,v in zip(label_cols, keys))
        mean_curve = group.groupby('step')['accuracy'].mean().reset_index()
        plt.plot(mean_curve['step'], mean_curve['accuracy'], label=label)

    plt.xlabel('Step')
    plt.ylabel('Test accuracy')
    plt.title('Learning curves')
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(out,dpi=200)
    print(f'Saved {out}')
    
if __name__=='__main__': main()
