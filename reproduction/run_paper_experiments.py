import subprocess
import sys

SCRIPTS = [
    'improvement.experiments.rq_paper_figure2',
    'improvement.experiments.rq_paper_figure3',
    'improvement.experiments.rq_paper_figure4',
]


def main():
    for s in SCRIPTS:
        print('---', s, '---', flush=True)
        rc = subprocess.run([sys.executable, '-m', s]).returncode
        if rc:
            sys.exit(rc)


if __name__ == '__main__':
    main()
