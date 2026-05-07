import os
import csv
import numpy as np

ARTIFACTS_DIR = os.path.join(os.getcwd(), 'artifacts')
REPORT_PATH = os.path.join(os.getcwd(), 'src', 'reports', 'final_report.md')


def read_csv(path):
    runs = []
    with open(path, 'r', newline='') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            runs.append([float(x) for x in row])
    return np.array(runs)


def summarize():
    files = [f for f in os.listdir(ARTIFACTS_DIR) if f.endswith('.csv')]
    summary_lines = ['\n## Experiment summary (automatically generated)\n']
    for fn in sorted(files):
        path = os.path.join(ARTIFACTS_DIR, fn)
        runs = read_csv(path)
        if runs.size == 0:
            continue
        # compute mean final-10 reward per run, then across runs
        final10 = runs[:, -10:]
        per_run_final_mean = final10.mean(axis=1)
        mean = per_run_final_mean.mean()
        std = per_run_final_mean.std()
        summary_lines.append(f'- {fn}: mean(final10) = {mean:.3f}, std = {std:.3f}\\n')

    # append to report
    with open(REPORT_PATH, 'a', encoding='utf-8') as f:
        f.writelines(summary_lines)
    print('Summary appended to', REPORT_PATH)


if __name__ == '__main__':
    summarize()
