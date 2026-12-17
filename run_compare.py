#compare baseline and hybrid results and save charts
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

metrics = ['accuracy', 'precision', 'recall', 'f1']


#read json file
def load(path):
    with open(path) as f:
        return json.load(f)


#build tables and plots
def main():
    base = load('results/baseline_results.json')
    hyb = load('results/hybrid_results.json')

    rows = []
    for split in ['train', 'val', 'test']:
        for name, res, nfeat in [('Baseline NN', base, base['num_features']),
                                 ('Neuro-genetic hybrid', hyb, hyb['num_features_used'])]:
            r = res[split]
            rows.append({'split': split, 'model': name, 'features': nfeat,
                         **{m: round(r[m], 4) for m in metrics}})

    with open('results/comparison.json', 'w') as f:
        json.dump(rows, f, indent=2)

    lines = ['| Split | Model | Features | Accuracy | Precision | Recall | F1 |',
             '|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append('| %s | %s | %d | %.4f | %.4f | %.4f | %.4f |' % (
            r['split'], r['model'], r['features'],
            r['accuracy'], r['precision'], r['recall'], r['f1']))
    table = '\n'.join(lines)
    with open('results/comparison.md', 'w') as f:
        f.write(table + '\n')
    print(table)

    x = np.arange(len(metrics))
    bvals = [base['test'][m] for m in metrics]
    hvals = [hyb['test'][m] for m in metrics]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    w = 0.36
    ax.bar(x - w / 2, bvals, w, label='Baseline NN (30 features)')
    ax.bar(x + w / 2, hvals, w, label='Neuro-genetic hybrid (%d features)' % hyb['num_features_used'])
    for i, (b, h) in enumerate(zip(bvals, hvals)):
        ax.text(i - w / 2, b + 0.004, '%.3f' % b, ha='center', fontsize=8)
        ax.text(i + w / 2, h + 0.004, '%.3f' % h, ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.set_ylim(0.85, 1.02)
    ax.set_ylabel('score')
    ax.set_title('Baseline vs neuro-genetic hybrid, held-out test split')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig('results/compare_test.png', dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(base['history']['trainloss'], label='Baseline train')
    ax.plot(base['history']['valloss'], label='Baseline val')
    ax.plot(hyb['history']['trainloss'], label='Hybrid train')
    ax.plot(hyb['history']['valloss'], label='Hybrid val')
    ax.set_xlabel('epoch')
    ax.set_ylabel('binary cross-entropy loss')
    ax.set_title('Training and validation loss')
    ax.legend()
    fig.tight_layout()
    fig.savefig('results/loss_curves.png', dpi=160)
    plt.close(fig)
    print('wrote results/compare_test.png and results/loss_curves.png')


if __name__ == '__main__':
    main()
