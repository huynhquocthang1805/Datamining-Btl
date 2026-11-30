"""Verify the GPU runs in results/<dataset>/modern_gpu/ before they are used anywhere.

For every run (7 configurations x 3 seeds x 2 datasets):
  1. protocol: the training arguments that define the experiment (split, normalisation,
     window, horizon, loss, optimiser, schedule, ...) equal those of every other model;
  2. test windows: y_true and the window start indices are identical to those of the
     persistence baseline, so paired tests and blending with the CPU models are valid;
  3. metrics: recomputed from test_predictions.npz == metrics.json == the per-run table
     sent earlier (reports/external/modern_gpu_runs_<ds>.csv);
  4. model selection: the saved epoch is the minimum of the validation loss in history.csv
     and training stopped `patience` epochs later (or at the epoch limit);
  5. checkpoint: best.pt loads on a CPU and reproduces the saved test predictions; its
     validation predictions are written next to it (needed for validation-fitted blending).

    python analysis/verify_gpu_runs.py
"""
import json
import numpy as np
import pandas as pd
import torch
from common import ROOT, TAB, run_dirs, load_model
from reliability import predict_split
from tgcn.metrics import horizon_metrics

PROTOCOL = ['seq_len', 'horizon', 'train_ratio', 'val_ratio', 'normalization', 'protocol', 'batch_size', 'lr',
            'lr_schedule', 'weight_decay', 'loss', 'mask_zero', 'raw_loss', 'dropout', 'hidden_dim', 'time_features',
            'profile', 'self_sep', 'no_graph', 'adaptive_graph', 'track_test']
EXT = ROOT / 'reports' / 'external'


def args_of(d):
    return json.loads((d / 'config.json').read_text())['args']


def main():
    torch.set_num_threads(4)
    rows = []
    for ds in ('losloop', 'sztaxi'):
        runs = [r for r in run_dirs(ds) if r['group'] == 'modern_gpu']
        if not runs:
            continue
        ref_args = args_of(ROOT / 'results' / ds / 'main' / 'tgcn' / 'seed_42')
        z = np.load(ROOT / 'results' / ds / 'baselines' / 'naive' / 'test_predictions.npz')
        y_ref, t_ref = z['y_true'], z['time_indices']
        ext = pd.read_csv(EXT / f'modern_gpu_runs_{ds}.csv', encoding='utf-8-sig')
        for r in sorted(runs, key=lambda r: (r['name'], r['seed'])):
            d = r['dir']; m = r['metrics']; a = args_of(d)
            norm = lambda v: False if v is None else v          # flags absent from older configs = off
            diff = [f'{k}: {a.get(k)} ≠ {ref_args.get(k)}' for k in PROTOCOL if norm(a.get(k)) != norm(ref_args.get(k))]
            zz = np.load(d / 'test_predictions.npz')
            same_windows = zz['y_true'].shape == y_ref.shape and np.array_equal(zz['time_indices'], t_ref) \
                and np.allclose(zz['y_true'], y_ref, atol=1e-4)
            sc = horizon_metrics(zz['y_true'], zz['y_pred'], m.get('interval_min', 5 if ds == 'losloop' else 15)
                                 if False else (5 if ds == 'losloop' else 15))
            d_metrics = max(abs(sc['overall'][k] - m['overall'][k]) for k in ('RMSE', 'MAE'))
            d_metrics = max(d_metrics, max(abs(sc['per_horizon'][h]['RMSE'] - m['per_horizon'][h]['RMSE'])
                                           for h in m['per_horizon']))
            e = ext[(ext.config == r['name']) & (ext.seed == r['seed'])]
            d_ext = abs(float(e.RMSE_all.iloc[0]) - m['overall']['RMSE']) if len(e) else np.nan
            h = pd.read_csv(d / 'history.csv')
            best = int(h.epoch[h.val_mse_scaled.idxmin()]); ran = int(h.epoch.max())
            stop_ok = ran == min(best + a['patience'], a['epochs'])
            model, b, cfg = load_model(d)
            with torch.no_grad():
                yt, pt, starts, _ = predict_split(model, b, cfg, 'test')
                yv, pv, _, _ = predict_split(model, b, cfg, 'val')
            d_ckpt = float(np.abs(pt - zz['y_pred']).max())
            np.savez_compressed(d / 'val_predictions.npz', y_true=yv.astype(np.float32), y_pred=pv.astype(np.float32))
            rows.append({'dataset': ds, 'config': r['name'], 'seed': r['seed'], 'device': a.get('device'),
                         'size': a.get('size'), 'residual': a.get('residual'),
                         'protocol_differences': '; '.join(diff) or 'none',
                         'same_test_windows': bool(same_windows),
                         'max|recomputed - metrics.json|': d_metrics, '|metrics.json - table sent|': d_ext,
                         'best_epoch': best, 'epochs_run': ran, 'early_stop_consistent': bool(stop_ok),
                         'best_epoch == summary': best == int(r['summary'].get('best_epoch', -1)),
                         'max|checkpoint on CPU - saved| (mph)': d_ckpt,
                         'test_RMSE': m['overall']['RMSE'],
                         'val_RMSE': float(np.sqrt(((pv - yv) ** 2).mean()))})
            print(ds, r['name'], r['seed'], 'windows', same_windows, f'Δmetrics {d_metrics:.1e}', f'Δckpt {d_ckpt:.1e}',
                  'stop', stop_ok, '|', rows[-1]['protocol_differences'])
    df = pd.DataFrame(rows)
    df.to_csv(TAB / 'gpu_run_verification.csv', index=False)
    print(df.groupby('dataset').agg(runs=('seed', 'size'), windows=('same_test_windows', 'all'),
                                    metrics=('max|recomputed - metrics.json|', 'max'),
                                    table=('|metrics.json - table sent|', 'max'),
                                    stop=('early_stop_consistent', 'all'),
                                    ckpt=('max|checkpoint on CPU - saved| (mph)', 'max')).to_string())


if __name__ == '__main__':
    main()
