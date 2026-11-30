"""Paired significance tests for the specific questions the paper asks.

Every model enters as the average prediction of its seeds (as everywhere else in the
analysis); A and B are scored on exactly the same test windows. Difference in RMSE with a
95% moving-block bootstrap interval (block = 1 hour) and the Diebold-Mariano p-value on the
per-window squared errors. SZ-taxi: targets equal to 0 (missing) are left out.

    python analysis/paper_tests.py
"""
import numpy as np
import pandas as pd
from common import ROOT, TAB, run_dirs, load_pred
from modern_models import collect, mean_pred, pair_test, per_sample_loss

Q = {
    'losloop': [
        ('Cùng mô hình, khác máy (GPU so với CPU)', 'gpu_gwnet_res', 'gwnet_res'),
        ('Residual trên Graph WaveNet (GPU)', 'gpu_gwnet_res', 'gpu_gwnet'),
        ('Cỡ đầy đủ so với cỡ gọn (Graph WaveNet + res)', 'gpu_gwnet_full_res', 'gpu_gwnet_res'),
        ('Cỡ đầy đủ so với cỡ gọn (STAEformer)', 'gpu_staeformer_full', 'gpu_staeformer'),
        ('STAEformer cỡ đầy đủ so với baseline gốc', 'gpu_staeformer_full', 'tgcn'),
        ('Graph WaveNet + res (GPU) so với baseline gốc', 'gpu_gwnet_res', 'tgcn'),
        ('Graph WaveNet + res (GPU) so với LightGBM', 'gpu_gwnet_res', 'lgbm_best'),
        ('Trộn mới (có thành viên GPU) so với trộn cũ', 'ens:blend_gpu', 'ens:blend'),
        ('Mô hình cuối so với baseline gốc', 'ens:final', 'tgcn'),
    ],
    'sztaxi': [
        ('Graph WaveNet (GPU) so với STID', 'gpu_gwnet', 'stid'),
        ('STAEformer (GPU) so với STID', 'gpu_staeformer', 'stid'),
        ('Residual trên Graph WaveNet (GPU)', 'gpu_gwnet_res', 'gpu_gwnet'),
        ('Cỡ đầy đủ so với cỡ gọn (Graph WaveNet)', 'gpu_gwnet_full', 'gpu_gwnet'),
        ('Graph WaveNet (GPU) so với LightGBM', 'gpu_gwnet', 'lgbm_best'),
        ('Graph WaveNet (GPU) so với baseline gốc', 'gpu_gwnet', 'tgcn'),
        ('Trộn mới (có thành viên GPU) so với trộn cũ', 'ens:blend_gpu', 'ens:blend'),
        ('Mô hình cuối so với baseline gốc', 'ens:final', 'tgcn'),
    ],
}
LABEL = {'gpu_gwnet_res': 'Graph WaveNet + res (GPU)', 'gwnet_res': 'Graph WaveNet + res (CPU)',
         'gpu_gwnet': 'Graph WaveNet (GPU)', 'gpu_gwnet_full_res': 'Graph WaveNet đầy đủ + res (GPU)',
         'gpu_gwnet_full': 'Graph WaveNet đầy đủ (GPU)', 'gpu_staeformer_full': 'STAEformer đầy đủ (GPU)',
         'gpu_staeformer': 'STAEformer (GPU)', 'tgcn': 'T-GCN gốc', 'lgbm_best': 'LightGBM', 'stid': 'STID',
         'ens:blend_gpu': 'Trộn mới', 'ens:blend': 'Trộn cũ', 'ens:final': 'Mô hình cuối'}


def preds(ds, key, by):
    if key.startswith('ens:'):
        tag = key[4:]
        if tag == 'final':
            tag = final_tag(ds)
        f = ROOT / 'results' / ds / 'ensemble' / tag / 'test_predictions.npz'
        return load_pred(f.parent) if f.is_file() else None
    return mean_pred(by[key]) if key in by else None


def final_tag(ds):
    """The blend chosen on validation (2-fold CV RMSE) among the candidates that exist."""
    import json
    best, tag = np.inf, 'blend'
    for t in ('blend', 'blend_gpu'):
        f = ROOT / 'results' / ds / 'ensemble' / t / 'metrics.json'
        if f.is_file():
            v = json.loads(f.read_text()).get('val_RMSE_cv2', np.inf)
            if v < best:
                best, tag = v, t
    return tag


def main():
    for ds, qs in Q.items():
        by = collect(ds)
        mask_zero = ds == 'sztaxi'
        block = 12 if ds == 'losloop' else 4
        rows = []
        for q, a, b in qs:
            pa, pb = preds(ds, a, by), preds(ds, b, by)
            if pa is None or pb is None:
                print('skip', ds, q); continue
            assert np.array_equal(pa[2], pb[2]), 'different test windows'
            la, lb = per_sample_loss(pa[0], pa[1], mask_zero), per_sample_loss(pb[0], pb[1], mask_zero)
            d, lo, hi, p = pair_test(la, lb, block)
            rows.append({'Câu hỏi': q, 'A': LABEL.get(a, a), 'B': LABEL.get(b, b),
                         'RMSE A': float(np.sqrt(la.mean())), 'RMSE B': float(np.sqrt(lb.mean())),
                         'ΔRMSE (A−B)': d, 'CI95_low': lo, 'CI95_high': hi, 'DM_p': p})
        df = pd.DataFrame(rows)
        df.to_csv(TAB / f'paper_tests_{ds}.csv', index=False)
        print(f'== {ds} (final = {final_tag(ds)})\n', df.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
