"""Every model against the original baseline (T-GCN), in one table per dataset.

Two ways of scoring, two baselines:
  * strict protocol (ours: 70/10/20, epoch chosen on validation, 3 seeds), errors at each
    step -> baseline = our reproduction of the original T-GCN (mean of 3 seeds);
  * the paper's way ("15/30/45/60 min" = errors pooled over steps 1..k) -> baseline =
    T-GCN as printed in Table 1 of Zhao et al. (2019).
Runs made on the user's GPU (reports/external/) enter through their per-step errors; their
pooled metrics are derived exactly by analysis/gpu_results.py.

    python analysis/gpu_results.py && python analysis/baseline_compare.py
"""
import json
import numpy as np
import pandas as pd
from common import ROOT, TAB, PAPER, run_dirs, val_rmse, load_pred

EXT = ROOT / 'reports' / 'external'
STEP_MIN = {'losloop': (5, 15, 30, 60), 'sztaxi': (15, 30, 45, 60)}
CUM_MIN = (15, 30, 45, 60)

# key, label, kind, source, shown in the summary tables at the top of the report
ENTRIES = {
    'losloop': [
        ('paper_tgcn', 'T-GCN — số trong bài báo', 'paper', 'tgcn', 1),
        ('paper_gru', 'GRU — số trong bài báo', 'paper', 'gru', 1),
        ('naive', 'Persistence (giữ giá trị cuối)', 'local', (('baselines',), 'naive'), 1),
        ('linear', 'Hồi quy tuyến tính', 'local', (('baselines',), 'linear'), 0),
        ('gcn', 'GCN', 'local', (('main',), 'gcn'), 0),
        ('gru', 'GRU', 'local', (('main',), 'gru'), 1),
        ('tgcn', 'T-GCN gốc (tái lập)', 'local', (('main',), 'tgcn'), 1),
        ('tgcn_selfsep', 'T-GCN tách self/láng giềng', 'local', (('improve', 'variants'), 'tgcn_selfsep'), 1),
        ('gru_res_time', 'GRU-RT (residual + giờ)', 'local', (('improve',), 'gru_res_time'), 1),
        ('ens_gru_res_time', 'Ensemble GRU-RT (3 seed)', 'ens', 'gru_res_time', 1),
        ('stid', 'STID', 'local', (('modern',), 'stid'), 1),
        ('dcrnn_res', 'DCRNN-lite + residual (1 seed)', 'local', (('modern',), 'dcrnn_res'), 1),
        ('gwnet_res', 'Graph WaveNet + residual (CPU)', 'local', (('modern',), 'gwnet_res'), 1),
        ('gpu_gwnet_res', 'Graph WaveNet + residual (GPU)', 'gpu', 'gwnet_res', 1),
        ('gpu_gwnet_full_res', 'Graph WaveNet + residual, cỡ đầy đủ (GPU)', 'gpu', 'gwnet_full_res', 1),
        ('gpu_staeformer_full', 'STAEformer cỡ đầy đủ (GPU)', 'gpu', 'staeformer_full', 1),
        ('lgbm_best', 'LightGBM v2 (đặc trưng KG–TG)', 'local', (('modern',), 'lgbm_best'), 1),
        ('blend', 'Trộn theo tầm cũ (chỉ CPU)', 'ens', 'blend', 0),
        ('final', 'FINAL', 'ens', 'final', 1),
    ],
    'sztaxi': [
        ('paper_tgcn', 'T-GCN — số trong bài báo', 'paper', 'tgcn', 1),
        ('paper_gru', 'GRU — số trong bài báo', 'paper', 'gru', 1),
        ('naive', 'Persistence (giữ giá trị cuối)', 'local', (('baselines',), 'naive'), 1),
        ('ha_window', 'HA (TB 12 bước đầu vào)', 'local', (('baselines',), 'ha_window'), 1),
        ('gru', 'GRU', 'local', (('main',), 'gru'), 1),
        ('tgcn', 'T-GCN gốc (tái lập)', 'local', (('main',), 'tgcn'), 1),
        ('gru_rtp', 'GRU-RTP (+ hồ sơ giờ)', 'local', (('modern',), 'gru_rtp'), 0),
        ('stid', 'STID (CPU)', 'local', (('modern',), 'stid'), 1),
        ('gpu_gwnet', 'Graph WaveNet (GPU)', 'gpu', 'gwnet', 1),
        ('gpu_gwnet_full', 'Graph WaveNet cỡ đầy đủ (GPU)', 'gpu', 'gwnet_full', 1),
        ('gpu_staeformer', 'STAEformer (GPU)', 'gpu', 'staeformer', 1),
        ('lgbm_best', 'LightGBM v2 (đặc trưng KG–TG)', 'local', (('modern',), 'lgbm_best'), 1),
        ('blend', 'Trộn theo tầm cũ (chỉ CPU)', 'ens', 'blend', 0),
        ('final', 'FINAL', 'ens', 'final', 1),
    ],
}


def agg(rows):
    """mean (and sample sd if > 1 run) of every metric."""
    d = pd.DataFrame(rows)
    out = d.mean(numeric_only=True).to_dict()
    for c in ('RMSE', 'MAE', 'RMSE_nz', 'MAE_nz'):
        if c in d:
            out[c + '_sd'] = d[c].std(ddof=1) if len(d) > 1 else np.nan
    out['n'] = len(d)
    return out


def from_metrics(m, ds):
    r = {'RMSE': m['overall']['RMSE'], 'MAE': m['overall']['MAE']}
    for k in STEP_MIN[ds]:
        r[f's{k}_RMSE'] = m['per_horizon'][f'{k}min']['RMSE']; r[f's{k}_MAE'] = m['per_horizon'][f'{k}min']['MAE']
    for k in CUM_MIN:
        c = m['cumulative'][f'{k}min']
        r.update({f'c{k}_RMSE': c['RMSE'], f'c{k}_MAE': c['MAE'], f'c{k}_Acc': c['Accuracy'], f'c{k}_R2': c['R2']})
    if 'masked_nonzero' in m:
        z = m['masked_nonzero']
        r.update({'RMSE_nz': z['overall']['RMSE'], 'MAE_nz': z['overall']['MAE']})
        for k in STEP_MIN[ds]:
            r[f'nz{k}_RMSE'] = z['per_horizon'][f'{k}min']['RMSE']; r[f'nz{k}_MAE'] = z['per_horizon'][f'{k}min']['MAE']
    return r


def local(ds, groups, name):
    rs = [r for r in run_dirs(ds) if r['group'] in groups and r['name'] == name]
    if not rs:
        return None
    rows = []
    for r in rs:
        x = from_metrics(r['metrics'], ds)
        if name.startswith('lgbm'):
            x['val_RMSE'] = json.loads((r['dir'] / 'training_summary.json').read_text())['val_rmse_raw']
        elif r['group'] != 'baselines':
            x['val_RMSE'] = val_rmse(r['dir'], r['metrics'].get('best_epoch'))
        rows.append(x)
    return agg(rows)


SHORT = {'lgbm_best': 'LightGBM', 'gwnet_res': 'Graph WaveNet-res', 'gru_res_time': 'GRU-RT', 'tgcn_rtsp': 'T-GCN-RTSP',
         'gru_rtp': 'GRU-RTP', 'stid_res': 'STID-res', 'stid': 'STID', 'gru': 'GRU', 'gpu_gwnet_res': 'Graph WaveNet-res (GPU)',
         'gpu_gwnet': 'Graph WaveNet (GPU)', 'gpu_gwnet_full_res': 'Graph WaveNet đầy đủ-res (GPU)',
         'gpu_gwnet_full': 'Graph WaveNet đầy đủ (GPU)', 'gpu_staeformer': 'STAEformer (GPU)',
         'gpu_staeformer_full': 'STAEformer đầy đủ (GPU)'}


def ensemble(ds, tag):
    t = final_tag(ds) if tag == 'final' else tag
    f = ROOT / 'results' / ds / 'ensemble' / t / 'metrics.json'
    if not f.is_file():
        return None
    m = json.loads(f.read_text())
    x = from_metrics(m, ds)
    x['n'] = 1
    if tag == 'final':        # name the chosen blend by its members with a non-zero weight
        w = np.array(m['weights_per_horizon']).mean(0)
        mem = [SHORT.get(k, k) for k, wi in sorted(zip(m['members'], w), key=lambda z: -z[1]) if wi >= 0.005]
        x['label'] = 'Mô hình cuối: trộn theo tầm' + (' (có thành viên GPU)' if t == 'blend_gpu' else '')
        x['members_text'] = ' + '.join(mem)
        x['tag'] = t
    return x


def gpu(ds, cfg):
    """GPU runs: from their result folders when present (full metrics incl. targets != 0 per
    step), otherwise from the per-run table the user sent (reports/external)."""
    if any(r['group'] == 'modern_gpu' and r['name'] == cfg for r in run_dirs(ds)):
        return local(ds, ('modern_gpu',), cfg)
    f = EXT / f'modern_gpu_runs_{ds}.csv'
    if not f.is_file():
        return None
    runs = pd.read_csv(f, encoding='utf-8-sig')
    cum = pd.read_csv(TAB / f'modern_gpu_cumulative_{ds}.csv')
    runs = runs[runs.config == cfg].merge(cum, on=['config', 'seed'])
    rows = []
    for _, r in runs.iterrows():
        x = {'RMSE': r.RMSE_all, 'MAE': r.MAE_all}
        for k in STEP_MIN[ds]:
            x[f's{k}_RMSE'] = r[f'RMSE_{k}min']; x[f's{k}_MAE'] = r[f'MAE_{k}min']
        for k in CUM_MIN:
            x.update({f'c{k}_RMSE': r[f'RMSE_cum{k}'], f'c{k}_MAE': r[f'MAE_cum{k}'],
                      f'c{k}_Acc': r[f'Accuracy_cum{k}'], f'c{k}_R2': r[f'R2_cum{k}']})
        if 'RMSE_all_nonzero' in r:
            x.update({'RMSE_nz': r.RMSE_all_nonzero, 'MAE_nz': r.MAE_all_nonzero})
        rows.append(x)
    return agg(rows) if rows else None


def test_preds(ds, kind, src):
    """Test predictions (seed-averaged) of an entry, for the paired test against the baseline."""
    if kind == 'local':
        rs = [r for r in run_dirs(ds) if r['group'] in src[0] and r['name'] == src[1]]
    elif kind == 'gpu':
        rs = [r for r in run_dirs(ds) if r['group'] == 'modern_gpu' and r['name'] == src]
    elif kind == 'ens':
        d = ROOT / 'results' / ds / 'ensemble' / (final_tag(ds) if src == 'final' else src)
        return load_pred(d) if (d / 'test_predictions.npz').is_file() else None
    else:
        return None
    if not rs:
        return None
    ps = [load_pred(r['dir']) for r in rs]
    return ps[0][0], np.mean([p[1] for p in ps], axis=0), ps[0][2]


def final_tag(ds):
    """The blend chosen on validation (2-fold CV RMSE of the blend weights)."""
    best, tag = np.inf, 'blend'
    for t in ('blend', 'blend_gpu'):
        f = ROOT / 'results' / ds / 'ensemble' / t / 'metrics.json'
        if f.is_file():
            v = json.loads(f.read_text()).get('val_RMSE_cv2', np.inf)
            if v < best:
                best, tag = v, t
    return tag


def paper(ds, key):
    x = {'n': np.nan}
    for k in CUM_MIN:
        rm, ma, acc, r2, _ = PAPER[ds][key][k]
        x.update({f'c{k}_RMSE': rm, f'c{k}_MAE': ma, f'c{k}_Acc': acc, f'c{k}_R2': r2})
    return x


def main():
    for ds, entries in ENTRIES.items():
        rows = []
        for key, label, kind, src, summ in entries:
            x = {'paper': lambda: paper(ds, src), 'local': lambda: local(ds, *src),
                 'ens': lambda: ensemble(ds, src), 'gpu': lambda: gpu(ds, src)}[kind]()
            if x is None:
                print('missing', ds, key); continue
            rows.append({'key': key, 'label': label, 'kind': kind, 'summary': summ, **x})   # x may override label
        df = pd.DataFrame(rows)
        if df.empty or not {'tgcn', 'paper_tgcn'} <= set(df.key):
            print(f'{ds}: the T-GCN baseline runs are missing (results/ is not in git) - table left unchanged')
            continue
        # paired Diebold-Mariano test of every entry against the reproduced T-GCN (strict protocol)
        from modern_models import pair_test, per_sample_loss
        ref = test_preds(ds, 'local', (('main',), 'tgcn'))
        lb = per_sample_loss(ref[0], ref[1], ds == 'sztaxi')
        tests = []
        for key, label, kind, src, summ in entries:
            if key not in set(df.key):
                continue
            tp = test_preds(ds, kind, src) if key != 'tgcn' else None
            if tp is None:
                tests.append((np.nan,) * 4); continue
            assert np.array_equal(tp[2], ref[2])
            tests.append(pair_test(per_sample_loss(tp[0], tp[1], ds == 'sztaxi'), lb, 12 if ds == 'losloop' else 4))
        # ΔRMSE (seed-averaged prediction minus T-GCN) with its 95% block-bootstrap interval, DM p-value
        df[['dRMSE_vs_tgcn', 'ci_lo', 'ci_hi', 'DM_p_vs_tgcn']] = np.array(tests, dtype=float)
        df['ref_RMSE_tgcn_ens'] = float(np.sqrt(lb.mean()))     # RMSE of the seed-averaged T-GCN prediction
        base = df.set_index('key')
        for c in ('RMSE', 'MAE', 'RMSE_nz', 'MAE_nz'):
            if c in df:
                df[f'd_{c}_%'] = 100 * (df[c] / base.loc['tgcn', c] - 1)
        for c in ('c15_RMSE', 'c15_MAE', 'c60_RMSE', 'c60_MAE'):
            df[f'dp_{c}_%'] = 100 * (df[c] / base.loc['paper_tgcn', c] - 1)
        df.to_csv(TAB / f'vs_baseline_{ds}.csv', index=False)
        show = ['label', 'n', 'RMSE', 'MAE', 'd_RMSE_%', 'd_MAE_%', 'c15_RMSE', 'c60_RMSE', 'dp_c60_RMSE_%']
        print(f'== {ds}\n', df[[c for c in show if c in df]].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
