"""Build the paper-style report reports/PAPER_TGCN.md (+ .docx, .pdf) from reports/paper_src/paper.md.

Every table comes from reports/tables/*.csv (the same generators as the long report, so a
baseline row is marked and every number better than the baseline is bold), and every number
written in the text is a placeholder {{key:format}} filled from the same tables, so the text
cannot drift away from the results.

    python tools/build_paper.py            # md + docx (+ pdf when LibreOffice is installed)
"""
import json
import re
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'tools'))
import numpy as np
import pandas as pd
import build_report as R

REP = ROOT / 'reports'; TAB = REP / 'tables'
SRC = REP / 'paper_src' / 'paper.md'
OUT = REP / 'PAPER_TGCN.md'


def blend_summary(ds, tag):
    """Validation and test scores of a blend (reports/tables/<tag>_summary_<ds>.json, written by analysis/blend.py)."""
    return json.loads((TAB / f'{tag}_summary_{ds}.json').read_text())


# ------------------------------------------------------------------ numbers used in the text
def numbers():
    N = {}
    for ds, k in (('losloop', 'LL'), ('sztaxi', 'SZ')):
        v = pd.read_csv(TAB / f'vs_baseline_{ds}.csv').set_index('key')
        for key, row in v.iterrows():
            for col, val in row.items():
                if isinstance(val, (int, float, np.floating)) and np.isfinite(val):
                    N[f'{k}.{key}.{col}'] = float(val)
        for key in v.index:          # relative change of the seed-averaged prediction vs T-GCN, in %
            if np.isfinite(v.loc[key, 'dRMSE_vs_tgcn']):
                N[f'{k}.{key}.dens_%'] = 100 * v.loc[key, 'dRMSE_vs_tgcn'] / v.loc[key, 'ref_RMSE_tgcn_ens']
        t = pd.read_csv(TAB / f'paper_tests_{ds}.csv')
        for i, r in t.iterrows():
            q = f'{k}T.q{i + 1}'
            N[q + '.d'] = r['ΔRMSE (A−B)']; N[q + '.lo'] = r.CI95_low; N[q + '.hi'] = r.CI95_high
            N[q + '.p'] = r.DM_p; N[q + '.A'] = r['RMSE A']; N[q + '.B'] = r['RMSE B']
        for tag in ('blend', 'blend_gpu'):
            m = blend_summary(ds, tag)
            N[f'{k}.{tag}.val_fit'] = m['val_RMSE_fit']; N[f'{k}.{tag}.val_cv'] = m['val_RMSE_cv2']
            N[f'{k}.{tag}.test_RMSE'] = m['test_RMSE']; N[f'{k}.{tag}.test_MAE'] = m['test_MAE']
        mt = pd.read_csv(TAB / f'modern_tests_{ds}.csv')
        for i, r in mt.iterrows():
            N[f'{k}MT.{i}.p'] = r.DM_p
        g = pd.read_csv(TAB / f'modern_gpu_summary_{ds}.csv').set_index('config')
        for cfg, r in g.iterrows():
            for col in ('RMSE', 'RMSE_sd', 'MAE', 'MAE_sd', 'tham số', 'RMSE ≠0', 'RMSE ≠0_sd', 'MAE ≠0'):
                if col in r and pd.notna(r[col]):
                    N[f'{k}.gpu.{cfg}.{col.replace(" ≠0", "_nz").replace("tham số", "params")}'] = float(r[col])
    o = pd.read_csv(TAB / 'oracle_bias_losloop.csv')
    N['oracle.LL.n'] = len(o); N['oracle.LL.mean'] = o['optimistic_bias_%'].mean(); N['oracle.LL.max'] = o['optimistic_bias_%'].max()
    gpu = o[o.config.str.startswith('modern_gpu/')]
    N['oracle.LL.gpu.n'] = len(gpu); N['oracle.LL.gpu.mean'] = gpu['optimistic_bias_%'].mean()
    N['oracle.LL.gpu.max'] = gpu['optimistic_bias_%'].max()
    o2 = pd.read_csv(TAB / 'oracle_bias_sztaxi.csv')
    o2 = o2[~o2.config.str.contains('masked')]                  # their monitor is on targets != 0: not comparable
    N['oracle.SZ.n'] = len(o2); N['oracle.SZ.mean'] = o2['optimistic_bias_%'].clip(lower=0).mean()
    N['oracle.SZ.max'] = o2['optimistic_bias_%'].max()
    ver = pd.read_csv(TAB / 'gpu_run_verification.csv')
    N['ver.n'] = len(ver); N['ver.metrics'] = ver['max|recomputed - metrics.json|'].max()
    N['ver.table'] = ver['|metrics.json - table sent|'].max(); N['ver.ckpt'] = ver['max|checkpoint on CPU - saved| (mph)'].max()
    return N


def fmt_num(v, spec):
    """'p' -> p-value text, 'pct' -> signed percentage, 'int' -> thousands separators, else a format spec."""
    if spec == 'p':
        return 'p < 0.001' if v < 1e-3 else f'p = {v:.3f}'
    if spec == 'pct':
        s = f'{v:+.1f}%'
    elif spec == 'absp':                                 # magnitude only, after words such as "giảm" / "reduces by"
        return f'{abs(v):.1f}%'
    elif spec == 'int':
        s = f'{int(round(v)):,}'
    else:
        s = format(v, spec)
    return s.replace('-', '−')


def fill_numbers(text, N):
    missing = []

    def sub(m):
        key, spec = m.group(1), (m.group(2) or '.3f')
        if key not in N:
            missing.append(key); return '??'
        return fmt_num(N[key], spec)
    out = re.sub(r'\{\{([^}:]+)(?::([^}]+))?\}\}', sub, text)
    if missing:
        print('MISSING numbers:', sorted(set(missing)))
    return out


# ------------------------------------------------------------------ tables specific to the paper
def t_data():
    e = pd.read_csv(TAB / 'eda_summary.csv').set_index('dataset')
    cfg = {ds: json.loads((ROOT / 'results' / ds / 'main' / 'tgcn' / 'seed_42' / 'config.json').read_text())
           for ds in ('losloop', 'sztaxi')}
    rows = []
    for ds, name in (('losloop', 'Los-loop'), ('sztaxi', 'SZ-taxi')):
        r = e.loc[ds]; c = cfg[ds]
        rows.append({'Bộ dữ liệu': name, 'Nút': int(r['N (nút)']), 'Bước': f"{int(r['bước (phút)'])} phút",
                     'Thời gian': f"{str(r['từ'])[:10]} → {str(r['đến'])[:10]} ({int(r['T (mốc)'])} mốc)",
                     'Tốc độ TB ± SD': f"{r['TB tốc độ']:.1f} ± {r['độ lệch chuẩn']:.1f}",
                     'Giá trị 0': f"{r['% giá trị 0']:.1f}%", 'Cạnh / bậc TB': f"{int(r['cạnh (không tính self-loop)'])} / {r['bậc TB']:.1f}",
                     'Cửa sổ train / val / test': f"{c['training_window_samples']} / {c['validation_window_samples']} / {c['test_window_samples']}",
                     'Tầm dự báo H': '12 bước (5…60 phút)' if ds == 'losloop' else '4 bước (15…60 phút)'})
    return R.md(pd.DataFrame(rows))


def t_models():
    rows = []
    spec = [('Persistence, HA, HA theo giờ, hồi quy', 'baseline cổ điển', '—', 'CPU', 'không học / bình phương tối thiểu'),
            ('GRU', 'bài báo (Cho 2014)', 'gru', 'CPU', 'một bộ trọng số chung cho mọi nút'),
            ('GCN', 'bài báo (Kipf 2017)', None, 'CPU', '2 lớp, chỉ không gian'),
            ('T-GCN', 'bài báo (Zhao 2019) — baseline gốc', 'tgcn', 'CPU', 'GC trong cổng GRU'),
            ('GRU-RT, T-GCN-RT', 'cải tiến (mục 3.3)', 'gru_res_time', 'CPU', 'residual + giờ/thứ'),
            ('T-GCN tách self', 'cải tiến (mục 3.3)', 'tgcn_selfsep', 'CPU', '[x, Âx]W'),
            ('GRU-RTP, T-GCN-RTSP', 'cải tiến (mục 3.3)', 'tgcn_rtsp', 'CPU', '+ hồ sơ theo giờ'),
            ('STID', 'Shao 2022', 'stid', 'CPU', 'MLP + embedding nút/giờ/thứ'),
            ('DCRNN-lite', 'Li 2018', 'dcrnn', 'CPU', 'GRU khuếch tán 2 chiều, K = 2'),
            ('Graph WaveNet (gọn / đầy đủ)', 'Wu 2019', 'gwnet', 'CPU + GPU', 'TCN giãn nở + GCN + đồ thị thích nghi'),
            ('STAEformer (gọn / đầy đủ)', 'Liu 2023', 'gpu_staeformer', 'GPU', 'Transformer thời gian + không gian'),
            ('LightGBM', 'Ke 2017', None, 'CPU', '~50 đặc trưng, 1 mô hình / tầm')]
    mr = pd.read_csv(TAB / 'modern_results_losloop.csv').set_index('name')
    params = lambda n: f"{int(mr.loc[n, 'tham số']):,}" if n in mr.index and pd.notna(mr.loc[n, 'tham số']) else '—'
    for name, src, key, hw, note in spec:
        p = params(key) if key else '—'
        if key == 'gwnet':
            p = f"{params('gwnet')} / {params('gpu_gwnet_full')}"
        if key == 'gpu_staeformer':
            p = f"{params('gpu_staeformer')} / {params('gpu_staeformer_full')}"
        if name.startswith('GRU-RTP'):
            p = f"{params('gru_rtp')} / {params('tgcn_rtsp')}"
        if name.startswith('GRU-RT,'):
            p = f"{params('gru_res_time')} / {params('tgcn_res_time')}"
        rows.append({'Mô hình': name, 'Nguồn': src, 'Tham số (Los-loop)': p, 'Chạy trên': hw, 'Ý chính': note})
    return R.md(pd.DataFrame(rows))


def t_verify():
    v = pd.read_csv(TAB / 'gpu_run_verification.csv')
    rows = []
    for ds, name in (('losloop', 'Los-loop'), ('sztaxi', 'SZ-taxi')):
        d = v[v.dataset == ds]
        rows.append({'Bộ dữ liệu': name, 'Run': len(d),
                     'Giao thức giống mọi mô hình khác': f"{int((d.protocol_differences == 'none').sum())}/{len(d)}",
                     'Cùng cửa sổ test': f"{int(d.same_test_windows.sum())}/{len(d)}",
                     'Chỉ số tính lại − metrics.json': f"≤ {d['max|recomputed - metrics.json|'].max():.0e}",
                     'metrics.json − bảng đã gửi': f"≤ {d['|metrics.json - table sent|'].max():.0e}",
                     'Dừng sớm đúng quy tắc': f"{int(d.early_stop_consistent.sum())}/{len(d)}",
                     'Checkpoint chạy lại trên CPU − dự báo đã lưu': f"≤ {d['max|checkpoint on CPU - saved| (mph)'].max():.0e} mph"})
    return R.md(pd.DataFrame(rows)).replace('≤ 0e+00', '0')


def t_tests(ds):
    t = pd.read_csv(TAB / f'paper_tests_{ds}.csv')
    rows = []
    for _, r in t.iterrows():
        d, p = r['ΔRMSE (A−B)'], r.DM_p
        rows.append({'Câu hỏi': r['Câu hỏi'], 'A': r.A, 'B': r.B, 'RMSE A / B': f"{r['RMSE A']:.3f} / {r['RMSE B']:.3f}",
                     'ΔRMSE (A−B)': (f'**{d:+.3f}**' if (p < 0.05 and d < 0) else f'{d:+.3f}').replace('-', '−'),
                     'KTC 95%': f'[{r.CI95_low:+.3f}; {r.CI95_high:+.3f}]'.replace('-', '−'),
                     'DM': '< 0.001' if p < 1e-3 else f'{p:.3f}',
                     'Kết luận': ('A tốt hơn' if d < 0 else 'B tốt hơn') if p < 0.05 else 'không khác biệt'})
    return (R.md(pd.DataFrame(rows)) + '\n\n*Dự báo của mỗi mô hình = trung bình 3 seed; RMSE trên ' +
            ('mục tiêu ≠ 0' if ds == 'sztaxi' else 'mọi mục tiêu') + '; KTC: bootstrap khối 1 giờ; in đậm: A tốt hơn B có ý nghĩa (p < 0.05).*')


def t_blend_select():
    rows = []
    for ds, name in (('losloop', 'Los-loop'), ('sztaxi', 'SZ-taxi')):
        best = None
        ms = {t: blend_summary(ds, t) for t in ('blend', 'blend_gpu')}
        best = min(ms, key=lambda t: ms[t]['val_RMSE_cv2'])
        short = {'lgbm_best': 'LightGBM', 'gwnet_res': 'GWNet-res', 'gru_res_time': 'GRU-RT', 'tgcn_rtsp': 'T-GCN-RTSP',
                 'gpu_gwnet_full_res': 'GWNet đầy đủ-res (GPU)', 'gpu_staeformer_full': 'STAEformer đầy đủ (GPU)',
                 'stid_res': 'STID-res', 'gru_rtp': 'GRU-RTP', 'gru': 'GRU', 'gpu_gwnet': 'GWNet (GPU)',
                 'gpu_staeformer': 'STAEformer (GPU)'}
        for t, m in ms.items():
            w = np.array(m['weights_per_horizon']).mean(0)
            mem = ', '.join(f"{short.get(a, a)} {wi:.2f}" for a, wi in sorted(zip(m['members'], w), key=lambda z: -z[1]))
            rows.append({'Bộ dữ liệu': name, 'Bản trộn': ('có thành viên GPU' if t == 'blend_gpu' else 'cũ (chỉ CPU)')
                         + (' — **được chọn**' if t == best else ''),
                         'Thành viên (trọng số TB các tầm)': mem,
                         'RMSE val (fit)': f"{m['val_RMSE_fit']:.4f}",
                         'RMSE val (CV 2 nửa) ↓ tiêu chí chọn': (f"**{m['val_RMSE_cv2']:.4f}**" if t == best else f"{m['val_RMSE_cv2']:.4f}"),
                         'RMSE test': f"{m['test_RMSE']:.3f}", 'MAE test': f"{m['test_MAE']:.3f}"})
    return (R.md(pd.DataFrame(rows)) + '\n\n*SZ-taxi: mọi RMSE/MAE trên mục tiêu ≠ 0. Bản trộn được chọn chỉ bằng cột validation; '
            'cột test chỉ để báo cáo.*')


def t_horizon_final(ds):
    """Per-step metrics of the final model next to the baseline."""
    v = pd.read_csv(TAB / f'vs_baseline_{ds}.csv').set_index('key')
    steps = R.STEP_MIN[ds]
    pre = 'nz' if ds == 'sztaxi' else 's'
    rows = []
    for key, lab in (('tgcn', 'T-GCN gốc' + R.BASE), ('gru', 'GRU'), ('final', 'Mô hình cuối')):
        r = v.loc[key]; b = None if key == 'tgcn' else v.loc['tgcn']
        row = {'Mô hình': lab}
        for k in steps:
            c1, c2 = f'{pre}{k}_RMSE', f'{pre}{k}_MAE'
            row[f'{k} phút'] = R.bcell([r[c1], r[c2]], None if b is None else [b[c1], b[c2]], [3, 3])
        rows.append(row)
    return R.md(pd.DataFrame(rows)) + '\n\n' + R.note(R.NOTE_TGCN)


def drop_cols(text, cols):
    """Remove columns (by header name) from every markdown table in text."""
    out, idx = [], None
    for line in text.split('\n'):
        if line.startswith('|'):
            cells = line.strip().strip('|').split('|')
            if idx is None:
                idx = [i for i, c in enumerate(cells) if c.strip() not in cols]
            out.append('| ' + ' | '.join(cells[i].strip() for i in idx if i < len(cells)) + ' |'
                       if not set(line) <= set('|-') else '|' + '|'.join(['---'] * len(idx)) + '|')
        else:
            idx = None; out.append(line)
    return '\n'.join(out)


FILL = {**R.FILL,
        'MODERN_TABLE': lambda: drop_cols(R.modern_table('losloop'), {'nhóm'}),
        'SZ_MODERN_TABLE': lambda: drop_cols(R.modern_table('sztaxi'), {'nhóm'}),
        'P_DATA_TABLE': t_data, 'P_MODELS_TABLE': t_models, 'P_VERIFY_TABLE': t_verify,
        'P_TESTS_LL': lambda: t_tests('losloop'), 'P_TESTS_SZ': lambda: t_tests('sztaxi'),
        'P_BLEND_SELECT': t_blend_select,
        'P_BLEND_W_LL': lambda: R.blend_weights('losloop', 'blend_gpu'),
        'P_BLEND_W_SZ': lambda: R.blend_weights('sztaxi', 'blend_gpu'),
        'P_SZ_SUBSETS': lambda: R.modern_subsets('sztaxi'),
        'P_FINAL_STEPS_LL': lambda: t_horizon_final('losloop'), 'P_FINAL_STEPS_SZ': lambda: t_horizon_final('sztaxi'),
        'P_LGBM_GROUPS_SZ': lambda: R.lgbm_groups('sztaxi')}


def main():
    text = SRC.read_text(encoding='utf-8')
    for key, fn in FILL.items():
        if re.search(rf'^{key}$', text, flags=re.M):
            text = re.sub(rf'^{key}$', lambda _: fn(), text, flags=re.M)
    text = fill_numbers(text, numbers())
    left = sorted(set(re.findall(r'^[A-Z][A-Z_0-9]{5,}$', text, flags=re.M)))
    if left:
        print('UNFILLED tables:', left)
    OUT.write_text(text, encoding='utf-8')
    print('wrote', OUT, len(text.splitlines()), 'lines')
    subprocess.run([sys.executable, str(ROOT / 'tools' / 'md2docx.py'), str(OUT), str(OUT.with_suffix('.docx'))], check=True)
    try:
        subprocess.run(['soffice', '--headless', '--convert-to', 'pdf', str(OUT.with_suffix('.docx')), '--outdir', str(REP)],
                       check=True, capture_output=True, timeout=600)
        print('wrote', OUT.with_suffix('.pdf'))
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        print('PDF skipped:', type(e).__name__)


if __name__ == '__main__':
    main()
