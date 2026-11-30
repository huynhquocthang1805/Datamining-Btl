"""Figures made for the paper-style report (reports/PAPER_TGCN.md).

    python analysis/paper_figures.py            # all figures -> reports/figures/paper_*.png
"""
import json
import numpy as np
import pandas as pd
from common import ROOT, FIG, TAB, run_dirs, load_pred, bundle_for
from tgcn import plotstyle as ps
from tgcn.data import normalized_adjacency
from tgcn.metrics import horizon_metrics
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D

DSN = {'losloop': 'Los-loop', 'sztaxi': 'SZ-taxi'}
# one colour per family, in the fixed categorical order of the report's palette
FAM = {'baseline': ps.NEUTRAL, 'paper': ps.SERIES[0], 'phần 1': ps.SERIES[2], 'hồ sơ giờ': ps.SERIES[7],
       'hiện đại': ps.SERIES[4], 'hiện đại (GPU)': ps.SERIES[4], 'khai phá dữ liệu': ps.SERIES[3], 'ensemble': ps.SERIES[6]}
FAM_LABEL = {'baseline': 'baseline cổ điển', 'paper': 'mô hình của bài báo', 'phần 1': 'cải tiến GRU/T-GCN',
             'hồ sơ giờ': 'mạng + hồ sơ giờ', 'hiện đại': 'kiến trúc hiện đại', 'khai phá dữ liệu': 'LightGBM',
             'ensemble': 'ensemble / trộn'}
C_TGCN, C_FINAL, C_NAIVE = ps.SERIES[1], ps.SERIES[6], ps.NEUTRAL


def final_tag(ds):
    best, tag = np.inf, 'blend'
    for t in ('blend', 'blend_gpu'):
        f = ROOT / 'results' / ds / 'ensemble' / t / 'metrics.json'
        if f.is_file():
            v = json.loads(f.read_text()).get('val_RMSE_cv2', np.inf)
            if v < best:
                best, tag = v, t
    return tag


def runs(ds, group, name):
    return [r for r in run_dirs(ds) if r['group'] == group and r['name'] == name]


def mean_pred(rs):
    p = [load_pred(r['dir']) for r in rs]
    return p[0][0], np.mean([x[1] for x in p], 0), p[0][2]


# ------------------------------------------------------------------ 1. pipeline diagram
def box(ax, x, y, w, h, title, lines, color, title_color=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.012', lw=1.1,
                                ec=color, fc=ps.SURFACE))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.052), w, 0.052, boxstyle='round,pad=0.008,rounding_size=0.012', lw=0,
                                fc=color, alpha=.16))
    ax.text(x + w / 2, y + h - 0.026, title, ha='center', va='center', fontsize=9, weight='bold',
            color=title_color or ps.INK)
    for i, s in enumerate(lines):
        ax.text(x + 0.012, y + h - 0.085 - i * 0.043, s, ha='left', va='center', fontsize=7.6, color=ps.INK2)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle='-|>', lw=1.3, color=ps.INK2, shrinkA=2, shrinkB=2))


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.set_xlim(-0.012, 1.012); ax.set_ylim(0, 1); ax.axis('off')
    box(ax, 0.005, 0.50, 0.165, 0.42, '1. Dữ liệu', ['Los-loop: 207 cảm biến,', '5 phút, 7 ngày (2016 mốc)',
                                                     'SZ-taxi: 156 tuyến đường,', '15 phút, 31 ngày; 24.8% = 0',
                                                     'Ma trận kề A (đồ thị', 'đường / cảm biến)'], ps.SERIES[0])
    box(ax, 0.005, 0.06, 0.165, 0.36, 'Kiểm tra dữ liệu (EDA)', ['tự tương quan, tương quan', 'theo số bước nhảy',
                                                                'hồ sơ theo giờ, giá trị 0', 'giờ cao điểm 7–9h, 16–19h'],
        ps.NEUTRAL)
    box(ax, 0.205, 0.50, 0.17, 0.42, '2. Tiền xử lý', ['chia theo thời gian 70/10/20', 'z-score bằng thống kê train',
                                                      'cửa sổ L = 12 bước → H bước', 'Â = D^-½(A + I)D^-½',
                                                      'đặc trưng giờ/thứ (sin, cos)', 'hồ sơ theo giờ (chỉ từ train)'],
        ps.SERIES[0])
    box(ax, 0.41, 0.06, 0.205, 0.86, '3. Mô hình',
        ['(cùng giao thức, 3 seed)', 'Baseline: persistence, HA,', '   HA theo giờ, hồi quy tuyến tính', 'Bài báo: GRU, GCN, T-GCN',
         'Cải tiến: residual, giờ/thứ,', '   tách self/láng giềng [x, Âx]W,', '   hồ sơ giờ (RTP, RTSP)',
         'Hiện đại: STID, DCRNN-lite,', '   Graph WaveNet, STAEformer', '   (cỡ gọn: CPU; cỡ đầy đủ: GPU)',
         'Khai phá dữ liệu: LightGBM,', '   ~50 đặc trưng KG–TG,', '   1 mô hình / tầm dự báo',
         'Chọn epoch & cấu hình', '   bằng validation (không test)'], ps.SERIES[4])
    box(ax, 0.65, 0.50, 0.165, 0.42, '4. Trộn theo tầm', ['ŷ_k = Σ_m w_mk ŷ_mk', 'w_mk ≥ 0, Σ_m w_mk = 1',
                                                          'lưới 0.05, học trên', 'validation cho từng tầm k',
                                                          'bộ thành viên chọn bằng', 'CV 2 nửa validation'],
        ps.SERIES[6])
    box(ax, 0.85, 0.24, 0.145, 0.68, '5. Đánh giá', ['tập test 20% cuối,', 'cùng cửa sổ cho mọi', 'mô hình',
                                                    'RMSE, MAE tại từng', 'bước & kiểu bài báo', '(gộp 1…k), Acc, R²',
                                                    'Diebold–Mariano +', 'bootstrap khối 1 giờ', 'giờ cao điểm, kẹt xe',
                                                    'độ bền, conformal', 'so với T-GCN gốc', '(baseline)'], ps.SERIES[1])
    arrow(ax, 0.17, 0.71, 0.205, 0.71); arrow(ax, 0.375, 0.71, 0.41, 0.71); arrow(ax, 0.615, 0.71, 0.65, 0.71)
    arrow(ax, 0.815, 0.71, 0.85, 0.71); arrow(ax, 0.0875, 0.50, 0.0875, 0.42)
    arrow(ax, 0.615, 0.30, 0.85, 0.30)
    ax.text(0.732, 0.325, 'từng mô hình đơn', ha='center', fontsize=7.6, color=ps.INK2)
    ax.text(0.5, 0.985, 'Quy trình thực nghiệm', ha='center', va='top', fontsize=12, weight='bold', color=ps.INK)
    fig.savefig(FIG / 'paper_pipeline.png'); plt.close(fig)


# ------------------------------------------------------------------ 2. T-GCN cell and the self-weight share
def fig_tgcn_cell():
    fig = plt.figure(figsize=(13, 4.8))
    ax = fig.add_axes([0.0, 0.0, 0.56, 1.0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')

    def node(x, y, w, h, s, c, fs=8.4):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle='round,pad=0.006,rounding_size=0.02',
                                    lw=1.1, ec=c, fc=ps.SURFACE))
        ax.text(x, y, s, ha='center', va='center', fontsize=fs, color=ps.INK)
    node(0.10, 0.78, 0.16, 0.12, 'xₜ  (N × 1)\ntốc độ hiện tại', ps.SERIES[0])
    node(0.10, 0.42, 0.16, 0.12, 'hₜ₋₁  (N × d)\ntrạng thái ẩn', ps.SERIES[0])
    node(0.36, 0.78, 0.25, 0.14, 'cổng: uₜ, rₜ =\nσ( Â [xₜ, hₜ₋₁] W + b )', ps.SERIES[4])
    node(0.36, 0.42, 0.25, 0.14, 'ứng viên: cₜ =\ntanh( Â [xₜ, rₜ ⊙ hₜ₋₁] W_c + b_c )', ps.SERIES[4])
    node(0.66, 0.60, 0.22, 0.14, 'hₜ = uₜ ⊙ hₜ₋₁\n+ (1 − uₜ) ⊙ cₜ', ps.SERIES[2])
    node(0.90, 0.60, 0.17, 0.14, 'tuyến tính\n→ ŷₜ₊₁ … ŷₜ₊H', ps.SERIES[1])
    for (x0, y0, x1, y1) in ((0.18, 0.78, 0.235, 0.78), (0.18, 0.42, 0.235, 0.42), (0.18, 0.44, 0.235, 0.74),
                             (0.485, 0.78, 0.55, 0.64), (0.485, 0.42, 0.55, 0.56), (0.77, 0.60, 0.815, 0.60)):
        arrow(ax, x0, y0, x1, y1)
    ax.plot([0.66, 0.66, 0.10], [0.53, 0.24, 0.24], color=ps.NEUTRAL, lw=1.1)     # recurrence: h_t -> next step
    ax.annotate('', xy=(0.10, 0.36), xytext=(0.10, 0.24),
                arrowprops=dict(arrowstyle='-|>', lw=1.1, color=ps.NEUTRAL, shrinkA=0, shrinkB=2))
    ax.text(0.38, 0.255, 'hₜ trở thành hₜ₋₁ của bước sau', ha='center', va='bottom', fontsize=8, color=ps.INK2)
    ax.text(0.03, 0.97, 'Ô T-GCN: phép tích chập đồ thị Â[·]W nằm trong mỗi cổng của GRU',
            fontsize=10.5, weight='bold', color=ps.INK, va='top')
    ax.text(0.03, 0.06, 'GRU = cùng ô với Â = I. Biến thể "tách self/láng giềng": thay Â[·] bằng [ ·, Â · ] — '
            'trọng số riêng cho chính nút.', fontsize=8.2, color=ps.INK2)
    # right: share of the node's own value in Â x (Los-loop)
    raw = pd.read_csv(ROOT / 'data' / 'losloop' / 'adjacency.csv', header=None).to_numpy(float)   # bundle.adj is already Â
    out = {}
    for mode, lab in (('authors', 'Â của tác giả (self-loop = 2)'), ('symmetric_selfloop1', 'self-loop = 1 (bản đầu)')):
        A = normalized_adjacency(raw, mode)
        out[lab] = np.diag(A) / A.sum(1)
    ax2 = fig.add_axes([0.62, 0.17, 0.36, 0.66])
    bins = np.linspace(0, 1, 26)
    for i, ((lab, v), c) in enumerate(zip(out.items(), (ps.SERIES[1], ps.INK2))):
        txt = f'{lab}: TB {100 * v.mean():.0f}%, trung vị {100 * np.median(v):.0f}%'
        if i == 0:
            ax2.hist(v, bins=bins, color=c, label=txt, edgecolor=ps.SURFACE, linewidth=1.5)
        else:       # outline only, so the two distributions stay readable where they overlap
            ax2.hist(v, bins=bins, histtype='step', color=c, lw=1.6, label=txt)
    ax2.axvline(1.0, color=ps.SERIES[2], lw=2)
    ax2.text(0.985, ax2.get_ylim()[1] * 0.92, '[x, Âx]W:\n100% thông tin\nriêng được giữ', ha='right', va='top',
             fontsize=8, color=ps.INK2)
    ax2.set(xlabel='Tỉ trọng của chính nút trong Âx (Los-loop, 207 nút)', ylabel='Số nút', xlim=(0, 1.02),
            title='Tín hiệu của chính nút bị "loãng"')
    ax2.legend(loc='upper center', bbox_to_anchor=(0.45, -0.2), fontsize=7.8)
    ax2.grid(axis='x', visible=False)
    fig.savefig(FIG / 'paper_tgcn_cell.png'); plt.close(fig)


# ------------------------------------------------------------------ 3. RMSE vs MAE, every model, both datasets
LABEL_KEYS = {   # text, dx, dy (points), horizontal alignment
    'losloop': {'tgcn': ('T-GCN gốc', 7, 5, 'left'), 'gru': ('GRU', 6, 3, 'left'), 'naive': ('Persistence', 6, 4, 'left'),
                'lgbm_best': ('LightGBM', 7, 0, 'left'), 'gwnet_res': ('Graph WaveNet-res (CPU)', 7, 2, 'left'),
                'gpu_staeformer_full': ('STAEformer đầy đủ (GPU)', 7, 4, 'left'),
                'gpu_staeformer': ('STAEformer gọn (GPU)', 7, 3, 'left'), 'ens_blend_gpu': ('mô hình cuối', 8, -3, 'left'),
                'ens_gru_res_time': ('Ensemble GRU-RT', 8, -4, 'left'),
                'dcrnn': ('DCRNN-lite', 6, 4, 'left'), 'linear': ('hồi quy tuyến tính', 6, 4, 'left')},
    'sztaxi': {'tgcn': ('T-GCN gốc', 8, 4, 'left'), 'gru': ('GRU', 7, 2, 'left'), 'lgbm_best': ('LightGBM', 8, -2, 'left'),
               'stid': ('STID', 6, 6, 'left'), 'gpu_gwnet': ('Graph WaveNet (GPU)', -8, 2, 'right'),
               'ens_blend_gpu': ('mô hình cuối', 8, -3, 'left'), 'linear': ('hồi quy tuyến tính', -8, 6, 'right'),
               'ens_blend': ('trộn cũ', 8, -4, 'left')}}


def fig_scatter():
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, ds in zip(axes, ('losloop', 'sztaxi')):
        df = pd.read_csv(TAB / f'modern_results_{ds}.csv')
        if ds == 'sztaxi':          # two far outliers would squeeze everything else into a corner
            df = df[~df.name.isin(['naive', 'tgcn_res_time'])]
        b = df[df.name == 'tgcn'].iloc[0]
        x0, x1 = df.RMSE.min() - 0.08 * np.ptp(df.RMSE), df.RMSE.max() + 0.05 * np.ptp(df.RMSE)
        y0, y1 = df.MAE.min() - 0.08 * np.ptp(df.MAE), df.MAE.max() + 0.08 * np.ptp(df.MAE)
        ax.fill_between([x0, b.RMSE], y0, b.MAE, color=ps.SERIES[2], alpha=.07, lw=0)
        ax.text(x0 + 0.01 * (x1 - x0), y0 + 0.02 * (y1 - y0), 'tốt hơn T-GCN gốc ở cả RMSE và MAE', fontsize=8,
                color=ps.INK2)
        ax.axvline(b.RMSE, color=C_TGCN, lw=1, alpha=.7); ax.axhline(b.MAE, color=C_TGCN, lw=1, alpha=.7)
        for _, r in df.iterrows():
            fam = r['nhóm']; c = FAM.get(fam, ps.NEUTRAL)
            mk = '^' if 'GPU' in fam else 'D' if fam == 'ensemble' else 'o'
            if r['name'] == 'tgcn':
                ax.scatter(r.RMSE, r.MAE, s=150, marker='*', color=C_TGCN, edgecolor=ps.INK, lw=.8, zorder=5)
            else:
                ax.scatter(r.RMSE, r.MAE, s=46, marker=mk, color=c, edgecolor=ps.SURFACE, lw=1.5, zorder=4)
            if r['name'] in LABEL_KEYS[ds]:
                txt, dx, dy, ha = LABEL_KEYS[ds][r['name']]
                ax.annotate(txt, (r.RMSE, r.MAE), xytext=(dx, dy), textcoords='offset points', ha=ha, va='center',
                            fontsize=7.6, color=ps.INK, zorder=6)
        ax.set(xlim=(x0, x1), ylim=(y0, y1), xlabel='RMSE test (TB mọi tầm' + (', mục tiêu ≠ 0)' if ds == 'sztaxi' else ')'),
               ylabel='MAE test', title=DSN[ds] + (' (không vẽ persistence 6.01 và T-GCN-RT 5.28)' if ds == 'sztaxi' else ''))
    fams = ['baseline', 'paper', 'phần 1', 'hồ sơ giờ', 'hiện đại', 'khai phá dữ liệu']
    handles = [Line2D([], [], marker='*', ls='', ms=11, color=C_TGCN, mec=ps.INK, label='T-GCN gốc (baseline)')]
    handles += [Line2D([], [], marker='o', ls='', ms=7, color=FAM[f], label=FAM_LABEL[f]) for f in fams]
    handles += [Line2D([], [], marker='^', ls='', ms=7, color=FAM['hiện đại'], label='kiến trúc hiện đại chạy GPU'),
                Line2D([], [], marker='D', ls='', ms=6, color=FAM['ensemble'], label='ensemble / trộn')]
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=8, bbox_to_anchor=(0.5, -0.07))
    fig.suptitle('Mọi mô hình trên cùng tập test: góc dưới–trái đường chữ thập là tốt hơn baseline gốc', fontsize=11.5)
    fig.tight_layout(); fig.savefig(FIG / 'paper_scatter.png'); plt.close(fig)


# ------------------------------------------------------------------ 4. forest plot vs the baseline
def fig_forest():
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    for ax, ds in zip(axes, ('losloop', 'sztaxi')):
        v = pd.read_csv(TAB / f'vs_baseline_{ds}.csv')
        v = v[v.dRMSE_vs_tgcn.notna()].copy()
        ref = v.ref_RMSE_tgcn_ens.iloc[0]
        for c in ('dRMSE_vs_tgcn', 'ci_lo', 'ci_hi'):
            v[c] = 100 * v[c] / ref
        v = v.sort_values('dRMSE_vs_tgcn', ascending=False).reset_index(drop=True)
        y = np.arange(len(v))
        sig = v.DM_p_vs_tgcn < 0.05
        col = np.where(v.dRMSE_vs_tgcn < 0, ps.SERIES[2], ps.SERIES[7])
        ax.hlines(y, v.ci_lo, v.ci_hi, color=col, lw=2)
        ax.scatter(v.dRMSE_vs_tgcn[sig], y[sig], s=46, color=col[sig], zorder=3, label='p < 0.05 (Diebold–Mariano)')
        ax.scatter(v.dRMSE_vs_tgcn[~sig], y[~sig], s=46, facecolor=ps.SURFACE, edgecolor=col[~sig], lw=1.6, zorder=3,
                   label='không khác biệt có ý nghĩa')
        ax.axvline(0, color=ps.INK, lw=1)
        lab = ['Mô hình cuối: trộn theo tầm (có GPU)' if 'mô hình cuối' in l else
               'Trộn theo tầm cũ (thành viên CPU)' if l.startswith('Trộn theo tầm cũ') else l for l in v.label]
        lab = [l if len(l) < 46 else l[:44] + '…' for l in lab]
        ax.set(yticks=y, yticklabels=lab, xlabel='Thay đổi RMSE so với T-GCN gốc (%), khoảng tin cậy 95%',
               title=DSN[ds] + (' (mục tiêu ≠ 0)' if ds == 'sztaxi' else ''))
        xr = ax.get_xlim()
        for yi, p in zip(y, v.DM_p_vs_tgcn):
            ax.text(xr[1], yi, '  p < 0.001' if p < 1e-3 else f'  p = {p:.3f}', va='center', fontsize=7.2, color=ps.INK2)
        ax.set_xlim(xr)
        ax.grid(axis='y', visible=False)
        ax.tick_params(axis='y', labelsize=7.8)
    h = [Line2D([], [], marker='o', ls='', ms=7, color=ps.INK2, label='khác biệt có ý nghĩa (DM, p < 0.05)'),
         Line2D([], [], marker='o', ls='', ms=7, mfc=ps.SURFACE, mec=ps.INK2, mew=1.6, label='không khác biệt có ý nghĩa'),
         Line2D([], [], color=ps.SERIES[2], lw=2.5, label='RMSE thấp hơn baseline'),
         Line2D([], [], color=ps.SERIES[7], lw=2.5, label='RMSE cao hơn baseline')]
    for ax in axes:
        ax.get_legend() and ax.get_legend().remove()
    fig.legend(handles=h, loc='lower center', ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle('So với baseline gốc: mọi cải tiến chính giảm RMSE có ý nghĩa thống kê (dự báo TB các seed, cùng tập test)',
                 fontsize=11.5)
    fig.tight_layout(w_pad=6); fig.savefig(FIG / 'paper_forest.png'); plt.close(fig)


# ------------------------------------------------------------------ 5. parameters vs error
ARCH = {'gru': 'GRU', 'tgcn': 'T-GCN', 'gru_res_time': 'GRU-RT', 'tgcn_res_time': 'T-GCN-RT',
        'tgcn_selfsep': 'T-GCN tách self', 'tgcn_selfsep_res_time': 'T-GCN-RTS', 'gru_rtp': 'GRU-RTP',
        'tgcn_rtsp': 'T-GCN-RTSP', 'stid': 'STID', 'stid_res': 'STID', 'dcrnn': 'DCRNN', 'dcrnn_res': 'DCRNN',
        'gwnet': 'Graph WaveNet', 'gwnet_res': 'Graph WaveNet', 'gpu_gwnet': 'Graph WaveNet', 'gpu_gwnet_res': 'Graph WaveNet',
        'gpu_gwnet_full': 'Graph WaveNet', 'gpu_gwnet_full_res': 'Graph WaveNet', 'gpu_staeformer': 'STAEformer',
        'gpu_staeformer_full': 'STAEformer', 'gpu_staeformer_full_res': 'STAEformer'}
ARCH_C = {'GRU': ps.SERIES[0], 'T-GCN': ps.SERIES[1], 'GRU-RT': ps.SERIES[0], 'T-GCN-RT': ps.SERIES[1],
          'T-GCN tách self': ps.SERIES[1], 'T-GCN-RTS': ps.SERIES[1], 'GRU-RTP': ps.SERIES[0], 'T-GCN-RTSP': ps.SERIES[1],
          'STID': ps.SERIES[3], 'DCRNN': ps.SERIES[7], 'Graph WaveNet': ps.SERIES[2], 'STAEformer': ps.SERIES[4]}


def fig_params():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
    for ax, ds in zip(axes, ('losloop', 'sztaxi')):
        df = pd.read_csv(TAB / f'modern_results_{ds}.csv')
        df = df[df['tham số'].notna() & df.name.isin(ARCH)].copy()
        if ds == 'sztaxi':
            df = df[df.name != 'tgcn_res_time']           # 5.28: far outlier (residual on noisy data, section 6.6)
        df['arch'] = df.name.map(ARCH)
        for _, r in df.iterrows():
            gpu = r['name'].startswith('gpu_')
            ax.errorbar(r['tham số'], r.RMSE, yerr=r.RMSE_sd if np.isfinite(r.RMSE_sd) else None, fmt='none',
                        ecolor=ps.NEUTRAL_LIGHT, lw=1, zorder=1)
            ax.scatter(r['tham số'], r.RMSE, s=60 if gpu else 44, marker='^' if gpu else 'o', color=ARCH_C[r.arch],
                       edgecolor=ps.SURFACE, lw=1.4, zorder=3)
        b = df[df.name == 'tgcn'].iloc[0]
        ax.axhline(b.RMSE, color=C_TGCN, lw=1, alpha=.7)
        ax.text(df['tham số'].min() * 0.9, b.RMSE, 'T-GCN gốc ', ha='right', va='center', fontsize=7.6, color=ps.INK2)
        spec = {'losloop': (('gpu_staeformer_full', 'STAEformer đầy đủ', 7, 0, 'left'), ('gpu_staeformer', 'STAEformer gọn', 7, 0, 'left'),
                            ('gpu_gwnet_full_res', 'GWNet đầy đủ + res', 7, -2, 'left'), ('gpu_gwnet', 'GWNet (GPU)', -7, 4, 'right'),
                            ('gwnet_res', 'GWNet + res (CPU)', -7, -2, 'right'), ('stid', 'STID', 7, 0, 'left'),
                            ('gru', 'GRU', 7, -3, 'left'), ('tgcn_rtsp', 'T-GCN-RTSP', 7, 0, 'left'),
                            ('dcrnn', 'DCRNN-lite', 7, 0, 'left')),
                'sztaxi': (('gpu_staeformer_full', 'STAEformer đầy đủ', 7, -6, 'left'), ('gpu_gwnet', 'GWNet (GPU)', -7, -6, 'right'),
                           ('stid', 'STID', -7, 4, 'right'), ('gru', 'GRU', 7, 0, 'left'),
                           ('gpu_gwnet_res', 'GWNet + res (GPU)', 7, 8, 'left'))}[ds]
        for name, txt, dx, dy, ha in spec:
            r = df[df.name == name]
            if len(r):
                ax.annotate(txt, (r['tham số'].iloc[0], r.RMSE.iloc[0]), xytext=(dx, dy), textcoords='offset points',
                            ha=ha, va='center', fontsize=7.4, color=ps.INK)
        ax.set_xscale('log')
        ax.set(xlabel='Số tham số (thang log)', ylabel='RMSE test' + (' (mục tiêu ≠ 0)' if ds == 'sztaxi' else ''),
               title=f'{DSN[ds]}: {"5" if ds == "losloop" else "22"} ngày dữ liệu train' + (' (không vẽ T-GCN-RT 5.28)' if ds == 'sztaxi' else ''))
        ax.set_xlim(df['tham số'].min() / 3, df['tham số'].max() * 3)
    arch = ['GRU', 'T-GCN', 'STID', 'DCRNN', 'Graph WaveNet', 'STAEformer']
    h = [Line2D([], [], marker='o', ls='', ms=7, color=ARCH_C[a], label=a) for a in arch]
    h += [Line2D([], [], marker='o', ls='', ms=7, color=ps.INK2, label='chạy CPU'),
          Line2D([], [], marker='^', ls='', ms=7, color=ps.INK2, label='chạy GPU')]
    fig.legend(handles=h, loc='lower center', ncol=8, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle('Thêm tham số không giúp khi dữ liệu ít: Los-loop (trái) quá khớp, SZ-taxi (phải) gần như phẳng',
                 fontsize=11.5)
    fig.tight_layout(); fig.savefig(FIG / 'paper_params.png'); plt.close(fig)


# ------------------------------------------------------------------ 6. learning curves (validation)
def fig_learning():
    same = [('main', 'gru', 'GRU', ps.SERIES[0]), ('main', 'tgcn', 'T-GCN gốc', C_TGCN),
            ('modern_gpu', 'gwnet_res', 'Graph WaveNet + res (GPU)', ps.SERIES[2]),
            ('modern_gpu', 'staeformer_full', 'STAEformer đầy đủ (GPU)', ps.SERIES[4]),
            ('modern_gpu', 'staeformer', 'STAEformer gọn (GPU)', ps.SERIES[7])]
    spec = {'losloop': same, 'sztaxi': same}          # same models, same colours in both panels
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, ds in zip(axes, ('losloop', 'sztaxi')):
        for g, n, lab, c in spec[ds]:
            r = [x for x in runs(ds, g, n) if x['seed'] == 42]
            if not r: continue
            h = pd.read_csv(r[0]['dir'] / 'history.csv')
            best = int(h.epoch[h.val_mse_scaled.idxmin()])
            ax.plot(h.epoch, h.val_rmse_raw, color=c, lw=1.8, label=lab)
            yb = float(h.loc[h.epoch == best, 'val_rmse_raw'].iloc[0])
            ax.scatter([best], [yb], color=c, s=42, zorder=3, edgecolor=ps.SURFACE, lw=1.5)
            ax.annotate(f'{best}', (best, yb), xytext=(0, -11), textcoords='offset points', ha='center', fontsize=7.6,
                        color=ps.INK)
        ax.set(xlabel='Epoch (thang log)', ylabel='RMSE validation (đơn vị gốc)', title=f'{DSN[ds]}, seed 42',
               xscale='log')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle('RMSE validation theo epoch: mô hình lớn tốt nhất rất sớm rồi dao động hoặc xấu đi; T-GCN gốc hội tụ chậm\n'
                 '(chấm và số = epoch được chọn theo MSE chuẩn hóa trên validation, có thể lệch nhẹ khỏi điểm thấp nhất của RMSE đơn vị gốc)',
                 fontsize=10.5)
    fig.tight_layout(); fig.savefig(FIG / 'paper_learning.png'); plt.close(fig)


# ------------------------------------------------------------------ 7. error by horizon
def per_step(ds, rs=None, metrics=None):
    ms = [r['metrics'] for r in rs] if rs is not None else [metrics]
    view = [m.get('masked_nonzero', m) if ds == 'sztaxi' else m for m in ms]
    ks = list(view[0]['per_horizon'])
    x = [int(k[:-3]) for k in ks]
    return x, {met: np.mean([[v['per_horizon'][k][met] for k in ks] for v in view], 0) for met in ('RMSE', 'MAE')}


def key_models(ds):
    nn = ('modern', 'gwnet_res', 'Graph WaveNet (LL: + res, CPU; SZ: GPU)') if ds == 'losloop' else \
        ('modern_gpu', 'gwnet', 'Graph WaveNet (LL: + res, CPU; SZ: GPU)')
    return [('baselines', 'naive', 'Persistence', C_NAIVE), ('main', 'tgcn', 'T-GCN gốc (baseline)', C_TGCN),
            ('main', 'gru', 'GRU', ps.SERIES[0]), (nn[0], nn[1], nn[2], ps.SERIES[2]),
            ('modern', 'lgbm_best', 'LightGBM', ps.SERIES[3]), ('ensemble', final_tag(ds), 'Mô hình cuối (trộn)', C_FINAL)]


def fig_horizon():
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.4))
    for row, ds in enumerate(('losloop', 'sztaxi')):
        for g, n, lab, c in key_models(ds):
            rs = runs(ds, g, n)
            if not rs: continue
            x, m = per_step(ds, rs)
            for col, met in enumerate(('RMSE', 'MAE')):
                ax = axes[row, col]
                ax.plot(x, m[met], color=c, lw=2.4 if n in ('tgcn', 'blend_gpu', 'blend') else 1.7,
                        marker='o', ms=4 if len(x) > 6 else 6, label=lab)
        for col, met in enumerate(('RMSE', 'MAE')):
            ax = axes[row, col]
            ax.set(xlabel='Tầm dự báo (phút)', ylabel=met + (' (mục tiêu ≠ 0)' if ds == 'sztaxi' else ''),
                   title=f'{DSN[ds]}: {met} tại từng bước', xticks=x)
            if ds == 'sztaxi':        # persistence (5.8-6.2 / 4.1-4.4) would flatten every other curve
                ys = [l.get_ydata() for l in ax.get_lines() if l.get_label() != 'Persistence']
                lo, hi = min(map(min, ys)), max(map(max, ys))
                ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.25 * (hi - lo))
                _, pm = per_step(ds, runs(ds, 'baselines', 'naive'))
                ax.text(0.02, 0.96, f'Persistence ở ngoài khung: {pm[met].min():.2f}–{pm[met].max():.2f}',
                        transform=ax.transAxes, fontsize=8, color=ps.INK2, va='top')
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, -0.03))
    fig.suptitle('Sai số theo tầm dự báo (TB 3 seed; mô hình cuối = trộn theo tầm chọn trên validation)', fontsize=11.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(FIG / 'paper_horizon.png'); plt.close(fig)


# ------------------------------------------------------------------ 8. MAE by hour of day
def fig_hourly():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for ax, ds in zip(axes, ('losloop', 'sztaxi')):
        b = bundle_for(ds)
        iv = b.interval_min
        step = 60 // iv - 1
        for g, n, lab, c in [m for m in key_models(ds) if m[1] in ('naive', 'tgcn', 'lgbm_best', final_tag(ds))]:
            rs = runs(ds, g, n)
            yt, yp, t = mean_pred(rs)
            ts = b.timestamps[t + step]
            y = yt[:, step]; e = np.abs(yp[:, step] - y)
            valid = (y != 0) if ds == 'sztaxi' else np.ones_like(y, bool)
            hr = np.asarray(ts.hour)
            s = [e[hr == h][valid[hr == h]].mean() if (hr == h).any() else np.nan for h in range(24)]
            ax.plot(range(24), s, color=c, lw=2.2 if n in ('tgcn',) or n.startswith('blend') else 1.6, marker='o',
                    ms=3.5, label=lab)
        for a0, a1 in ((7, 9), (16, 19)):
            ax.axvspan(a0, a1, color=ps.GRID, alpha=.7, lw=0)
        ax.set(xlabel='Giờ trong ngày (thời điểm cần dự báo)', ylabel='MAE' + (' (mục tiêu ≠ 0)' if ds == 'sztaxi' else ''),
               title=f'{DSN[ds]}: dự báo trước 60 phút', xticks=range(0, 24, 3))
        ax.legend(fontsize=8, loc='upper left' if ds == 'losloop' else 'upper right')
    fig.suptitle('Sai số theo giờ trong ngày (vùng xám: giờ cao điểm ngày thường)', fontsize=11.5)
    fig.tight_layout(); fig.savefig(FIG / 'paper_hourly.png'); plt.close(fig)


# ------------------------------------------------------------------ 9. a forecast example at a congested sensor
def fig_example():
    ds = 'losloop'
    b = bundle_for(ds)
    sensor = '767542' if '767542' in [str(s) for s in b.sensor_ids] else str(b.sensor_ids[0])
    s = [str(x) for x in b.sensor_ids].index(sensor)
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.2), sharex=True)
    models = [m for m in key_models(ds) if m[1] in ('naive', 'tgcn', final_tag(ds))]
    for ax, minutes in zip(axes, (15, 60)):
        step = minutes // b.interval_min - 1
        yt, _, t = load_pred(runs(ds, 'baselines', 'naive')[0]['dir'])
        ts = b.timestamps[t + step]
        ax.plot(ts, yt[:, step, s], color=ps.INK, lw=2.2, label='Thực tế')
        for g, n, lab, c in models:
            _, yp, _ = mean_pred(runs(ds, g, n))
            ax.plot(ts, yp[:, step, s], color=c, lw=1.6, label=lab, alpha=.95)
        for day in pd.unique(ts.normalize()):
            d = pd.Timestamp(day)
            if d.dayofweek < 5:
                for a0, a1 in ((7, 9), (16, 19)):
                    ax.axvspan(d + pd.Timedelta(hours=a0), d + pd.Timedelta(hours=a1), color=ps.GRID, alpha=.7, lw=0)
        ax.set(ylabel='Tốc độ (mph)', title=f'Dự báo trước {minutes} phút', xlim=(ts[0], ts[-1]))
    axes[0].legend(loc='lower left', ncol=4, fontsize=8.5)
    fig.suptitle(f'Los-loop, cảm biến {sensor} trên toàn bộ tập test (vùng xám: giờ cao điểm)', fontsize=11.5)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / 'paper_example.png'); plt.close(fig)


def main():
    for f in (fig_pipeline, fig_tgcn_cell, fig_scatter, fig_forest, fig_params, fig_learning, fig_horizon, fig_hourly,
              fig_example):
        f(); print('done', f.__name__)


if __name__ == '__main__':
    main()
