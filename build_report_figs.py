"""
Build all 14 report figures from FinalReport_Combined.csv.
Style: Liberation Serif (Times New Roman drop-in), compact report sizing,
short titles, clear labels, 300 DPI for print.
"""

import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.patches as patches
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(r'D:\NYU\6 Senior 1 Graduate 1\Computer Electronic Devices - EFFICIENT AI AND HARDWARE ACCELERATOR DESIGN\Final Project\Final Report\Data Diagram\Output New')
OUT.mkdir(exist_ok=True)
DATA_PATH = r'D:\NYU\6 Senior 1 Graduate 1\Computer Electronic Devices - EFFICIENT AI AND HARDWARE ACCELERATOR DESIGN\Final Project\Final Report\FinalReport_Combined.csv'

# --- STYLE ---
NAVY = '#1f3a68'
ORANGE = '#e07a3c'
NAVY_DK = '#13284a'
ORANGE_DK = '#a8551c'
GREEN = '#3a7a4e'
RED = '#a83a3a'
GRAY = '#9a9a9a'
GREY_LT = '#cccccc'
GREY_TXT = '#555555'

mpl.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Liberation Serif', 'Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'font.size': 9,
    'axes.titlesize': 10,
    'axes.titleweight': 'bold',
    'axes.titlepad': 6,
    'axes.labelsize': 9,
    'axes.labelweight': 'normal',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#333333',
    'axes.linewidth': 0.8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'xtick.color': '#333333',
    'ytick.color': '#333333',
    'legend.fontsize': 8,
    'legend.frameon': False,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.facecolor': 'white',
    'figure.facecolor': 'white',
})

# ==============================================================
# DATA PREP
# ==============================================================
df = pd.read_csv(DATA_PATH)

def label_mode(lbl):
    if '_no_think_' in lbl or lbl.endswith('_no_think_base'): return 'no_think'
    if 'qwen3_4b_instruct_2507' in lbl: return 'specialized_nr'
    if 'qwen3_4b_thinking_2507' in lbl: return 'specialized_r'
    if '_instruct_' in lbl or lbl.endswith('_instruct_base'): return 'no_think'
    if '_think_' in lbl or lbl.endswith('_think_base'): return 'think'
    return 'other'

def label_size(lbl):
    for s in ['0_6b','14b','8b','4b']:  # check 14b before 4b to avoid substring match
        if s in lbl: return s
    return None

# Qwen3 same-family + 2507 specialized
qwen3 = df[df['family_id'].str.startswith('qwen3_')].copy()
qwen3['mode'] = qwen3['model_label'].apply(label_mode)
qwen3['size'] = qwen3['model_label'].apply(label_size)
qwen3['task_type'] = qwen3['dataset'].map({'gsm8k':'reasoning','bbh5':'reasoning',
                                            'arc_challenge':'general','mmlu10':'general'})

# Build baselines: within (project, family_id, mode, dataset)
def attach_baseline(work):
    base = work[work['variant']=='base'][['project','family_id','mode','dataset','accuracy']].rename(
        columns={'accuracy':'baseline_acc'})
    return work.merge(base, on=['project','family_id','mode','dataset'], how='left')

qwen3 = attach_baseline(qwen3)
qwen3['retention'] = qwen3['accuracy'] / qwen3['baseline_acc']

# Multi-family
mf = df[df['project']=='MultiFamily'].copy()
mf['task_type'] = mf['dataset'].map({'gsm8k':'reasoning','bbh5':'reasoning',
                                      'arc_challenge':'general','mmlu10':'general'})
base_mf = mf[mf['variant']=='base'][['family_id','thinking_condition','dataset','accuracy']].rename(
    columns={'accuracy':'baseline_acc'})
mf = mf.merge(base_mf, on=['family_id','thinking_condition','dataset'], how='left')
mf['retention'] = mf['accuracy'] / mf['baseline_acc']

# Helper: same-family subset (not 2507 specialized)
def sf_mask(d):
    return (d['family_id'].str.startswith('qwen3_') &
            d['family_id'].str.endswith('_family'))

# ==============================================================
# FIGURE 1 — Pruning procedure schematic
# ==============================================================
def fig1_schematic():
    fig, ax = plt.subplots(figsize=(7.0, 3.2))

    # Stage boxes
    stages = [
        (0.5, 'Trained\nQwen3 model', '#e8eef7'),
        (3.0, 'Score each\nGQA group\n‖Q‖² + ‖K‖² +\n‖V‖² + ‖O‖²', '#fde9d4'),
        (5.7, 'Rank globally\nacross layers\n(keep ≥ 4 per layer)', '#fde9d4'),
        (8.4, 'Physically\nremove rows /\ncolumns', '#d8e9d8'),
        (11.0, 'Pruned model\n(p10 / p20 / p30)', '#e8eef7'),
    ]
    for x, txt, color in stages:
        rect = patches.FancyBboxPatch((x, 0.4), 2.0, 1.7,
                                       boxstyle='round,pad=0.05', linewidth=1.0,
                                       facecolor=color, edgecolor='#333333')
        ax.add_patch(rect)
        ax.text(x + 1.0, 1.25, txt, ha='center', va='center', fontsize=8.5)

    # Arrows
    for x_from in [2.5, 5.0, 7.7, 10.4]:
        ax.annotate('', xy=(x_from + 0.5, 1.25), xytext=(x_from, 1.25),
                    arrowprops=dict(arrowstyle='->', lw=1.0, color='#555'))

    # Footnote explaining GQA
    ax.text(6.5, -0.05,
            'GQA group = one query-head group with its shared K/V heads in a single transformer layer.',
            ha='center', fontsize=7.5, color=GREY_TXT, style='italic')

    ax.text(0, 2.5, 'Figure 1.  One-shot structured pruning procedure (L2-magnitude on GQA groups).',
            fontsize=10, fontweight='bold')

    ax.set_xlim(-0.1, 13.2)
    ax.set_ylim(-0.4, 2.8)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(OUT / 'fig01_procedure.png')
    plt.close()
    print('✓ fig01')


# ==============================================================
# FIGURE 2 — Retention curves: reasoning vs general, by mode
# ==============================================================
def fig2_retention_curves():
    fig, ax = plt.subplots(figsize=(5.2, 3.4))

    d = qwen3[sf_mask(qwen3) & qwen3['variant'].isin(['p10','p20','p30'])]
    agg = d.groupby(['mode','task_type','variant'])['retention'].mean().unstack()
    agg = agg[['p10','p20','p30']] * 100
    ratios = [10, 20, 30]

    styles = {
        ('no_think','general'):   (NAVY, '-', 'o',  'no-think × general'),
        ('no_think','reasoning'): (NAVY, '--','s',  'no-think × reasoning'),
        ('think','general'):      (ORANGE,'-', 'o', 'think × general'),
        ('think','reasoning'):    (ORANGE,'--','s', 'think × reasoning'),
    }
    for (mode, task), (color, ls, mk, lab) in styles.items():
        if (mode, task) in agg.index:
            vals = agg.loc[(mode, task)].values
            ax.plot(ratios, vals, ls, marker=mk, color=color,
                    linewidth=1.6, markersize=6,
                    markerfacecolor=color, markeredgecolor='white', markeredgewidth=0.8,
                    label=lab)
            # numeric label
            for r, v in zip(ratios, vals):
                if not np.isnan(v):
                    ax.text(r + 0.5, v + 1.5, f'{v:.0f}', fontsize=7.5, color=color)

    ax.axhline(50, color=RED, ls=':', lw=0.8, alpha=0.6)
    ax.set_xticks(ratios)
    ax.set_xticklabels(['10%','20%','30%'])
    ax.set_xlabel('Pruning ratio')
    ax.set_ylabel('Retention (%)')
    ax.set_ylim(-3, 75)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
    ax.set_title('Figure 2.  Retention by mode and task type (Qwen3 same-family)', loc='left')
    ax.legend(loc='upper right', ncol=1)
    ax.yaxis.grid(True, ls=':', alpha=0.4, zorder=0)
    plt.tight_layout()
    plt.savefig(OUT / 'fig02_retention_curves.png')
    plt.close()
    print('✓ fig02')


# ==============================================================
# FIGURE 3 — Mode × task interaction at p10/p20/p30
# ==============================================================
def fig3_interaction():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)

    d = qwen3[sf_mask(qwen3) & qwen3['variant'].isin(['p10','p20','p30'])]
    agg = d.groupby(['mode','task_type','variant'])['retention'].mean().unstack()

    ratios = ['p10','p20','p30']
    titles = ['(a) p10','(b) p20','(c) p30']
    cats = ['General', 'Reasoning']
    x = np.arange(len(cats))
    w = 0.35

    for i, (ax, var, ttl) in enumerate(zip(axes, ratios, titles)):
        nt = [agg.loc[('no_think','general'), var]*100, agg.loc[('no_think','reasoning'), var]*100]
        tt = [agg.loc[('think','general'),    var]*100, agg.loc[('think','reasoning'),    var]*100]
        b1 = ax.bar(x - w/2, nt, w, color=NAVY, label='no-think', edgecolor='white', linewidth=0.6)
        b2 = ax.bar(x + w/2, tt, w, color=ORANGE, label='think', edgecolor='white', linewidth=0.6)
        for b, v in zip(b1, nt):
            ax.text(b.get_x()+b.get_width()/2, v+1.0, f'{v:.0f}', ha='center', fontsize=7.5, color=NAVY_DK)
        for b, v in zip(b2, tt):
            ax.text(b.get_x()+b.get_width()/2, v+1.0, f'{v:.0f}', ha='center', fontsize=7.5, color=ORANGE_DK)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=8.5)
        ax.set_title(ttl, fontsize=9.5, loc='center')
        ax.set_ylim(0, 75)
        if i == 0:
            ax.set_ylabel('Retention (%)')
            ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
        ax.yaxis.grid(True, ls=':', alpha=0.4, zorder=0)
        if i == 0:
            ax.legend(loc='upper right', fontsize=8)

    fig.suptitle('Figure 3.  Mode × task interaction across pruning ratios (Qwen3 same-family)',
                 fontsize=10, fontweight='bold', x=0.02, y=1.02, ha='left')
    plt.tight_layout()
    plt.savefig(OUT / 'fig03_interaction.png')
    plt.close()
    print('✓ fig03')


# ==============================================================
# FIGURE 4 — Per-dataset retention
# ==============================================================
def fig4_per_dataset():
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.5), sharey=True)

    datasets = [('gsm8k','GSM8K'), ('bbh5','BBH'),
                ('arc_challenge','ARC'), ('mmlu10','MMLU')]
    d = qwen3[sf_mask(qwen3) & qwen3['variant'].isin(['p10','p20','p30'])]
    agg = d.groupby(['mode','dataset','variant'])['retention'].mean().unstack()
    ratios = [10, 20, 30]

    for ax, (key, name) in zip(axes, datasets):
        for mode, color, mk in [('no_think', NAVY,'o'), ('think', ORANGE,'s')]:
            if (mode, key) in agg.index:
                vals = agg.loc[(mode, key)][['p10','p20','p30']].values * 100
                ax.plot(ratios, vals, '-', marker=mk, color=color, lw=1.4, ms=5,
                        markerfacecolor=color, markeredgecolor='white', markeredgewidth=0.7,
                        label=mode.replace('_','-'))
        ax.set_title(name, fontsize=9.5)
        ax.set_xticks(ratios)
        ax.set_xticklabels(['10','20','30'], fontsize=8)
        ax.set_xlabel('Prune %', fontsize=8.5)
        ax.set_ylim(-5, 100)
        if ax is axes[0]:
            ax.set_ylabel('Retention (%)')
            ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
            ax.legend(loc='upper right', fontsize=7.5)
        ax.yaxis.grid(True, ls=':', alpha=0.4)

    fig.suptitle('Figure 4.  Per-dataset retention (Qwen3 same-family)',
                 fontsize=10, fontweight='bold', x=0.02, y=1.03, ha='left')
    plt.tight_layout()
    plt.savefig(OUT / 'fig04_per_dataset.png')
    plt.close()
    print('✓ fig04')


# ==============================================================
# FIGURE 5 — Size scaling
# ==============================================================
def fig5_size_scaling():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)

    d = qwen3[sf_mask(qwen3) & qwen3['variant'].isin(['p10','p20','p30'])]
    agg = d.groupby(['size','mode','variant'])['retention'].mean().unstack() * 100
    ratios = [10, 20, 30]

    size_order = ['0_6b','4b','8b','14b']
    size_label = {'0_6b':'0.6B','4b':'4B','8b':'8B','14b':'14B'}
    colors_size = {'0_6b':'#9bb1c9','4b':'#4f6f99','8b':'#2c4a75','14b':'#0f2750'}

    for ax, mode, title in [(axes[0],'no_think','(a) no-think'),
                             (axes[1],'think','(b) think')]:
        for sz in size_order:
            if (sz, mode) in agg.index:
                vals = agg.loc[(sz, mode)][['p10','p20','p30']].values
                ax.plot(ratios, vals, '-o', color=colors_size[sz], lw=1.4, ms=5,
                        markerfacecolor=colors_size[sz], markeredgecolor='white', markeredgewidth=0.6,
                        label=size_label[sz])
        ax.set_xticks(ratios)
        ax.set_xticklabels(['10%','20%','30%'])
        ax.set_xlabel('Pruning ratio')
        ax.set_title(title, fontsize=9.5)
        ax.set_ylim(-5, 80)
        ax.yaxis.grid(True, ls=':', alpha=0.4)
        if ax is axes[0]:
            ax.set_ylabel('Retention (%)')
            ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
        ax.legend(title='Model size', loc='upper right', fontsize=7.5, title_fontsize=8)

    fig.suptitle('Figure 5.  Retention vs pruning ratio, by model size (Qwen3 same-family)',
                 fontsize=10, fontweight='bold', x=0.02, y=1.02, ha='left')
    plt.tight_layout()
    plt.savefig(OUT / 'fig05_size_scaling.png')
    plt.close()
    print('✓ fig05')


# ==============================================================
# FIGURE 6 — Cross-family retention dumbbell (complete)
# ==============================================================
def fig6_cross_family_dumbbell():
    fig, ax = plt.subplots(figsize=(7.0, 3.6))

    families_map = {
        'family_6_llama_8b':         'Llama-3.1-8B',
        'family_4_smollm3':          'SmolLM3-3B',
        'family_1_qwen3_4b_2507':    'Qwen3-4B-2507',
        'family_2_qwen25_math_1_5b': 'Qwen2.5-Math-1.5B',
        'family_3_phi4_mini':        'Phi-4-mini',
        'family_5_qwen25_math_7b':   'Qwen2.5-Math-7B',
    }

    d = mf[mf['variant']=='p20']
    agg = d.groupby(['family_id','thinking_condition'])['retention'].mean().unstack() * 100

    rows = []
    for fid, lbl in families_map.items():
        nr = agg.loc[fid,'nonreasoning'] if fid in agg.index else 0
        r  = agg.loc[fid,'reasoning']    if fid in agg.index else 0
        rows.append((lbl, nr, r))
    # order by max of the two (largest baseline → top)
    rows.sort(key=lambda x: max(x[1], x[2]), reverse=True)
    y = np.arange(len(rows))

    for yi, (_, nr, r) in zip(y, rows):
        lo, hi = (min(nr,r), max(nr,r))
        ax.plot([lo, hi], [yi, yi], color=GREY_LT, lw=2.0, zorder=2)

    nrs = [r[1] for r in rows]
    rs  = [r[2] for r in rows]
    ax.scatter(rs,  y, s=110, color=ORANGE, zorder=3, edgecolor='white', lw=1.0,
               label='Reasoning')
    ax.scatter(nrs, y, s=70,  color=NAVY,   zorder=4, edgecolor='white', lw=0.8,
               label='Non-reasoning')

    for yi, (_, nr, r) in zip(y, rows):
        # values labels
        if abs(nr - r) < 1.5:
            ax.text(max(nr, r) + 2, yi, f'{nr:.0f} / {r:.0f}', va='center', fontsize=7.5, color='#444')
        else:
            ax.text(nr + 1.5, yi - 0.18, f'{nr:.0f}', va='center', fontsize=7.5, color=NAVY_DK, fontweight='bold')
            ax.text(r  + 1.5, yi + 0.18, f'{r:.0f}',  va='center', fontsize=7.5, color=ORANGE_DK, fontweight='bold')

    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9)
    ax.set_xlabel('Mean accuracy retention at p20 (%)')
    ax.set_xlim(-5, 115)
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
    ax.set_title('Figure 6.  Cross-family retention at p20 — direction varies by family', loc='left')
    ax.legend(loc='lower right')
    ax.xaxis.grid(True, ls=':', alpha=0.4, zorder=0)
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUT / 'fig06_cross_family.png')
    plt.close()
    print('✓ fig06')


# ==============================================================
# FIGURE 7 — Failure-mode stacked bars with p20/p30
# ==============================================================
def fig7_failure_modes():
    fig, ax = plt.subplots(figsize=(7.2, 3.2))

    d = qwen3[sf_mask(qwen3) & qwen3['variant'].isin(['p10','p20','p30'])].copy()
    d['correct'] = d['accuracy']
    d['parsed_wrong'] = d['parse_rate'] - d['accuracy']
    d['unparseable']  = 1 - d['parse_rate']
    agg = d.groupby(['mode','task_type','variant'])[['correct','parsed_wrong','unparseable','truncation_rate']].mean()

    # Order: (no_think general, no_think reasoning, think general, think reasoning) × (p10,p20,p30)
    combos = []
    for mode in ['no_think','think']:
        for task in ['general','reasoning']:
            for var in ['p10','p20','p30']:
                combos.append((mode, task, var))

    cats = [f'{m.replace("_","-")}\n{t}\n{v}' for m,t,v in combos]
    correct = [agg.loc[c,'correct']*100 for c in combos]
    wrong   = [agg.loc[c,'parsed_wrong']*100 for c in combos]
    unp     = [agg.loc[c,'unparseable']*100 for c in combos]
    trunc   = [agg.loc[c,'truncation_rate']*100 for c in combos]

    x = np.arange(len(combos))
    w = 0.7
    ax.bar(x, correct, w, color=GREEN, label='Correct', edgecolor='white', lw=0.4)
    ax.bar(x, wrong, w, bottom=correct, color='#d4a64a', label='Parsed but wrong', edgecolor='white', lw=0.4)
    ax.bar(x, unp,   w, bottom=np.array(correct)+np.array(wrong),
           color=RED, label='Unparseable', edgecolor='white', lw=0.4)
    # truncation dot
    ax.scatter(x, trunc, s=22, color='black', zorder=5, label='Truncation rate', edgecolor='white', lw=0.6)

    # group separators
    for sep in [2.5, 5.5, 8.5]:
        ax.axvline(sep, color='#bbbbbb', lw=0.4, ls='--')

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7)
    ax.set_ylabel('Percentage of examples')
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
    ax.set_title('Figure 7.  Failure-mode breakdown by mode × task × pruning ratio', loc='left')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8)
    ax.yaxis.grid(True, ls=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT / 'fig07_failure_modes.png')
    plt.close()
    print('✓ fig07')


# ==============================================================
# FIGURE 8 — 2507 specialized
# ==============================================================
def fig8_specialized():
    fig, ax = plt.subplots(figsize=(5.5, 3.2))

    spec = qwen3[qwen3['family_id'].isin(['qwen3_4b_instruct_2507','qwen3_4b_thinking_2507'])]
    agg = spec[spec['variant']!='base'].groupby(['family_id','task_type','variant'])['retention'].mean().unstack() * 100

    cats = ['Instruct-2507\ngeneral', 'Instruct-2507\nreasoning',
            'Thinking-2507\ngeneral', 'Thinking-2507\nreasoning']
    p20 = [
        agg.loc[('qwen3_4b_instruct_2507','general'),'p20'],
        agg.loc[('qwen3_4b_instruct_2507','reasoning'),'p20'],
        agg.loc[('qwen3_4b_thinking_2507','general'),'p20'],
        agg.loc[('qwen3_4b_thinking_2507','reasoning'),'p20'],
    ]
    p30 = [
        agg.loc[('qwen3_4b_instruct_2507','general'),'p30'],
        agg.loc[('qwen3_4b_instruct_2507','reasoning'),'p30'],
        agg.loc[('qwen3_4b_thinking_2507','general'),'p30'],
        agg.loc[('qwen3_4b_thinking_2507','reasoning'),'p30'],
    ]
    x = np.arange(len(cats))
    w = 0.36
    b1 = ax.bar(x - w/2, p20, w, color=NAVY,   label='p20', edgecolor='white', lw=0.5)
    b2 = ax.bar(x + w/2, p30, w, color=ORANGE, label='p30', edgecolor='white', lw=0.5)
    for b, v in zip(b1, p20):
        ax.text(b.get_x()+b.get_width()/2, v+1.5, f'{v:.0f}', ha='center', fontsize=7.5, color=NAVY_DK)
    for b, v in zip(b2, p30):
        ax.text(b.get_x()+b.get_width()/2, v+1.5, f'{v:.0f}', ha='center', fontsize=7.5, color=ORANGE_DK)

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel('Retention (%)')
    ax.set_ylim(0, 110)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
    ax.set_title('Figure 8.  Specialized 2507: pruning separates reasoning from knowledge', loc='left')
    ax.legend(loc='upper right')
    ax.yaxis.grid(True, ls=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT / 'fig08_specialized_2507.png')
    plt.close()
    print('✓ fig08')


# ==============================================================
# FIGURE 9 — Per-family per-task heatmap
# ==============================================================
def fig9_cross_family_heatmap():
    fig, ax = plt.subplots(figsize=(6.8, 3.8))

    families_map = {
        'family_1_qwen3_4b_2507':    'Qwen3-4B-2507',
        'family_2_qwen25_math_1_5b': 'Qwen2.5-Math-1.5B',
        'family_3_phi4_mini':        'Phi-4-mini',
        'family_4_smollm3':          'SmolLM3-3B',
        'family_5_qwen25_math_7b':   'Qwen2.5-Math-7B',
        'family_6_llama_8b':         'Llama-3.1-8B',
    }

    d = mf[mf['variant']=='p20']
    agg = d.groupby(['family_id','thinking_condition','task_type'])['retention'].mean().unstack(level=[1,2]) * 100

    cols = [('nonreasoning','general'),('nonreasoning','reasoning'),
            ('reasoning','general'),('reasoning','reasoning')]
    col_labels = ['NR ×\ngeneral','NR ×\nreasoning','R ×\ngeneral','R ×\nreasoning']
    fams = list(families_map.keys())
    data = np.array([[agg.loc[f, c] if (f in agg.index and c in agg.columns) else 0 for c in cols] for f in fams])

    cmap = mpl.colors.LinearSegmentedColormap.from_list('rg',
                ['#e6f0e6','#bcdfbc','#88c388','#3a8a4f','#1f6536'])
    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=110, aspect='auto')

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(col_labels, fontsize=8.5)
    ax.set_yticks(np.arange(len(fams)))
    ax.set_yticklabels([families_map[f] for f in fams], fontsize=9)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i,j]
            tc = 'white' if v > 55 else '#1a1a1a'
            ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=9, color=tc, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label('Retention (%)', fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ax.set_title('Figure 9.  Per-family heterogeneity at p20 (NR = non-reasoning, R = reasoning)', loc='left')
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(left=False, bottom=False)
    plt.tight_layout()
    plt.savefig(OUT / 'fig09_family_heterogeneity.png')
    plt.close()
    print('✓ fig09')


# ==============================================================
# FIGURE 10 — Degenerate-output heatmap (complete)
# ==============================================================
def fig10_degenerate_heatmap():
    fig, ax = plt.subplots(figsize=(5.5, 3.6))

    families_map = {
        'family_3_phi4_mini':        'Phi-4-mini',
        'family_5_qwen25_math_7b':   'Qwen2.5-Math-7B',
        'family_2_qwen25_math_1_5b': 'Qwen2.5-Math-1.5B',
        'family_4_smollm3':          'SmolLM3-3B',
        'family_1_qwen3_4b_2507':    'Qwen3-4B-2507',
        'family_6_llama_8b':         'Llama-3.1-8B',
    }
    d = mf[mf['variant']=='p20']
    agg = d.groupby(['family_id','thinking_condition'])['degenerate_rate'].mean().unstack() * 100

    cols = ['nonreasoning','reasoning']
    fams = list(families_map.keys())
    data = np.array([[agg.loc[f, c] if (f in agg.index and c in agg.columns) else 0 for c in cols] for f in fams])

    cmap = mpl.colors.LinearSegmentedColormap.from_list('rd',
                ['#ffffff','#fde2c4','#e07a3c','#a8551c','#5a2c0d'])
    im = ax.imshow(data, cmap=cmap, vmin=0, vmax=100, aspect='auto')

    ax.set_xticks([0,1]); ax.set_xticklabels(['Non-reasoning','Reasoning'], fontsize=9)
    ax.set_yticks(np.arange(len(fams)))
    ax.set_yticklabels([families_map[f] for f in fams], fontsize=9)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i,j]
            tc = 'white' if v > 55 else '#1a1a1a'
            ax.text(j, i, f'{v:.0f}%', ha='center', va='center', fontsize=9.5, color=tc, fontweight='bold')

    cbar = plt.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cbar.set_label('Degenerate output rate (%)', fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    ax.set_title('Figure 10.  Degenerate-output rate at p20 by family', loc='left')
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(left=False, bottom=False)
    plt.tight_layout()
    plt.savefig(OUT / 'fig10_degenerate.png')
    plt.close()
    print('✓ fig10')


# ==============================================================
# FIGURE 11 — Efficiency vs capability scatter
# ==============================================================
def fig11_efficiency_scatter():
    fig, ax = plt.subplots(figsize=(6.4, 3.6))

    # Build merged retention + bench64 throughput for Qwen3 same-family p10/p20/p30
    d = qwen3[sf_mask(qwen3) & qwen3['variant'].isin(['p10','p20','p30'])].copy()

    # base bench throughput per (mode, size, project)
    base_thru = df[(df['variant']=='base') & df['bench64_present'].eq(1)].copy()
    base_thru['mode'] = base_thru['model_label'].apply(label_mode)
    base_thru['size'] = base_thru['model_label'].apply(label_size)
    base_t = base_thru.groupby(['project','size','mode'])['bench64_tokens_per_sec'].mean().reset_index()
    base_t = base_t.rename(columns={'bench64_tokens_per_sec':'base_tps'})

    d_th = df[df['bench64_present'].eq(1) & df['variant'].isin(['p10','p20','p30'])].copy()
    d_th['mode'] = d_th['model_label'].apply(label_mode)
    d_th['size'] = d_th['model_label'].apply(label_size)
    th_agg = d_th.groupby(['project','size','mode','variant'])['bench64_tokens_per_sec'].mean().reset_index()
    th_agg = th_agg.merge(base_t, on=['project','size','mode'], how='left')
    th_agg['speedup'] = th_agg['bench64_tokens_per_sec'] / th_agg['base_tps']

    # mean retention per (project, size, mode, variant, task_type)
    ret_agg = d.groupby(['project','size','mode','variant','task_type'])['retention'].mean().reset_index()

    merged = ret_agg.merge(th_agg[['project','size','mode','variant','speedup']],
                            on=['project','size','mode','variant'], how='left')

    for tt, color, marker, lab in [('general', NAVY, 'o','General'),
                                     ('reasoning', ORANGE, 's','Reasoning')]:
        sub = merged[merged['task_type']==tt]
        ax.scatter(sub['speedup'], sub['retention']*100, color=color, s=44,
                   alpha=0.85, edgecolor='white', lw=0.6, marker=marker, label=lab, zorder=3)

    ax.axvline(1.0, color='#888', ls=':', lw=0.7)
    ax.axhline(50,  color=RED,    ls=':', lw=0.7)
    ax.set_xlabel('Throughput vs base (×)')
    ax.set_ylabel('Retention (%)')
    ax.set_xlim(0.85, 1.08)
    ax.set_ylim(-5, 90)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
    ax.set_title('Figure 11.  Pruning yields ~no throughput gain across all conditions', loc='left')
    ax.legend(loc='upper left')
    ax.yaxis.grid(True, ls=':', alpha=0.4)
    ax.xaxis.grid(True, ls=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT / 'fig11_efficiency_scatter.png')
    plt.close()
    print('✓ fig11')


# ==============================================================
# FIGURE 12 — Parse-rate decay by mode and ratio
# ==============================================================
def fig12_parse_truncation():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharex=True)

    d = qwen3[sf_mask(qwen3)].copy()
    agg = d.groupby(['mode','variant'])[['parse_rate','truncation_rate']].mean()

    vars_order = ['base','p10','p20','p30']
    x = np.arange(len(vars_order))

    for ax, col, title, ylab in [(axes[0],'parse_rate', '(a) Parse rate', 'Parse rate (%)'),
                                  (axes[1],'truncation_rate','(b) Truncation rate', 'Truncation rate (%)')]:
        for mode, color, mk in [('no_think', NAVY, 'o'), ('think', ORANGE, 's')]:
            vals = [agg.loc[(mode, v), col]*100 if (mode, v) in agg.index else np.nan for v in vars_order]
            ax.plot(x, vals, '-', marker=mk, color=color, lw=1.4, ms=5,
                    markerfacecolor=color, markeredgecolor='white', markeredgewidth=0.7,
                    label=mode.replace('_','-'))
            for xi, v in zip(x, vals):
                if not np.isnan(v):
                    ax.text(xi, v + (3 if mode=='think' else -5), f'{v:.0f}',
                            ha='center', fontsize=7, color=color)
        ax.set_xticks(x); ax.set_xticklabels(vars_order)
        ax.set_xlabel('Variant')
        ax.set_title(title, fontsize=9.5)
        ax.set_ylim(-5, 110)
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
        ax.yaxis.grid(True, ls=':', alpha=0.4)
        if ax is axes[0]:
            ax.set_ylabel(ylab)
            ax.legend(loc='lower left', fontsize=8)
        else:
            ax.set_ylabel(ylab)

    fig.suptitle('Figure 12.  Output-format reliability across pruning (Qwen3 same-family)',
                 fontsize=10, fontweight='bold', x=0.02, y=1.02, ha='left')
    plt.tight_layout()
    plt.savefig(OUT / 'fig12_parse_truncation.png')
    plt.close()
    print('✓ fig12')


# ==============================================================
# FIGURE 13 — Memory savings table
# ==============================================================
def fig13_memory_table():
    fig, ax = plt.subplots(figsize=(6.8, 3.4))

    # Pull from EfficiencySummaryCombined (resident model memory) — same numbers as earlier chart 14
    models = [('Qwen3-4B no-think', [7.492, 7.315, 7.138, 6.968]),
              ('Qwen3-4B think',    [7.492, 7.315, 7.138, 6.968]),
              ('Qwen3-8B no-think', [15.256, 14.973, 14.690, 14.417]),
              ('Qwen3-8B think',    [15.256, 14.973, 14.690, 14.417]),
              ('Qwen3-14B no-think',[27.508, 27.039, 26.571, 26.102]),
              ('Qwen3-14B think',   [27.508, 27.039, 26.571, 26.102])]
    variants = ['p0', 'p10', 'p20', 'p30']
    pcts = ['0%', '10%', '20%', '30%']

    cell_w, cell_h = 1.5, 0.85
    nrows = len(models); ncols = len(variants)

    base_color_by_row = {0:'#1f3a68',1:'#1f3a68',2:'#7a2000',3:'#7a2000',4:'#1e4d10',5:'#1e4d10'}
    alphas = [0.18, 0.40, 0.65, 0.92]

    def blend(hex_col, a):
        hh = hex_col.lstrip('#')
        r,g,b = (int(hh[i:i+2],16)/255 for i in (0,2,4))
        return (1-a*(1-r), 1-a*(1-g), 1-a*(1-b))

    for i, (mname, vals) in enumerate(models):
        for j, v in enumerate(vals):
            x = j*cell_w
            y = (nrows-1-i)*cell_h
            color = blend(base_color_by_row[i], alphas[j])
            tc = '#111' if alphas[j] < 0.55 else 'white'
            ax.add_patch(patches.Rectangle((x,y), cell_w, cell_h, facecolor=color,
                                            edgecolor='white', linewidth=1.5))
            ax.text(x+cell_w/2, y+cell_h/2, f'{v:.2f}', ha='center', va='center',
                    fontsize=9, fontweight='bold', color=tc)
    # column headers
    for j, (v, p) in enumerate(zip(variants, pcts)):
        x = j*cell_w + cell_w/2
        ax.text(x, nrows*cell_h + 0.32, v, ha='center', fontsize=10, fontweight='bold')
        ax.text(x, nrows*cell_h + 0.14, p, ha='center', fontsize=8, style='italic', color=GREY_TXT)
    # row labels
    for i, (mname, vals) in enumerate(models):
        y = (nrows-1-i)*cell_h + cell_h/2
        ax.text(-0.1, y, mname, ha='right', va='center', fontsize=9)
        saved = (vals[0]-vals[3])/vals[0]*100
        ax.text(ncols*cell_w + 0.15, y, f'↓{saved:.1f}%', ha='left', va='center',
                fontsize=8, color=GREY_TXT, style='italic')
    # separators between size groups
    for sep_y in [2*cell_h, 4*cell_h]:
        ax.plot([-2.3, ncols*cell_w + 1.4], [sep_y, sep_y], color='#bbbbbb', ls='--', lw=0.6)

    ax.text(-2.3, nrows*cell_h + 0.75, 'Figure 13.  Resident model memory (GB)',
            fontsize=10, fontweight='bold')

    ax.set_xlim(-2.4, ncols*cell_w + 1.5)
    ax.set_ylim(-0.4, nrows*cell_h + 1.0)
    ax.axis('off')
    plt.tight_layout()
    plt.savefig(OUT / 'fig13_memory_table.png')
    plt.close()
    print('✓ fig13')


# ==============================================================
# FIGURE 14 — Attention vs total params, explaining bounded memory savings
# ==============================================================
def fig14_attention_fraction():
    fig, ax = plt.subplots(figsize=(6.4, 3.4))

    # Use the Qwen3 base rows
    base = df[(df['variant']=='base') & df['family_id'].isin([
        'qwen3_0_6b_family','qwen3_4b_family','qwen3_8b_family','qwen3_14b_family'])].copy()
    base['size'] = base['model_label'].apply(label_size)
    # take first row per size (parameter counts are constant per checkpoint)
    by_size = base.groupby('size').first().reset_index()
    size_order = ['0_6b','4b','8b','14b']
    by_size = by_size.set_index('size').loc[size_order].reset_index()
    by_size['attn_pct'] = 100 * by_size['attention_parameters'] / by_size['total_parameters']
    by_size['mlp_other_pct'] = 100 - by_size['attn_pct']
    size_label = {'0_6b':'0.6B','4b':'4B','8b':'8B','14b':'14B'}

    cats = [size_label[s] for s in by_size['size']]
    attn = by_size['attn_pct'].values
    other = by_size['mlp_other_pct'].values
    x = np.arange(len(cats))

    b1 = ax.bar(x, attn, 0.55, color=ORANGE, label='Attention (pruned)', edgecolor='white', lw=0.5)
    b2 = ax.bar(x, other, 0.55, bottom=attn, color='#cccccc', label='MLP & other (not pruned)', edgecolor='white', lw=0.5)
    for b, v in zip(b1, attn):
        ax.text(b.get_x()+b.get_width()/2, v/2, f'{v:.1f}%', ha='center', va='center',
                fontsize=8.5, fontweight='bold', color='white')
    for b, v, ot in zip(b2, attn, other):
        ax.text(b.get_x()+b.get_width()/2, v + ot/2, f'{ot:.1f}%', ha='center', va='center',
                fontsize=8.5, color='#333')

    # Annotation: 30% pruning of attention only
    ax.text(len(cats)-0.5, 110, '30% attention pruning →\n~5–7% of total params',
            ha='right', fontsize=8, style='italic', color=GREY_TXT,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#f7f1e8', edgecolor='#bbbbbb', lw=0.6))

    ax.set_xticks(x); ax.set_xticklabels(cats)
    ax.set_xlabel('Qwen3 model size')
    ax.set_ylabel('Parameter share (%)')
    ax.set_ylim(0, 120)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(decimals=0))
    ax.set_title('Figure 14.  Why memory savings are bounded — attention is a minority of params', loc='left')
    ax.legend(loc='upper left', fontsize=8)
    ax.yaxis.grid(True, ls=':', alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT / 'fig14_attention_fraction.png')
    plt.close()
    print('✓ fig14')


# ==============================================================
# RUN
# ==============================================================
if __name__ == '__main__':
    fig1_schematic()
    fig2_retention_curves()
    fig3_interaction()
    fig4_per_dataset()
    fig5_size_scaling()
    fig6_cross_family_dumbbell()
    fig7_failure_modes()
    fig8_specialized()
    fig9_cross_family_heatmap()
    fig10_degenerate_heatmap()
    fig11_efficiency_scatter()
    fig12_parse_truncation()
    fig13_memory_table()
    fig14_attention_fraction()
    print('\nAll figures saved to:', OUT)
