import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
from pathlib import Path

# Adjust output path as needed
OUT = Path(r'D:\NYU\6 Senior 1 Graduate 1\Computer Electronic Devices - EFFICIENT AI AND HARDWARE ACCELERATOR DESIGN\Final Project\Final Report\Data Diagram\Output New')
OUT.mkdir(parents=True, exist_ok=True)

NAVY   = '#1f3a68'
ORANGE = '#e07a3c'
GREEN  = '#3a7a4e'
GRAY   = '#9a9a9a'
GREY_T = '#555555'

mpl.rcParams.update({
    'font.family':'serif',
    'font.serif':['Liberation Serif','Times New Roman','DejaVu Serif'],
    'mathtext.fontset':'stix',
    'font.size':9,
    'axes.titlesize':10,
    'axes.titleweight':'bold',
    'axes.titlepad':6,
    'axes.labelsize':9,
    'axes.spines.top':False,
    'axes.spines.right':False,
    'axes.edgecolor':'#333',
    'axes.linewidth':0.8,
    'xtick.labelsize':8,'ytick.labelsize':8,
    'legend.fontsize':8,'legend.frameon':False,
    'savefig.dpi':300,'savefig.bbox':'tight',
    'savefig.facecolor':'white','figure.facecolor':'white',
})

# Path to your CSV
DATA_PATH = r'D:\NYU\6 Senior 1 Graduate 1\Computer Electronic Devices - EFFICIENT AI AND HARDWARE ACCELERATOR DESIGN\Final Project\Final Report\FinalReport_Combined.csv'
df = pd.read_csv(DATA_PATH)

def label_size(lbl):
    for s in ['0_6b','14b','8b','4b']:
        if s in lbl: return s
    return None

def label_mode(lbl):
    if '_no_think_' in lbl or lbl.endswith('_no_think_base'): return 'no_think'
    if '_instruct_' in lbl or lbl.endswith('_instruct_base'): return 'no_think'
    return 'think'

# Only Qwen3 same-family with both 64 and 512 benchmarks
q = df[(df['family_id'].str.endswith('_family')) &
       (df['family_id'].str.startswith('qwen3_')) &
       (df['bench64_present']==1) & (df['bench512_present']==1)].copy()
q['size'] = q['model_label'].apply(label_size)
q['mode'] = q['model_label'].apply(label_mode)

# Aggregate to one row per (project, size, mode, variant)
agg = q.groupby(['project','size','mode','variant']).agg({
    'bench64_mean_latency_sec':'mean',
    'bench512_mean_latency_sec':'mean'}).reset_index()

# Get base for each (project, size, mode)
base = agg[agg['variant']=='base'][['project','size','mode',
        'bench64_mean_latency_sec','bench512_mean_latency_sec']].rename(
    columns={'bench64_mean_latency_sec':'base_64','bench512_mean_latency_sec':'base_512'})
agg = agg.merge(base, on=['project','size','mode'])
agg['speedup_64']  = agg['base_64']  / agg['bench64_mean_latency_sec']
agg['speedup_512'] = agg['base_512'] / agg['bench512_mean_latency_sec']

# Implied per-token decode time (linear decomposition)
agg['decode_ms_per_tok'] = (agg['bench512_mean_latency_sec'] -
                            agg['bench64_mean_latency_sec']) * 1000 / 448.0

# =====================================================
# Figure layout: 1 row x 3 panels
# =====================================================
fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))

# Define colors and markers globally for variants
colors = {'base':'#222222', 'p10':NAVY, 'p20':ORANGE, 'p30':GREEN}
markers = {'base':'D', 'p10':'o','p20':'s','p30':'^'}
variants_to_plot = ['base', 'p10', 'p20', 'p30']

# ---------- Panel (a): speedup_64 vs speedup_512 ----------
ax = axes[0]
for var in variants_to_plot:
    sub = agg[agg['variant']==var]
    # Set a higher z-order for base to make sure the marker is visible over the lines
    z_ord = 1 if var == 'base' else 2
    ax.scatter(sub['speedup_64'], sub['speedup_512'], s=44, alpha=0.85,
               color=colors[var], marker=markers[var], edgecolor='white', lw=0.6,
               label=f'{var}', zorder=z_ord)

# diagonal
ax.plot([0.85, 1.10], [0.85, 1.10], color=GRAY, ls=':', lw=0.8, zorder=0)
ax.axhline(1.0, color='#ccc', lw=0.5, zorder=0)
ax.axvline(1.0, color='#ccc', lw=0.5, zorder=0)
ax.set_xlim(0.92, 1.05); ax.set_ylim(0.92, 1.05)
ax.set_xlabel('Speedup at $N{=}64$ (×)')
ax.set_ylabel('Speedup at $N{=}512$ (×)')
ax.set_title('(a) Speedup at short vs long generation', loc='left')
ax.text(0.985, 0.93, 'unity diagonal\n($y{=}x$)', fontsize=7.5, color=GREY_T, style='italic')
ax.legend(loc='upper left', title='Prune ratio')

# ---------- Panel (b): per-token decode time, base vs pruned ----------
ax = axes[1]
base_only = agg[agg['variant']=='base'][['project','size','mode','decode_ms_per_tok']].rename(
    columns={'decode_ms_per_tok':'base_decode'})
plot_df = agg.merge(base_only, on=['project','size','mode'])

for var in variants_to_plot:
    s = plot_df[plot_df['variant']==var]
    z_ord = 1 if var == 'base' else 2
    ax.scatter(s['base_decode'], s['decode_ms_per_tok'], s=44, alpha=0.85,
               color=colors[var], marker=markers[var], edgecolor='white', lw=0.6,
               label=f'{var}', zorder=z_ord)

mn = min(plot_df['base_decode'].min(), plot_df['decode_ms_per_tok'].min()) - 2
mx = max(plot_df['base_decode'].max(), plot_df['decode_ms_per_tok'].max()) + 2
ax.plot([mn,mx],[mn,mx], color=GRAY, ls=':', lw=0.8, zorder=0)
ax.set_xlim(mn,mx); ax.set_ylim(mn,mx)
ax.set_xlabel('Base decode time (ms/token)')
ax.set_ylabel('Pruned decode time (ms/token)')
ax.set_title('(b) Per-token decode cost is invariant', loc='left')
ax.legend(loc='upper left', title='Prune ratio')

# Add annotations for size
for _, r in plot_df.iterrows():
    if r['variant']=='p10' and r['mode']=='no_think':
        sz = r['size'].replace('_','.').replace('.6b','.6B').replace('b','B').upper()
        ax.text(r['base_decode']+0.4, r['decode_ms_per_tok']-1.5, sz,
                fontsize=7, color=GREY_T)

# ---------- Panel (c): latency vs token count (linear scaling) ----------
ax = axes[2]
# Group by variant to average out multiple matching projects and fix the duplicate lines
example = agg[(agg['size']=='8b') & (agg['mode']=='think')].groupby('variant').agg({
    'bench64_mean_latency_sec':'mean',
    'bench512_mean_latency_sec':'mean'
}).reset_index()

N = [64, 512]
linestyles = {'base':'-', 'p10':'--', 'p20':':', 'p30':'-.'}

for var in variants_to_plot:
    r = example[example['variant']==var]
    if r.empty: 
        continue
    lat = [r['bench64_mean_latency_sec'].iloc[0], r['bench512_mean_latency_sec'].iloc[0]]
    ax.plot(N, lat, marker=markers[var], ms=6, lw=1.4,
            color=colors[var],
            ls=linestyles[var],
            label=var, markerfacecolor=colors[var],
            markeredgecolor='white', markeredgewidth=0.7)

ax.set_xticks([64, 512])
ax.set_xticklabels(['64', '512'])
ax.set_xlabel('Generated tokens $N$')
ax.set_ylabel('Latency (s)')
ax.set_title('(c) Latency is linear in $N$ — Qwen3-8B think', loc='left')
ax.legend(loc='upper left', title='Variant')
ax.yaxis.grid(True, ls=':', alpha=0.4)

# overall figure title
fig.suptitle('Figure 15.  Inference cost analysis at 64- and 512-token generation',
             fontsize=10.5, fontweight='bold', x=0.02, y=1.02, ha='left')
plt.tight_layout()
plt.savefig(OUT / 'fig15_inference_scaling.png')
plt.close()
print('✓ fig15')