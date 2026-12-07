"""Portable exports of the archived figure routines (no model retraining)."""
import math
from types import SimpleNamespace
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator, MultipleLocator
from PIL import Image
import numpy as np
import pandas as pd
NAVY, BLUE, GREEN, ORANGE = '#315A7D', '#6E9EC2', '#4F9274', '#D19A55'
DARK, LIGHT, GRAY = '#27323A', '#EDF1F4', '#A8B2BA'
WIDTH = 183/25.4
UNIT = 'kcal/30 min equivalent'
METHOD_NAMES = {'first':'Batch 1','second':'Batch 2'}
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'font.size':8,'text.color':DARK,'axes.labelcolor':DARK,'axes.edgecolor':DARK,
    'xtick.color':DARK,'ytick.color':DARK,'axes.linewidth':.65,'axes.spines.top':False,
    'axes.spines.right':False,'legend.frameon':False,'savefig.facecolor':'white',
    'figure.facecolor':'white','svg.fonttype':'none','pdf.fonttype':42})

def fig2(population):
    fig = plt.figure(figsize=(WIDTH, 4.4))
    ax = fig.add_axes([0.027, 0.025, 0.946, 0.95])
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)

    def txt(x, y, label, *, left=False, size=8, bold=False, color=DARK):
        ax.text(x, y, label, ha='left' if left else 'center', va='center', fontsize=size, fontweight='bold' if bold else 'normal', color=color, linespacing=1.25)

    def box(x, y, w, h, label, *, edge=NAVY, face='white', size=8):
        tile = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.05', facecolor=face, edgecolor=edge, linewidth=0.75)
        ax.add_patch(tile)
        txt(x + w / 2, y + h / 2, label, size=size)

    def arrow(x, y, x2, y2, color=NAVY):
        ax.annotate('', xy=(x2, y2), xytext=(x, y), arrowprops=dict(arrowstyle='-|>', lw=0.85, color=color, shrinkA=0, shrinkB=0, mutation_scale=8))
    txt(0, 96, 'a', left=True, bold=True, size=11)
    txt(4, 96, 'Two experimental batches', left=True, bold=True, size=9)
    for b, x, edge, face, periods in (('first', 3, NAVY, '#EAF1F7', 'Periods 1–8'), ('second', 52, GREEN, '#EBF4EF', 'Periods 9–16')):
        q = population.loc[b]
        box(x, 78, 45, 12, f'{METHOD_NAMES[b]}  ·  {periods}\n{q.pigs} pigs  ·  {q.windows:,} windows', edge=edge, face=face, size=8.5)
    ax.plot([0, 100], [73, 73], color=GRAY, lw=0.55)
    txt(0, 68, 'b', left=True, bold=True, size=11)
    txt(4, 68, 'Three training sources, six evaluations', left=True, bold=True, size=9)
    txt(23, 60, 'Training source', size=8, bold=True)
    txt(53, 60, 'Test: batch 1', size=8, bold=True)
    txt(83, 60, 'Test: batch 2', size=8, bold=True)
    for label, y, x1, x2, ed, fc in (('Batch 1 only', 49, 'Held-out pigs', 'Frozen transfer', NAVY, '#EAF1F7'), ('Batch 2 only', 39, 'Frozen transfer', 'Held-out pigs', GREEN, '#EBF4EF'), ('Both batches', 29, 'Held-out pigs', 'Held-out pigs', DARK, LIGHT)):
        box(9, y, 27, 8, label, edge=ed, face=fc)
        for x, label in [(39, x1), (69, x2)]:
            frozen = label == 'Frozen transfer'
            box(x, y, 27, 8, label, edge=ORANGE if frozen else GRAY, face='#FAF3E9' if frozen else 'white')
    ax.plot([0, 100], [24, 24], color=GRAY, lw=0.55)
    txt(0, 19, 'c', left=True, bold=True, size=11)
    txt(4, 19, 'Prediction calibration within the same pig and chamber visit', left=True, bold=True, size=9)
    box(3, 3, 28, 11, 'Phases 0–1\nEarly reference HP', edge=NAVY, face='#EAF1F7')
    box(38, 3, 28, 11, 'Phases 2–3\nAdjust predictions', edge=GREEN, face='#EBF4EF')
    box(73, 3, 24, 11, 'Phase 4\nKeep predictions', edge=GRAY, face=LIGHT)
    arrow(31.5, 8.5, 37.1, 8.5)
    return fig

def fig4(pigdata):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.61), sharex=True)
    fig.subplots_adjust(left=0.101, right=0.975, bottom=0.225, top=0.84, wspace=0.31)
    xmax = max(4, 2 * math.ceil((np.abs(pigdata[['direct_bias', 'calibrated_bias']].to_numpy()).max() + 0.18) / 2))
    for i, (ax, (direction, title)) in enumerate(zip(axes, [('first_to_second', 'Batch 1 → batch 2'), ('second_to_first', 'Batch 2 → batch 1')])):
        p = pigdata[pigdata.direction.eq(direction)].sort_values('display_order_top_to_bottom')
        y = np.arange(len(p))
        ax.set_title(f'{title}\n{len(p)} pigs · {p.windows.sum():,} windows in phases 2–4', fontsize=8.6, fontweight='bold', linespacing=1.32, pad=8)
        ax.text(0, 1.045, 'ab'[i], transform=ax.transAxes, ha='left', va='bottom', fontsize=11, fontweight='bold')
        ax.grid(axis='x', color=LIGHT, lw=0.55)
        ax.set_axisbelow(True)
        ax.axvline(0, color=DARK, ls=(0, (4, 2.4)), lw=0.8, zorder=1)
        ax.hlines(y, p.direct_bias, p.calibrated_bias, color=GRAY, lw=1.0, zorder=2)
        ax.scatter(p.direct_bias, y, s=24, marker='o', edgecolors=NAVY, facecolors='white', lw=0.9, zorder=3)
        ax.scatter(p.calibrated_bias, y, s=22, marker='D', color=GREEN, edgecolors='white', lw=0.4, zorder=4)
        ax.set(xlim=(-xmax, xmax), ylim=(len(p) - 0.45, -0.55), yticks=y, yticklabels=p.display_pig)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True, symmetric=True))
        ax.tick_params(axis='y', length=0, pad=4, labelsize=7.6)
        ax.tick_params(axis='x', length=3, pad=2, labelsize=7.5)
        ax.spines['left'].set_visible(False)
    fig.text(0.535, 0.115, f'Mean signed error: prediction − reference ({UNIT})', ha='center', fontsize=8.2)
    handles = [Line2D([], [], marker='o', markerfacecolor='white', markeredgecolor=NAVY, linestyle='none', label='Before calibration', markersize=5), Line2D([], [], marker='D', color=GREEN, linestyle='none', label='After calibration', markersize=4.7)]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.535, 0.014), ncol=2, fontsize=7.7, columnspacing=2.2, handletextpad=0.45, borderaxespad=0)
    return (fig, [-xmax, xmax])

def save(fig, out, number):
    stub = out / f'Figure_{number}'
    fig.savefig(stub.with_suffix('.png'), dpi=300, facecolor='white')
    fig.set_dpi(600)
    fig.canvas.draw()
    px = np.asarray(fig.canvas.buffer_rgba())
    Image.fromarray(px).convert('RGB').save(stub.with_suffix('.tif'), compression='tiff_lzw', dpi=(600, 600))
    plt.close(fig)
    with Image.open(stub.with_suffix('.tif')) as t, Image.open(stub.with_suffix('.png')) as p:
        assert t.mode == 'RGB' and t.tag_v2[259] == 5 and (tuple(t.info['dpi']) == (600, 600))
        assert abs(t.width - 2 * p.width) <= 1 and abs(t.height - 2 * p.height) <= 1
        assert t.getpixel((0, 0)) == (255, 255, 255)
        return dict(figure=number, tiff_width=t.width, tiff_height=t.height, tiff_dpi=600, tiff_mode='RGB', tiff_compression='LZW', png_width=p.width, png_height=p.height)

def draw(panels, stats, bounds):
    height = 7.66
    size = 1.92
    columns = [1.58, 4.36]
    rows = [5.1, 2.86, 0.62]
    fig = plt.figure(figsize=(WIDTH, height))
    lo, hi = bounds
    for j, x in enumerate(columns):
        fig.text((x + size / 2) / WIDTH, 0.97, f'Test: batch {j + 1}', ha='center', va='center', fontsize=10.2, fontweight='bold')
    for i, y in enumerate(rows):
        title = ('Batch 1', 'Batch 2', 'Both batches')[i]
        fig.text(0.115, (y + size / 2) / height, f'Train:\n{title}', ha='center', va='center', fontsize=8.7, fontweight='bold', linespacing=1.28)
    for n, (v, s) in enumerate(zip(panels, stats.itertuples(index=False))):
        i, j = divmod(n, 2)
        ax = fig.add_axes([columns[j] / WIDTH, rows[i] / height, size / WIDTH, size / height])
        ax.set_title(s.validation, fontsize=8.4, fontweight='bold', pad=6)
        ax.text(0, 1.02, s.panel, transform=ax.transAxes, ha='left', va='bottom', fontsize=11, fontweight='bold')
        ax.grid(color=LIGHT, lw=0.55)
        ax.set_axisbelow(True)
        ax.plot([lo, hi], [lo, hi], ls=(0, (3, 2)), lw=0.9, color=GRAY, zorder=1)
        ax.scatter(v[:, 0], v[:, 1], s=3.0, color=NAVY, alpha=0.3, linewidths=0, zorder=2)
        ax.set(xlim=bounds, ylim=bounds, aspect='equal')
        ax.xaxis.set_major_locator(MultipleLocator(25))
        ax.yaxis.set_major_locator(MultipleLocator(25))
        ax.tick_params(length=3, pad=2, labelsize=7.5)
        if i != 2:
            ax.tick_params(axis='x', labelbottom=False)
        if j != 0:
            ax.tick_params(axis='y', labelleft=False)
        ax.text(0.055, 0.935, f'$R^2$ = {s.r2:.3f}\n$n$ = {s.windows:,} windows', transform=ax.transAxes, ha='left', va='top', fontsize=7.6, linespacing=1.3, zorder=3, bbox=dict(facecolor='white', edgecolor='none', alpha=0.93, pad=2.3))
    fig.text((sum(columns) + size) / 2 / WIDTH, 0.031, f'Reference heat production ({UNIT})', ha='center', va='center', fontsize=8.8)
    fig.text(0.025, 0.51, f'Predicted heat production ({UNIT})', rotation=90, ha='center', va='center', fontsize=8.8, color=DARK)
    return fig

def design(panel, out):
    pop=panel.groupby('cohort_batch').agg(pigs=('pig','nunique'),windows=('pig','size'))
    save(fig2(pop), out, 2)

def direct(d, out):
    methods=['Pig-held-out OOF','Frozen transfer','Frozen transfer','Pig-held-out OOF','Pig-held-out OOF','Pig-held-out OOF']
    panels=[x[['observed','full']].to_numpy() for x in d]
    info=[]
    for label,method,v in zip('abcdef',methods,panels):
        t,p=v.T
        info.append(dict(panel=label,validation=method,r2=1-((p-t)**2).sum()/((t-t.mean())**2).sum(),windows=len(t)))
    fig=draw(panels,pd.DataFrame(info),(0,110))
    save(fig,out,3)

def transfer(arms,out):
    panels=[]
    for direction in ['first_to_second','second_to_first']:
        d=arms[direction].query('phase_idx in [2,3,4]')
        d=d.assign(direct_bias=d.full-d.observed,calibrated_bias=d.full_cal-d.observed)
        p=d.groupby('pig').agg(windows=('observed','size'),direct_bias=('direct_bias','mean'),calibrated_bias=('calibrated_bias','mean')).reset_index()
        p['display_pig']=[f'Pig {i:02d}' for i in range(1,len(p)+1)]
        p=p.sort_values(['direct_bias','pig']);p['display_order_top_to_bottom']=range(1,len(p)+1)
        panels.append(p.assign(direction=direction))
    fig,_=fig4(pd.concat(panels))
    save(fig,out,4)
