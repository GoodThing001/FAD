"""Standalone figures for all declared group and workflow comparisons."""
import numpy as np
import pandas as pd
from .formal_fixed import OUT


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summary=pd.read_csv(OUT/'paired_summary.csv');groups=summary[(summary.family=='group_add')&(summary.metric=='spearman')]
    names=sorted(groups.unit.unique());fig,axes=plt.subplots(1,2,figsize=(16,max(8,len(names)*.26)),sharey=True)
    for ax,phase in zip(axes,['random','group']):
        part=groups[groups.phase==phase].set_index('unit')
        for y,name in enumerate(names):
            if name not in part.index:continue
            row=part.loc[name];x=row.mean_paired_delta
            if not np.isfinite(x):ax.text(.02,y,'not identifiable',transform=ax.get_yaxis_transform(),va='center',fontsize=7);continue
            lo=row.get('simultaneous_CI_lower',np.nan);hi=row.get('simultaneous_CI_upper',np.nan)
            color='#0072B2' if row.get('stable_sign')=='positive' else '#D55E00' if row.get('stable_sign')=='negative' else '#777777'
            if np.isfinite(lo) and np.isfinite(hi):ax.plot([lo,hi],[y,y],color=color,lw=1)
            ax.plot(x,y,'o',color=color,ms=3)
        ax.axvline(0,color='black',lw=.7);ax.set_title(phase);ax.set_xlabel('Paired Spearman change vs T0');ax.grid(axis='x',alpha=.2)
    axes[0].set_yticks(range(len(names)),[n.replace('ADD_GROUP_','') for n in names]);axes[0].invert_yaxis()
    fig.tight_layout();fig.savefig(OUT/'group_spearman_forest.png',dpi=180);fig.savefig(OUT/'group_spearman_forest.pdf');plt.close(fig)
    workflows=summary[(summary.family=='workflow')&(summary.metric=='spearman')];fig,ax=plt.subplots(figsize=(9,4))
    for j,row in enumerate(workflows.itertuples()):
        x=row.mean_paired_delta
        if np.isfinite(x):
            if np.isfinite(row.CI_lower):ax.plot([row.CI_lower,row.CI_upper],[j,j],color='#0072B2',lw=2)
            ax.plot(x,j,'o',color='#0072B2')
    ax.set_yticks(range(len(workflows)),[f'{r.phase}: {r.unit}-T0' for r in workflows.itertuples()]);ax.axvline(0,color='black',lw=.8)
    ax.set_xlabel('Paired Spearman change; original 98.333% interval');ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(OUT/'workflow_paired_spearman.png',dpi=180);plt.close(fig)
    end=OUT/'cost/end_to_end.csv'
    if end.exists():
        data=pd.read_csv(end);pivot=data.groupby(['arm','n_query']).full_end_to_end_seconds.max().unstack()
        ax=pivot.plot.bar(figsize=(8,4),color=['#0072B2','#E69F00']);ax.axhline(60,color='#D55E00',linestyle='--',label='60s gate');ax.set_ylabel('Maximum cold end-to-end seconds');ax.set_xlabel('Workflow');ax.legend(title='Query rows');ax.figure.tight_layout();ax.figure.savefig(OUT/'cold_end_to_end.png',dpi=180);plt.close(ax.figure)


if __name__=='__main__':main()
