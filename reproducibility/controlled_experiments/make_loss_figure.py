"""Generate full-budget unified-model physics-loss histories from the saved numerical results."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
root=Path(__file__).resolve().parent
(root/'figures').mkdir(exist_ok=True)
events=[json.loads(line) for line in (root/'records/full_seed42/loss_events.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
pre=[e for e in events if e['event']=='adam_pre_update']
post=[e for e in events if e['event']=='adam_post_update']
ends=[e for e in events if e['event']=='lbfgs_block_end']
closures=[e for e in events if e['event']=='lbfgs_closure']
assert len(pre)==2000 and len(post)==8 and len(ends)==30 and len(closures)==9626
assert max(abs(float(e['objective'])-sum(e['component_sums'])) for e in events)<1e-14
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':10,'axes.labelsize':10,'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'mathtext.fontset':'dejavuserif'})
colors=['#2369A5','#D07A16','#26805D','#9F326D']
styles=['-','--','-.',':']
markers=['o','s','^','D']
labels=[r'$x$ compatibility',r'$y$ compatibility',r'$z$ compatibility','Heat equation']
fig, (a,b)=plt.subplots(1,2,figsize=(7.55,3.35),gridspec_kw={'wspace':0.32})
def vals(records,j):return [e['component_sums'][j] for e in records]
for j in range(4):
 for batch in range(8):
  q=[e for e in pre if e['batch']==batch]
  a.plot([e['completed_updates'] for e in q],vals(q,j),color=colors[j],ls=styles[j],lw=0.95)
 a.plot([e['completed_updates'] for e in post],vals(post,j),ls='none',marker=markers[j],markerfacecolor='white',markeredgecolor=colors[j],markeredgewidth=.8,ms=3.0,zorder=4)
 init=closures[0]
 b.plot([0]+[e['block'] for e in ends],[init['component_sums'][j]]+vals(ends,j),color=colors[j],ls=styles[j],lw=1.2,marker=markers[j],ms=2.7,markevery=3)
 b.scatter([29],[ends[28]['component_sums'][j]],edgecolor=colors[j],facecolor='white',s=27,linewidth=.9,marker=markers[j],zorder=5)
for tick in range(250,2000,250):a.axvline(tick,color='#A6A6A6',lw=.55,ls=':',zorder=0)
b.axvline(29,color='#777777',lw=.85,ls='--',zorder=0)
b.annotate('Selected\nblock 29',xy=(29,1.3e-4),xytext=(24,4.0e-4),ha='center',va='center',fontsize=8,arrowprops=dict(arrowstyle='-',lw=.7,color='#777777'))
for ax in (a,b):
 ax.set_yscale('log');ax.grid(axis='y',which='major',alpha=.29,color='#BBBBBB',lw=.6)
 ax.tick_params(direction='out',length=3)
a.set_title('(a) Adam',loc='left',fontweight='bold')
b.set_title('(b) L-BFGS',loc='left',fontweight='bold')
a.set(xlim=(0,2020),xticks=[0,500,1000,1500,2000],xlabel='Completed Adam updates',ylabel='Sum of domain-wise MSEs')
b.set(xlim=(-.5,30.7),xticks=[0,5,10,15,20,25,30],xlabel='Completed L-BFGS blocks',ylabel='Sum of domain-wise MSEs')
legend=[Line2D([0],[0],color=c,ls=s,lw=1.5,label=l) for c,s,l in zip(colors,styles,labels)]
fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.51,.99),ncol=4,frameon=False,handlelength=2.7,columnspacing=1.25,borderaxespad=.3)
fig.subplots_adjust(left=.095,right=.982,bottom=.175,top=.79)
fig.savefig(root/'figures/Figure_27_Full_Budget_Physics_Losses.png',dpi=600,facecolor='white',metadata={'Software':None})
fig.savefig(root/'figures/Figure_27_Full_Budget_Physics_Losses.pdf',facecolor='white',metadata={'Creator':None,'Producer':None,'CreationDate':None,'ModDate':None})
print('Created figure from',len(events),'events')
