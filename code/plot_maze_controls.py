"""Plot the two position-based controls for the visual Maze from seed arrays."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter
import numpy as np

base = Path("maze_position_controls")
data = [np.load(base/(name+'.npz')) for name in ('original','cosine')]
assert np.array_equal(data[0]['seeds'],data[1]['seeds'])
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':7.25,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,
                     'axes.labelpad':1.9,'xtick.major.pad':2,'ytick.major.pad':2,
                     'xtick.major.size':2,'ytick.major.size':2,'axes.titlesize':7.75})
fig=plt.figure(figsize=(7,1.91))
colors=['#d8670b','#075e8d']
labels=['Norm-weighted reference','Tabular FPVR']
for i,field in enumerate(('coverage_cumulative','coverage_windowed')):
    a=fig.add_axes([.063+i*.25,.192,.219,.568])
    for j in range(2):
        vals=data[j][field]
        x=np.arange(9001)
        mu,sd=vals.mean(0),vals.std(0)
        parts=[(0,9001)] if i==0 else [(0,3001),(3001,6001),(6001,9001)]
        for k,(start,end) in enumerate(parts):
            sl=slice(start,end)
            a.fill_between(x[sl],(mu-sd)[sl],(mu+sd)[sl],color=colors[j],alpha=.19,lw=0)
            a.plot(x[sl],mu[sl],color=colors[j],lw=1.1,ls='-' if j else '--',
                   label=labels[j] if k==0 else None)
    if i:
        for t in [3000,6000]: a.axvline(t,c='0.6',ls=':',lw=.65,zorder=0)
    else:
        a.set_ylabel('Positions covered')
        handles,names=a.get_legend_handles_labels()
        fig.legend(handles,names,loc='upper center',bbox_to_anchor=(.30,.995),
                   fontsize=7.1,ncol=2,frameon=False,columnspacing=1,handletextpad=.45,handlelength=1.9,borderaxespad=0)
    a.set_xticks([0,3000,6000,9000],['0','3k','6k','9k'])
    a.set_yticks([0,100,200,228])
    if i: a.tick_params(labelleft=False)
    a.set(xlabel='Steps',xlim=(0,9000),ylim=(0,246))
    a.set_title(['(a) Cumulative','(b) Per 3,000 steps'][i],pad=3)
    a.grid(axis='y',c='0.87',lw=.4,zorder=-2)
    a.set_axisbelow(True)
cmap=matplotlib.colormaps['magma'].copy()
cmap.set_bad('#e0e2e4')
for j in range(2):
    a=fig.add_axes([.56+.18*j,.188,.166,.60])
    avg=data[j]['counts'].mean(axis=0)
    assert np.count_nonzero(avg)==228
    im=a.imshow(np.ma.masked_equal(avg,0),cmap=cmap,interpolation='nearest',norm=Normalize(0,55))
    a.axis('off')
    a.set_title(['(c) Reference','(d) Tabular FPVR'][j],pad=3)
fig.text(.733,.908,'Mean visits per position',size=7.3,ha='center')
cbar=fig.colorbar(im,cax=fig.add_axes([.923,.188,.012,.60]),ticks=[0,10,20,30,40,50])
cbar.outline.set_visible(False)
cbar.ax.tick_params(labelsize=6.9,width=.5)
fig.savefig(base/'maze_position_controls.pdf')
plt.close(fig)
