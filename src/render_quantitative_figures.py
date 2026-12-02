"""Render the four quantitative figures from the archived numerical plot records.

Run after make_quantitative_figures.py to rebuild the figures from raw records,
or point --data directly at the supplied experiments/publication_figures folder.
"""
from pathlib import Path
import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogFormatterMathtext, NullLocator
import numpy as np

INK = '#20323b'
TICK = '#35454b'
GRID = '#dce4e7'
BLUE = '#006aa5'
RUST = '#b54b21'
REGIMES = ['id','material','source','weak','strong','spatial','barrier']
REG_NAMES = ['Ordinary','Material','Source','Weak cooling','Strong cooling','Spatial cooling','Barrier']
REG_SHORT = ['Ord.','Mat.','Src.','Weak','Str.','Spat.','Barr.']
REG_COLORS = ['#2464a2','#d05b22','#21855d','#5d9ed0','#835798','#9a7926','#413e4c']
CMAP = LinearSegmentedColormap.from_list('thermal_error',
    ['#f7f7e9','#edd8ac','#e5ac73','#d38361','#ae545e','#843c66','#592b63','#35244d'], N=256)

METHODS = {
    'Direct-LU': ('Direct LU','#202c33','s','-'),
    'Jacobi-PCG': ('Jacobi–PCG','#1276a2','o','-'),
    'SA-AMG-PCG': ('AMG–PCG','#b95a20','D','-'),
    'Galerkin-12': ('Galerkin 12','#45743d','v','--'),
    'Galerkin-24': ('Galerkin 24','#795493','^','--'),
    'factored_energy': ('FNO','#623952','*',':'),
    'factored_energy_cycle12x2': ('FNO + G2','#a24e76','^','--'),
    'factored_energy_contrast_cycle12x2': ('FNO + E2','#7f214a','s','-'),
    'Classical_cycle12x2': ('Zero + G2','#419998','v','--'),
    'Classical_contrast_cycle12x2': ('Zero + E2','#196460','D','-'),
}
WIDTH = 160/25.4
MM = 1/25.4


def set_style():
    plt.rcParams.update({
        'font.family':'sans-serif','font.sans-serif':['Liberation Sans','Arial','DejaVu Sans'],
        'font.size':8.3,'axes.titlesize':9.2,'axes.labelsize':8.3,
        'axes.labelcolor':INK,'text.color':INK,'axes.edgecolor':'#536268',
        'xtick.color':TICK,'ytick.color':TICK,'xtick.labelsize':7.6,'ytick.labelsize':7.6,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
        'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':2.3,'ytick.major.size':2.3,
        'grid.color':GRID,'grid.linewidth':.55,'axes.axisbelow':True,'mathtext.fontset':'stixsans',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','savefig.facecolor':'white',
    })


def axis(fig, x, y, width, height):
    """Place axes in mm with origin at the lower left of the fixed page."""
    page_height = fig.get_figheight()/MM
    return fig.add_axes([x/160,y/page_height,width/160,height/page_height])


def heading(ax, letter, title, pad=5):
    ax.set_title(f'({letter})  {title}',loc='left',weight='bold',color=INK,pad=pad)


def ticks(ax, which, positions, labels):
    if which == 'x':
        ax.set_xticks(positions, labels)
        ax.xaxis.set_minor_locator(NullLocator())
    else:
        ax.set_yticks(positions, labels)
        ax.yaxis.set_minor_locator(NullLocator())


def verification(d):
    fig = plt.figure(figsize=(WIDTH,75*MM))
    a = axis(fig,14,15,61,51)
    heading(a,'a','Manufactured solution')
    rows=d['manufactured_solution']
    h=np.array([r['h'] for r in rows])
    for key, color, mark, symbol, order in [
        ('H1_seminorm_relative',RUST,'s',r'$H^1$ seminorm','H1_order'),
        ('L2_relative',BLUE,'o',r'$L^2$ norm','L2_order')]:
        values=np.array([r[key] for r in rows])
        a.loglog(h,values,marker=mark,color=color,lw=1.5,ms=4.0,mec='white',mew=.45)
        a.annotate(symbol+', order '+f"{rows[-1][order]:.2f}",
                   xy=(h[1],values[1]),xytext=(4,6 if key.startswith('H1') else -13),
                   textcoords='offset points',fontsize=7.4,color=color)
    a.set_xlim(h[0]*1.16,h[-1]/1.15)
    a.set_ylim(1.1e-4,.2)
    ticks(a,'x',h,[f"1/{r['N']-1}" for r in rows])
    a.set_xlabel('Element size, $h$')
    a.set_ylabel('Relative integrated error')
    a.grid(axis='y')
    b=axis(fig,110,15,47,51)
    heading(b,'b','Independent checks')
    rows=d['comparison_maxima']
    const=d['variable_cooling']
    checks=['Matrix','Load','Fluctuation','Constant field']
    y=np.arange(4)[::-1]
    vals=np.array([[r[k] for r in rows] for k in ['matrix_relative','load_relative','fluctuation_relative']]
                  +[[r['relative_nodal_error'] for r in const]])
    for yy,(v1,v2) in zip(y,vals):
        b.plot([v1,v2],[yy,yy],color='#acb8bd',lw=1.4,zorder=1)
    b.scatter(vals[:,0],y,marker='o',s=28,facecolor='white',edgecolor=BLUE,lw=1.25,label='$N=48$',zorder=2)
    b.scatter(vals[:,1],y,marker='D',s=23,facecolor=RUST,edgecolor='white',lw=.5,label='$N=96$',zorder=3)
    b.set_xscale('log')
    b.set_xlim(1.0e-15,6e-13);b.set_ylim(-.8,3.6)
    b.set_yticks(y,checks);b.tick_params(axis='y',length=0)
    b.set_xlabel('Relative discrepancy')
    b.grid(axis='x');b.legend(frameon=False,loc='lower right',ncols=2,fontsize=7.3,
                              handlelength=1.0,handletextpad=.35,columnspacing=.85,borderpad=.05)
    return fig


def cell_label(v):
    if v >= 100:
        return f'{v:.0f}'
    if v >= 10:
        return f'{v:.1f}'
    return f'{v:.2f}'


def readable_text(rgba):
    linear=[c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4 for c in rgba[:3]]
    luminance=np.dot([.2126,.7152,.0722],linear)
    return '#15191f' if luminance>.215 else 'white'


def heatmap(fig,d,metric,letter,left,bottom,w,h,first):
    ax=axis(fig,left,bottom,w,h)
    norm=LogNorm(*d['log_color_limits'])
    matrix=np.array(d['heatmap_error_percent'][metric])
    n,m=matrix.shape
    image=ax.pcolormesh(np.arange(m+1)-.5,np.arange(n+1)-.5,matrix,
                        cmap=CMAP,norm=norm,shading='flat',edgecolors='white',lw=.33)
    for i,j in np.ndindex(matrix.shape):
        val=matrix[i,j]
        ax.text(j,i,cell_label(val),ha='center',va='center',
                color=readable_text(CMAP(norm(val))),fontsize=7.05)
    ax.set_ylim(n-.5,-.5)
    ax.set_yticks(range(n))
    labels=[d['method_labels'][s].replace('Archived ','Earlier ').replace('Zero start +','Zero +') for s in d['methods']]
    ax.set_yticklabels(labels if first else [])
    ax.set_xticks(range(m),REG_SHORT)
    ax.tick_params(axis='both',length=0,pad=2.6)
    for spine in ax.spines.values():spine.set_visible(False)
    heading(ax,letter,'Mean-free temperature (%)' if first else 'Heat flux (%)')
    return image


def relative_colorbar(fig,image,bottom):
    cax=axis(fig,53,bottom,77,2.1)
    bar=fig.colorbar(image,cax=cax,orientation='horizontal',ticks=[.1,1,10,100,1000])
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v:g}'))
    bar.ax.xaxis.set_minor_locator(NullLocator())
    bar.ax.tick_params(length=1.9,pad=1.1,labelsize=7.3)
    bar.outline.set_visible(False)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor('face')
    fig.text(48/160,(bottom+1.2)*MM/fig.get_figheight(),'Error (%)',fontsize=7.4,ha='right',va='center')


def intervals(fig,d,metric,letter,left,bottom,first):
    a=axis(fig,left,bottom,57,52)
    reg=['test_'+x for x in REGIMES]
    rows=d['paired_ratio_intervals']
    for i in range(7):
        if i%2==0:a.axhspan(i-.48,i+.48,color='#f1f5f5',lw=0,zorder=0)
    for j,(m,co,mark,lbl) in enumerate(zip(d['matched_comparators'],[BLUE,RUST],['o','s'],
                                               ['Zero + E2','FE-CoNO + E2'])):
        for i,ds in enumerate(reg):
            r=next(r for r in rows if r['dataset']==ds and r['metric']==metric and r['competitor']==m)
            v=r['reduction_pct'];lo=r['ci_low'];hi=r['ci_high']
            a.errorbar(v,i+(-.15 if j==0 else .15),xerr=[[v-lo],[hi-v]],
                       color=co,marker=mark,ms=3.2,mec='white',mew=.35,lw=1.2,capsize=1.9,
                       label=lbl if i==0 else None,zorder=3)
    a.axvline(0,color='#46575c',ls=(0,(3,2)),lw=.75)
    a.set_xlim(-46,100);a.set_ylim(6.55,-.55)
    a.set_yticks(range(7),REG_NAMES if first else [])
    a.tick_params(axis='y',length=0,pad=3)
    ticks(a,'x',[-40,0,40,80],['−40','0','40','80'])
    a.set_xlabel('Reduction in error (%)')
    a.grid(axis='x')
    heading(a,letter,'Mean-free temperature' if first else 'Heat flux')
    return a


def representation_comparison(data):
    fig=plt.figure(figsize=(WIDTH,135*MM))
    image=heatmap(fig,data,'fluct','a',30,20,59,103,True)
    heatmap(fig,data,'flux','b',98.5,20,59,103,False)
    relative_colorbar(fig,image,7)
    return fig


def paired_comparison(data):
    fig=plt.figure(figsize=(WIDTH,77*MM))
    left=intervals(fig,data,'fluct','a',30,17,True)
    intervals(fig,data,'flux','b',100,17,False)
    handles,labels=left.get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.55,.003),ncols=2,
               frameon=False,fontsize=7.5,handlelength=2,handletextpad=.5,columnspacing=2)
    return fig


def cost(d):
    fig=plt.figure(figsize=(WIDTH,152*MM))
    a=axis(fig,15,97,55,45);b=axis(fig,104,97,53,45)
    c=axis(fig,15,30,55,47);e=axis(fig,101,30,56,47)
    heading(a,'a','Relative energy bound')
    heading(b,'b','Absolute-bound effectivity')
    heading(c,'c','Cold-operator cost')
    heading(e,'d','Repeated sources')
    checks=d['certificate_points']
    quantiles={r['regime']:r['quantiles_0_10_50_90_100'] for r in d['effectivity_summary']}
    rng=np.random.default_rng(d['effectivity_jitter']['seed'])
    for i,(r,co) in enumerate(zip(REGIMES,REG_COLORS)):
        group=[p for p in checks if p['dataset']=='test_'+r]
        x=np.array([p['spatial_energy'] for p in group]);y=np.array([p['certificate_hi'] for p in group])
        keep=np.isfinite(x)&np.isfinite(y)&(x>0)&(y>0)
        a.scatter(x[keep],y[keep],s=3,color=co,alpha=.58,lw=0)
        vals=np.array([p['effectivity'] for p in group]);vals=vals[np.isfinite(vals)&(vals>0)]
        center=len(REGIMES)-1-i
        b.scatter(vals,center+rng.uniform(-.25,.25,len(vals)),s=2.7,color=co,lw=0,alpha=.24,zorder=1)
        q=quantiles[r]
        assert np.allclose(q,np.quantile(vals,[0,.1,.5,.9,1]))
        b.plot([q[0],q[4]],[center,center],color=co,lw=.9,zorder=2)
        b.plot([q[1],q[3]],[center,center],color=co,lw=2.5,zorder=3,solid_capstyle='butt')
        b.plot(q[2],center,'o',mfc='white',mec=co,mew=1,ms=3.6,zorder=4)
    a.plot([.0008,.65],[.0008,.65],ls=(0,(4,2)),color='#47525b',lw=.8,zorder=0)
    a.set(xscale='log',yscale='log',xlim=(.0008,.65),ylim=(.0008,.65))
    a.set_xlabel('Relative spatial-energy error');a.set_ylabel('Relative upper bound')
    a.grid();a.xaxis.set_minor_locator(NullLocator());a.yaxis.set_minor_locator(NullLocator())
    b.axvline(1,color='#47525b',ls=(0,(4,2)),lw=.75,zorder=0);b.set_xscale('log')
    b.set_xlim(.88,17);b.set_ylim(-.65,6.65)
    b.set_yticks(np.arange(6,-1,-1),REG_NAMES);b.tick_params(axis='y',length=0)
    for tick,col in zip(b.get_yticklabels(),REG_COLORS):tick.set_color(col)
    ticks(b,'x',[1,2,5,10],['1','2','5','10'])
    b.set_xlabel('Bound / measured error')
    b.grid(axis='x')
    times=d['error_time_points'];front=d['nondominated_points']
    c.plot([p['time_ms'] for p in front],[p['error'] for p in front],color='#515d61',
           lw=.9,ls=(0,(1,2)),zorder=1)
    for thresh,label in [(.01,'1%'),(.001,'0.1%')]:
        c.axhline(thresh,color='#818e93',lw=.55,ls=(0,(4,3)),zorder=0)
        c.text(1.02,thresh,label,transform=c.get_yaxis_transform(),ha='left',va='center',
               fontsize=6.9,color='#536268',clip_on=False)
    reused=d['repeated_load_records']+d['neural_repeated_load_records']
    legend=[]
    for method, (label,color,marker,linestyle) in METHODS.items():
        ts=sorted([p for p in times if p['method']==method],key=lambda p:p['time_ms'])
        # Open G2 and filled E2 symbols distinguish results that coincide numerically.
        open_marker=method.endswith('cycle12x2') and '_contrast_' not in method
        fill='none' if open_marker else color
        size=6.0 if open_marker else 3.7
        c.plot([p['time_ms'] for p in ts],[p['error'] for p in ts],color=color,marker=marker,
               ms=size,mfc=fill,mec=color,mew=.75,lw=.95,zorder=3)
        loads=sorted({p['distinct_loads'] for p in reused if p['method']==method})
        vals=[1000*np.median([p['seconds_per_load'] for p in reused
                              if p['method']==method and p['distinct_loads']==k]) for k in loads]
        e.plot(loads,vals,color=color,marker=marker,ls=linestyle,
               ms=size,mfc=fill,mec=color,mew=.75,lw=1.15)
        legend.append(Line2D([],[],color=color,marker=marker,ls=linestyle,
                            ms=4.3,mfc=fill,mec=color,mew=.7,lw=1,label=label))
    c.set(xscale='log',yscale='log',xlim=(36,390),ylim=(9e-15,.12))
    ticks(c,'x',[40,80,160,320],['40','80','160','320'])
    c.yaxis.set_major_locator(FixedLocator([1e-13,1e-10,1e-7,1e-4,1e-1]))
    c.yaxis.set_major_formatter(LogFormatterMathtext());c.yaxis.set_minor_locator(NullLocator())
    c.set_xlabel('Time per solve (ms)');c.set_ylabel('Relative mean-free error')
    c.grid()
    e.set(xscale='log',yscale='log',xlim=(.9,8.6),ylim=(5,440))
    ticks(e,'x',[1,2,4,8],['1','2','4','8']);ticks(e,'y',[10,30,100,300],['10','30','100','300'])
    e.set_xlabel('Distinct sources');e.set_ylabel('Time per source (ms)');e.grid()
    permutation=[0,5,1,6,2,7,3,8,4,9]
    fig.legend([legend[i] for i in permutation],[legend[i].get_label() for i in permutation],
               loc='lower center',bbox_to_anchor=(.51,.018),ncols=5,fontsize=7.2,
               handlelength=1.5,frameon=False,handletextpad=.35,columnspacing=.95)
    return fig


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('experiments/publication_figures'))
    parser.add_argument('--output',type=Path,default=Path('experiments/publication_figures'))
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    set_style()
    figures = [
        ('Fig8', 'Fig8', verification),
        ('Fig9', 'Fig9', paired_comparison),
        ('Fig10', 'Fig10', cost),
        ('representation_comparison', 'representation_comparison', representation_comparison),
    ]
    for source_name, output_name, draw in figures:
        path = args.data / f'{source_name}_plotdata.json'
        data=json.loads(path.read_text(encoding='utf-8'))
        fig=draw(data)
        fig.savefig(args.output/f'{output_name}.pdf',metadata={'CreationDate':None,'ModDate':None})
        plt.close(fig)


if __name__=='__main__':
    main()
