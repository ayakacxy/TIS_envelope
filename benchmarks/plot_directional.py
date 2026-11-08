"""Draw directional figures using the v0.2.0 plotting style and measured data."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.plot_cpu_gpu import (FIGURE_WIDTH, _annotate_endpoints, _annotate_fastest_bars,
    _axis_style, _contrast_color, _row_legend_order, _save, _setup_axis, _set_typeface)

STYLES = {
 'numpy':('NumPy','#AAB5C3','o','-'), 'numba_serial':('Numba (1T)','#85B9D6','s','-'),
 'numba_parallel':('Numba','#5A9DCB','^','--'), 'jax_cpu':('JAX','#A3B86C','D','-.'),
 'mlx_cpu':('MLX','#C7AED4','v','-'), 'mlx_gpu':('MLX','#F0C47F','v','-'),
 'metal':('Metal','#72BFB0','o','-'), 'cupy':('CuPy','#72BFB0','o','-'),
 'torch_gpu':('PyTorch eager','#DCB2C6','D','-.'),
 'torch_compiled':('PyTorch compiled','#AE6E94','X','--')}


def load(path):
    report = json.loads(Path(path).read_text())
    records = {(r['dataset'], r['n'], r['backend']): r for r in report['results']}
    cases = sorted({(r['dataset'], r['n']) for r in report['results']}, key=lambda x: (x[0] == 'real_head', x[1]))
    names = list(dict.fromkeys(r['backend'] for r in report['results']))
    for case in cases:
        for name in names:
            r = records[(*case, name)]
            assert r['median_ms'] > 0 and np.isfinite(r['median_ms']) and r['max_absolute_error'] >= 0
            assert len(r['samples_ms']) == report['metadata']['samples']
    return report, records, cases, names


def validate(reports):
    base, idx, cases, _ = reports[0]
    for report, index, other_cases, _ in reports[1:]:
        assert other_cases == cases
        for key in ('dtype','warmups','samples','direction','source_sha256','real_field_file_sha256'):
            assert report['metadata'][key] == base['metadata'][key], key
        for case in cases:
            assert {r['input_sha256'] for k,r in index.items() if k[:2] == case} == {
                r['input_sha256'] for k,r in idx.items() if k[:2] == case}, case


def label(name, threads, device=None):
    n = f'Numba ({threads}T)' if name == 'numba_parallel' else STYLES[name][0]
    return f'{n} ({device})' if device else n


def detail(data, device, hardware, threads, stem, out):
    _, idx, cases, names = data
    sizes = [n for d,n in cases if d == 'synthetic']; pos=np.arange(len(sizes))
    fig=plt.figure(figsize=(FIGURE_WIDTH,6.4)); grid=fig.add_gridspec(3,2,height_ratios=[1,1,.9])
    a=fig.add_subplot(grid[0,:]); b=fig.add_subplot(grid[1,:]); c=fig.add_subplot(grid[2,0]); d=fig.add_subplot(grid[2,1])
    fig.patch.set_facecolor('white')
    fig.text(.10,.975,f'{device} | Directional',fontsize=11,weight='bold',va='top')
    fig.text(.97,.975,f'{hardware}  |  FP32',fontsize=8.2,color='#505050',va='top',ha='right')
    handles=[]
    for name in names:
        _,color,marker,ls=STYLES[name]
        handles.append(Line2D([0],[0],color=_contrast_color(color,3),marker=marker,markerfacecolor=color,
                              linestyle=ls,linewidth=1.3,markersize=4,label=label(name,threads)))
    order=_row_legend_order(len(handles),3)
    fig.legend(handles=[handles[i] for i in order],loc='upper left',bbox_to_anchor=(.10,.94),ncol=3,
               frameon=False,fontsize=7.3,handlelength=1.2,columnspacing=1.5,handletextpad=.35,borderaxespad=0)
    fig.subplots_adjust(left=.12,right=.98,bottom=.085,top=.85,wspace=.31,hspace=.32)
    _setup_axis(a,'(a) Throughput','Calls/s',sizes); a.set_xlabel('')
    width=.8/len(names); bars=[]; highest=0
    for i,name in enumerate(names):
        vals=[1000/idx[('synthetic',n,name)]['median_ms'] for n in sizes]; highest=max(highest,max(vals))
        bars.append(a.bar(pos-.4+width*(i+.5),vals,width=width,color=STYLES[name][1],edgecolor='white',linewidth=.25))
    a.set_yscale('symlog',linthresh=1); a.set_ylim(0,highest*12); _annotate_fastest_bars(a,bars)
    _setup_axis(b,'(b) Time per call','Time (ms)',sizes); b.set_xlabel(''); b.set_yscale('log')
    ends=[]
    for name in names:
        _,color,marker,ls=STYLES[name]
        vals=[idx[('synthetic',n,name)]['median_ms'] for n in sizes]
        b.plot(pos,vals,color=_contrast_color(color,3),marker=marker,markerfacecolor=color,
               linestyle=ls,linewidth=1.35,markersize=3.6)
        ends.append((vals[-1],color))
    b.set_xlim(-.45,len(sizes)+.6); b.margins(y=.18); _annotate_endpoints(b,ends,pos[-1])
    _setup_axis(c,'(c) Error vs FP64','Absolute error',sizes); c.set_yscale('log')
    maxerr=[max(idx[('synthetic',n,name)]['max_absolute_error'] for name in names) for n in sizes]
    meanerr=[max(idx[('synthetic',n,name)]['mean_absolute_error'] for name in names) for n in sizes]
    c.plot(pos,maxerr,'o-',color='#8D72A8',linewidth=1.4,markersize=3.8,label='Max (worst)')
    c.plot(pos,meanerr,'s-',color='#4E978A',linewidth=1.4,markersize=3.8,label='Mean (worst)')
    positive=[v for v in maxerr+meanerr if v>0]
    if positive: c.set_ylim(min(positive)/1.7,max(positive)*4)
    c.legend(loc='upper left',frameon=False,fontsize=7.4,handlelength=1.6,handletextpad=.4,borderaxespad=.35)
    base='numpy' if 'numpy' in names else 'torch_gpu'
    targets=[name for name in (('numba_parallel','jax_cpu') if base=='numpy' else names) if name != base]
    _setup_axis(d,'(d) Speedup vs NumPy' if base=='numpy' else '(d) Speedup vs PyTorch eager',
                'Speedup (×, log)',sizes)
    d.axhline(1,color='#333333',linewidth=.75,linestyle='--')
    series={name:[idx[('synthetic',n,base)]['median_ms']/idx[('synthetic',n,name)]['median_ms']
                  for n in sizes] for name in targets}
    if base == 'numpy' and hardware == 'Apple M5':
        maximum=max(max(values) for values in series.values())
        for i,name in enumerate(targets):
            width=.36; offset=(i-(len(targets)-1)/2)*width
            bars=d.bar(pos+offset,series[name],width=width*.92,color=STYLES[name][1],label=label(name,threads))
            for bar,value in zip(bars,series[name]):
                text=f'{value:.1f}' if value>=2 else f'{value:.2f}'
                d.text(bar.get_x()+bar.get_width()/2,bar.get_height()+maximum*.018,text,
                       ha='center',va='bottom',fontsize=6.4,rotation=90)
        d.set_ylim(0,maximum*1.55); d.set_ylabel('Speedup (×)')
        d.legend(loc='upper left',frameon=False,fontsize=6.5,ncol=2,
                 handlelength=.9,handletextpad=.35,columnspacing=.7)
    else:
        d.set_yscale('log'); ends=[]; all_values=[]
        for name,vals in series.items():
            _,color,marker,ls=STYLES[name]; all_values.extend(vals)
            d.plot(pos,vals,color=_contrast_color(color,3),marker=marker,markerfacecolor=color,
                   linestyle=ls,linewidth=1.35,markersize=3.6)
            ends.append((vals[-1],color))
        d.set_xlim(-.45,len(sizes)+.65); d.set_ylim(min(.75,min(all_values)*.8),max(all_values)*1.35)
        d.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'{v:g}'))
        _annotate_endpoints(d,ends,pos[-1])
    _save(fig,out,stem)


def comparison(cpu,gpu,hardware,threads,stem,out):
    _, ci, cases, cn=cpu; _, gi, _, gn=gpu
    index={**ci,**gi}; methods=cn+gn; sizes=[n for d,n in cases if d=='synthetic']; dataset,n=cases[-1]
    fig,(a,b)=plt.subplots(2,1,figsize=(FIGURE_WIDTH,6.2),gridspec_kw={'height_ratios':[1.03,1]})
    fig.patch.set_facecolor('white')
    fig.text(.105,.975,'CPU vs GPU | Directional',fontsize=11,weight='bold',va='top')
    fig.text(.97,.975,hardware+'  |  FP32',fontsize=8,color='#505050',va='top',ha='right')
    for title,group,x in [('CPU',cn,.10),('GPU',gn,.54)]:
        fig.text(x,.925,title,fontsize=7.6,weight='bold',va='top')
        order=_row_legend_order(len(group),2)
        handles=[Patch(facecolor=STYLES[group[i]][1],label=label(group[i],threads)) for i in order]
        fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(x,.902),ncol=2,frameon=False,
                   fontsize=7,handlelength=.9,columnspacing=1,handletextpad=.35,borderaxespad=0)
    fig.subplots_adjust(left=.12,right=.97,bottom=.13,top=.79,hspace=.28)
    pos=np.arange(len(sizes)); _setup_axis(a,'(a) Synthetic data','Calls/s (symlog)',sizes)
    width=.88/len(methods); bars=[]; highest=0
    for i,name in enumerate(methods):
        vals=[1000/index[('synthetic',size,name)]['median_ms'] for size in sizes]; highest=max(highest,max(vals))
        bars.append(a.bar(pos-.44+width*(i+.5),vals,width=width,color=STYLES[name][1],edgecolor='white',linewidth=.25))
    a.set_yscale('symlog',linthresh=1); a.set_ylim(0,highest*4); _annotate_fastest_bars(a,bars)
    b.set_title('(b) Real head',loc='left',pad=5,fontsize=9,fontweight='bold')
    b.set_title(f'{n/1e6:.2f}M voxels | random directions',loc='right',pad=5,fontsize=7.2,color='#505050')
    values=[1000/index[(dataset,n,name)]['median_ms'] for name in methods]
    bars=b.bar(np.arange(len(methods)),values,width=.62,color=[STYLES[name][1] for name in methods])
    def case_label(name):
        if name == 'numba_parallel': return f'Numba\n({threads}T, CPU)'
        if name == 'numba_serial': return 'Numba\n(1T, CPU)'
        if name.startswith('torch_'): return 'PyTorch\n('+('compiled' if name=='torch_compiled' else 'eager')+')'
        return STYLES[name][0]+'\n('+('CPU' if name in cn else 'GPU')+')'
    b.set_xticks(np.arange(len(methods)),[case_label(name) for name in methods])
    b.set_ylabel('Calls/s (symlog)',labelpad=3); b.set_yscale('symlog',linthresh=1); b.set_ylim(0,max(values)*4)
    _axis_style(b,'y'); b.tick_params(axis='x',labelsize=6.5,length=0,pad=4)
    b.axvline(len(cn)-.5,color='#B8B8B8',linewidth=.6,linestyle=':')
    for bar,value in zip(bars,values):
        b.annotate(f'{value:,.0f}',xy=(bar.get_x()+bar.get_width()/2,value),xytext=(0,3),
                   textcoords='offset points',ha='center',va='bottom',fontsize=7.3,fontweight='bold')
    _save(fig,out,stem)


def ranking(reports,out):
    records=[]
    for machine,threads,data,device in [('local',10,reports[0],'CPU'),('local',10,reports[1],'GPU'),
                                        ('server',32,reports[2],'CPU'),('server',32,reports[3],'GPU')]:
        _,index,cases,names=data; dataset,n=cases[-1]
        for name in names:
            color = '#3977A8' if machine == 'server' and name == 'numba_parallel' else STYLES[name][1]
            records.append((1000/index[(dataset,n,name)]['median_ms'],label(name,threads,device),color,machine))
    records.sort(reverse=True,key=lambda r:r[0])
    fig,ax=plt.subplots(figsize=(FIGURE_WIDTH,4.4)); fig.patch.set_facecolor('white')
    fig.text(.5,.975,'Real head: directional solver performance',fontsize=11,weight='bold',va='top',ha='center')
    fig.text(.97,.965,'1.33M voxels | random directions',fontsize=7.6,color='#505050',va='top',ha='right')
    handles=[Patch(facecolor='#DADDE1',edgecolor='#575757',linewidth=.55,label='Local computer (Apple M5)'),
             Patch(facecolor='#DADDE1',edgecolor='#575757',linewidth=.55,hatch='///',label='Server (Xeon / RTX 2080 Ti)')]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.10,.928),ncol=2,frameon=False,
               fontsize=7.5,handlelength=1.5,handletextpad=.4,columnspacing=1.5,borderaxespad=0)
    fig.subplots_adjust(left=.10,right=.98,bottom=.28,top=.82)
    for i,(value,_,color,machine) in enumerate(records):
        server=machine=='server'; bar=ax.bar(i,value,width=.72,color=color,edgecolor='#555555' if server else 'white',
            linewidth=.45,hatch='///' if server else None)[0]
        ax.annotate(f'{value:.0f}',xy=(bar.get_x()+bar.get_width()/2,value),xytext=(0,3),textcoords='offset points',
                    ha='center',va='bottom',color='#222222',fontsize=5.8,fontweight='bold')
    ax.set_yscale('symlog',linthresh=1); ax.set_ylim(0,max(r[0] for r in records)*4)
    ax.set_ylabel('Calls/s (symlog)',labelpad=3)
    ax.set_xticks(np.arange(len(records)),[r[1] for r in records],rotation=55,ha='right',rotation_mode='anchor')
    _axis_style(ax); ax.tick_params(axis='x',labelsize=6.5,length=0,pad=5)
    _save(fig,out,'directional_real_head_all_methods')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mac-cpu',required=True); p.add_argument('--mac-gpu',required=True)
    p.add_argument('--server-cpu',required=True); p.add_argument('--server-gpu',required=True)
    p.add_argument('--output-dir',required=True); a=p.parse_args()
    reports=[load(x) for x in (a.mac_cpu,a.mac_gpu,a.server_cpu,a.server_gpu)]; validate(reports)
    out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True); _set_typeface()
    plt.rcParams.update({'font.size':8.2,'axes.labelsize':8.2,'axes.titlesize':9.2,
        'xtick.labelsize':7.5,'ytick.labelsize':7.5,'pdf.fonttype':42,'ps.fonttype':42})
    for cpu,gpu,hardware,threads,prefix in [(reports[0],reports[1],'Apple M5',10,'directional_mac'),
                                              (reports[2],reports[3],'Xeon / RTX 2080 Ti',32,'directional_server')]:
        STYLES['numba_parallel'] = (('Numba', '#3977A8', 'P', '-.') if threads == 32
                                    else ('Numba', '#5A9DCB', '^', '--'))
        detail(cpu,'CPU',hardware,threads,prefix+'_cpu_performance',out)
        detail(gpu,'GPU',hardware,threads,prefix+'_gpu_performance',out)
        comparison(cpu,gpu,hardware,threads,prefix+'_cpu_gpu_comparison',out)
    STYLES['numba_parallel'] = ('Numba', '#5A9DCB', '^', '--')
    ranking(reports,out)

if __name__=='__main__': main()
