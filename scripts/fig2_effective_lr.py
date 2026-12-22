"""Figure 2 (v5): validation accuracy of the 24 tuning runs against the effective learning rate eta*G.
G = S_W for optimizers whose second moment uses the raw gradient (Adam 1, FA-Adam, ablations);
G = 0.6*S_W/||w||_2 for AdaGL-0.9, whose second moment uses the fractional gradient (white-noise limit, C_t at its lower bound 0.6).
AdaGL (order 1.5, negative gain), AdamW and SGD-M are not plotted. Data: ../results/tuning_val_top1.csv."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def w(a,W,signed=True):
    c=[1.]
    for k in range(1,W+1): c.append(c[-1]*(a-k+1)/k)
    return np.array([((-1)**k if signed else 1)*v for k,v in enumerate(c)])
A=0.9463   # mean over epochs and seeds of the recorded order, CIFAR-10 main runs
g9=w(.9,10)
G={'Adam':1.,'FA-Adam':w(A,3).sum(),'FA-Adam-fixed':w(.7,3).sum(),'FA-Adam-unsigned':w(A,3,False).sum(),'AdaGL-0.9':.6*g9.sum()/np.linalg.norm(g9)}
d=pd.read_csv('../results/tuning_val_top1.csv'); d=d[d.optimizer.isin(G)].copy()
d['eff']=d.lr*d.optimizer.map(G)
print({k:round(v,5) for k,v in G.items()}); print(d.sort_values('eff')[['optimizer','lr','eff','val_top1']].to_string(index=False))
from scipy.stats import spearmanr
s=d[d.eff<=1.01e-3]; print('n<=1e-3',len(s),spearmanr(s.eff,s.val_top1)); print('vs nominal lr',spearmanr(s.lr,s.val_top1))
st={'FA-Adam':('#D55E00','o'),'FA-Adam-unsigned':('#E69F00','s'),'FA-Adam-fixed':('#CC79A7','^'),'AdaGL-0.9':('#666666','D'),'Adam':('#0072B2','v')}
f,ax=plt.subplots(1,2,figsize=(7.2,3.1),sharey=True)
for o,(c,m) in st.items():
    q=d[d.optimizer==o]
    for x,k in zip(ax,('lr','eff')): x.plot(q[k],q.val_top1,marker=m,color=c,ls='-' if k=='lr' else 'none',lw=1,ms=5.5,label=o)
ax[0].set_xlabel(r'nominal learning rate $\eta$'); ax[1].set_xlabel(r'effective learning rate $\eta G$'); ax[0].set_ylabel('validation Top-1 (%)')
for x,t in zip(ax,('(a)','(b)')): x.set_xscale('log'); x.grid(alpha=.3); x.set_title(t,fontsize=10,loc='left')
from matplotlib.ticker import FixedLocator, NullLocator, FixedFormatter
ax[0].xaxis.set_major_locator(FixedLocator([3e-4,1e-3,3e-3])); ax[0].xaxis.set_minor_locator(NullLocator()); ax[0].xaxis.set_major_formatter(FixedFormatter(['0.0003','0.001','0.003']))
h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,loc='lower center',ncol=5,fontsize=7,frameon=False); f.tight_layout(rect=(0,.07,1,1)); f.savefig('fig2_effective_lr.png',dpi=300)
