import pandas as pd, numpy as np
from scipy import stats
r=pd.read_csv('../results/per_run_retuned.csv'); m=pd.read_csv('../results/per_run_all.csv'); m=m[m.tag=='main']
def holm(ps):
    ps=np.array(ps); o=np.argsort(ps); k=len(ps); adj=np.empty(k); run=0
    for rank,i in enumerate(o): run=max(run,min(1,(k-rank)*ps[i])); adj[i]=run
    return adj
def paired(x,y):
    d=x-y; t,p=stats.ttest_rel(x,y); h=stats.t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)); return d.mean(),d.mean()-h,d.mean()+h,p
out=[]
for ds in ['MNIST','CIFAR10','CIFAR100']:
    adam=m[(m.dataset==ds)&(m.optimizer=='Adam')].set_index('seed').sort_index()
    block=[]
    for o in ['FA-Adam','FA-Adam-fixed','AdaGL-0.9']:
        x=r[(r.dataset==ds)&(r.optimizer==o)].set_index('seed').sort_index()
        mn=m[(m.dataset==ds)&(m.optimizer==o)].set_index('seed').sort_index()
        dA=paired(x.te1.values,adam.te1.values); dM=paired(x.te1.values,mn.te1.values)
        block.append(dict(ds=ds,opt=o,lr=x.lr.iloc[0],top1=x.te1.mean(),sd=x.te1.std(ddof=1),top5=x.te5.mean(),sd5=x.te5.std(ddof=1),
          main=mn.te1.mean(),main_lr=mn.lr.iloc[0],dA=dA[0],dAl=dA[1],dAh=dA[2],pA=dA[3],dM=dM[0],dMl=dM[1],dMh=dM[2],pM=dM[3],
          minx=x.te1.min(),maxx=x.te1.max(),adam_min=adam.te1.min(),adam_max=adam.te1.max(),adam=adam.te1.mean(),
          time_vs_adam=x.mean_ep_time.mean()/adam.mean_ep_time.mean(),ett=x.ep_to_target.median() if x.ep_to_target.notna().any() else np.nan,
          nreach=int(x.ep_to_target.notna().sum()),best_ep_med=x.best_epoch.median(),bestep40=int((x.best_epoch==x.epochs).sum())))
    adj=holm([b['pA'] for b in block])
    for b,a in zip(block,adj): b['pA_holm']=a
    out+=block
D=pd.DataFrame(out); pd.set_option('display.width',250); pd.set_option('display.max_columns',40)
print(D.round(4).to_string())
D.to_csv('table8_stats_check.csv',index=False)
# Adam main summary per dataset epochs-to-target? Not available in csv
print(m[m.optimizer=='Adam'].groupby('dataset').mean_ep_time.mean())
