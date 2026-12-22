"""Analytic properties of truncated Grunwald-Letnikov weights (FA-Adam manuscript v1, Section 4 and Figure 1).
S_W(a) = sum_{k=0}^W (-1)^k C(a,k) = prod_{j=1}^W (1 - a/j);  noise gain N_W(a) = sqrt(sum_k w_k^2)."""
import numpy as np, math, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.special import gamma
def w(a, W, signed=True):
    c=[1.0]
    for k in range(1, W+1): c.append(c[-1]*(a-k+1)/k)
    return np.array([((-1)**k)*v if signed else v for k, v in enumerate(c)])
S=lambda a,W: w(a,W).sum(); N=lambda a,W: math.sqrt((w(a,W)**2).sum())
for a,W in [(0.5,3),(0.7,3),(0.95,3),(0.95,10),(0.9,10),(0.5,10),(1.0,3),(1.5,10),(1.5,3)]:
    prod=np.prod([1-a/j for j in range(1,W+1)])
    print(f"a={a} W={W}: S={S(a,W):+.5f} prod={prod:+.5f} N={N(a,W):.4f} S/N={S(a,W)/N(a,W):+.5f} asym={W**-a/gamma(1-a) if a<1 else float('nan'):.4f} unsigned_sum={w(a,W,False).sum():.4f}")
def momentum_ratio(a, W, b1=0.9):
    """S_W / noise std of (EMA o GL) relative to EMA alone, white noise (Table 1, last column)."""
    e = (1 - b1) * b1 ** np.arange(400); h = np.convolve(e, w(a, W))
    return w(a, W).sum() / np.sqrt((h ** 2).sum() / (e ** 2).sum())
for a, W in [(0.5,3),(0.7,3),(0.95,3),(0.9,10),(1.5,10)]: print(f"momentum ratio a={a} W={W}: {momentum_ratio(a,W):+.3f}")
al=np.linspace(0.01,1.99,397)
fig,ax=plt.subplots(1,2,figsize=(7.2,3.0))
for W,ls in [(3,'-'),(10,'--')]:
    ax[0].plot(al,[S(a,W) for a in al],ls,color='k',label=f'W = {W}')
    ax[1].plot(al,[S(a,W)/N(a,W) for a in al],ls,color='k',label=f'W = {W}')
for x in ax:
    x.axhline(0,color='grey',lw=.6); x.axvline(1,color='grey',lw=.6,ls=':'); x.set_xlabel('order α'); x.grid(alpha=.3); x.legend(frameon=False,fontsize=8)
ax[0].set_ylabel(r'$S_W(\alpha)=\sum_k w_k$'); ax[1].set_ylabel(r'$S_W(\alpha)\,/\,\|w\|_2$')
ax[0].plot([0.95],[S(0.95,3)],'o',color='C0',ms=4); ax[0].annotate('FA-Adam\n(α=0.95, W=3)',(0.95,S(0.95,3)),(1.05,0.62),fontsize=7,arrowprops=dict(arrowstyle='->',lw=.6))
ax[0].plot([1.5],[S(1.5,10)],'o',color='C3',ms=4); ax[0].annotate('AdaGL\n(α=1.5, W=10)',(1.5,S(1.5,10)),(1.45,0.3),fontsize=7,arrowprops=dict(arrowstyle='->',lw=.6))
ax[0].set_title('(a) gain of the truncated G–L weights',fontsize=9); ax[1].set_title('(b) gain relative to noise amplification',fontsize=9)
fig.tight_layout(); fig.savefig('fig1_gl_gain.png',dpi=300)
