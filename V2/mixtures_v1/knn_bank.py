#!/usr/bin/env python3
"""k-NN routing on the bank references. Post-freeze, exploratory (1 Dec 2026).

    python knn_bank.py           # the k curve: results/knn_k_curve_bank.csv, figures/knn_k_curve_bank.png

Queries: parametric bank cells (own level and own domain excluded from the references) and mixtures
(own domain excluded), references = the parametric bank, pool of 37, gain over calibration-fixed.
Router: the k nearest references (standardised dscon or dscon+gamma); each contributes its label's mean
PSNR vector over the fold's references; the candidate with the best average is chosen. k = 1 is the
paper's router. The bank cells are both queries and references here, so this curve is a sensitivity
check, not a way to pick k (pick it on the calibration references).
"""
import sys, numpy as np, pandas as pd
sys.path[:0]=['.','../../lib','../../src','../../tools','../descriptor']
import stats as S_
c=np.load('results/cover_ood_tip_cells.npz',allow_pickle=True)
Ps,Pm=c['P|singles'],c['P|mixtures']; cs,cm=c['cond|singles'],c['cond|mixtures']; ds,dm=c['dom|singles'],c['dom|mixtures']
im,isg=c['img|mixtures'],c['img|singles']
b=np.load('results/bank_dscon.npz',allow_pickle=True); m=np.load('results/desc_dscon.npz',allow_pickle=True)
fb=np.load('results/fixstats_bank.npz',allow_pickle=True); fm=np.load('results/fixstats_mix.npz',allow_pickle=True)
assert (fb['keys']==b['keys']).all() and (fm['row_keys']==m['row_keys']).all()
V={'dscon (7)':(b['Z'],m['Z']),'dscon+gamma (8)':(np.c_[b['Z'],fb['T'][:,0]],np.c_[m['Z'],fm['T'][:,0]])}
famS=np.array([x.rsplit('_',1)[0] for x in cs])
def route(Zb,Zq,mix,k,mode):
    g=np.full(len(Zq),np.nan); fam_ok=np.full(len(Zq),np.nan)
    Pq,cq,dq=(Pm,cm,dm) if mix else (Ps,cs,ds)
    for d in np.unique(ds):
        r=np.where(ds!=d)[0]; mu,sd=Zb[r].mean(0),Zb[r].std(0); sd=np.where(sd<1e-12,1,sd)
        fixed=Ps[r].mean(0).argmax(); Rz=(Zb[r]-mu)/sd; labs,li=np.unique(cs[r],return_inverse=True)
        Lmean=np.array([Ps[r][li==l].mean(0) for l in range(len(labs))]); best=Lmean.argmax(1)
        q=np.where(dq==d)[0]
        for a in range(0,len(q),600):
            qq=q[a:a+600]; Q=(Zq[qq]-mu)/sd; D=(Rz**2).sum(1)[None]-2*Q@Rz.T
            if not mix: D=np.where(cq[qq][:,None]==cs[r][None],np.inf,D)
            nn=np.argpartition(D,k-1,1)[:,:k] if k>1 else D.argmin(1)[:,None]
            if k>1: nn=np.take_along_axis(nn,np.argsort(np.take_along_axis(D,nn,1),1),1)   # nearest first
            L=li[nn]
            if mode=='label vote':                     # majority label, ties -> the nearest of the tied
                ch=[]
                for row in L:
                    cnt=np.bincount(row,minlength=len(labs)); top=np.flatnonzero(cnt==cnt.max())
                    ch.append(best[next(l for l in row if l in top)])
                ch=np.array(ch)
            elif mode=='mean label PSNR':              # average the labels' mean PSNR vectors of the k neighbours
                ch=Lmean[L].mean(1).argmax(1)
            else:                                     # 'mean cell PSNR': average the neighbours' own PSNR vectors
                ch=Ps[r][nn].mean(1).argmax(1)
            g[qq]=Pq[qq,ch]-Pq[qq,fixed]
            if not mix:
                vote=[np.bincount(row,minlength=len(labs)).argmax() for row in L]
                fam_ok[qq]=np.array([labs[v].rsplit('_',1)[0] for v in vote])==famS[qq]
    return g,fam_ok
def boot(g,dom,img,cond):
    doms=sorted(set(dom)); di=np.array([doms.index(x) for x in dom]); cc=sorted(set(cond)); ci=np.array([cc.index(x) for x in cond])
    G=np.full((len(doms),img.max()+1,len(cc),1),np.nan); G[di,img,ci,0]=g; pt,dr=S_.boot(G); return pt[0],np.percentile(dr[:,0],2.5),np.percentile(dr[:,0],97.5)
assert np.abs(route(*V['dscon (7)'],True,1,'mean label PSNR')[0]-c['dscon|bank|mixtures|g']).max()==0   # k = 1 = official

def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from pathlib import Path
    KS=[1,2,3,5,7,10,15,20,30,50]; rows=[]
    for n,(Zb,Zm) in V.items():
        for k in KS:
            gs,fo=route(Zb,Zb,False,k,'mean label PSNR'); gx,_=route(Zb,Zm,True,k,'mean label PSNR')
            s_=boot(gs,ds,isg,cs); x=boot(gx,dm,im,cm)
            rows.append(dict(descriptor=n,k=k,parametric=s_[0],p_lo=s_[1],p_hi=s_[2],mixtures=x[0],m_lo=x[1],m_hi=x[2],
                             poisson=gs[famS=='poisson'].mean(),speckle=gs[famS=='speckle'].mean()))
            print({a:(round(v,3) if isinstance(v,float) else v) for a,v in rows[-1].items()},flush=True)
    df=pd.DataFrame(rows); df.to_csv('results/knn_k_curve_bank.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    col={'dscon (7)':'#0072B2','dscon+gamma (8)':'#D55E00'}
    for ax,(c0,lo,hi,t) in zip(axs,[('parametric','p_lo','p_hi','parametric (bank)'),('mixtures','m_lo','m_hi','mixtures, bank references')]):
        for n,d in df.groupby('descriptor'):
            ax.fill_between(d.k,d[lo],d[hi],color=col[n],alpha=.15,lw=0)
            ax.plot(d.k,d[c0],color=col[n],lw=2,marker='o',ms=4,label=n)
        ax.set_xscale('log'); ax.set_xticks(KS); ax.set_xticklabels(KS); ax.minorticks_off()
        ax.set_xlabel('k (nearest references)'); ax.set_ylabel('gain over fixed (dB), 95% CI'); ax.set_title(t,fontsize=10)
        ax.grid(color='#eeeeee'); ax.set_axisbelow(True)
        for sp in ('top','right'): ax.spines[sp].set_visible(False)
    axs[0].legend(frameon=False)
    fig.suptitle('k-NN routing, mean label PSNR over the k neighbours (k = 1 is the paper router)',fontsize=10)
    Path('results/figures').mkdir(exist_ok=True); fig.savefig('results/figures/knn_k_curve_bank.png',dpi=170)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
