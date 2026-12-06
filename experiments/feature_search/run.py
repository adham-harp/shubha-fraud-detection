import pandas as pd,numpy as np,itertools
fit=pd.read_pickle("/tmp/exp/fit.pkl");val=pd.read_pickle("/tmp/exp/val.pkl");dev=pd.read_pickle("/tmp/exp/dev.pkl")
def feats(d):
    a=d.amount.values;o=d.oldbalanceOrg.values;n=d.newbalanceOrig.values;od=d.oldbalanceDest.values;nd=d.newbalanceDest.values
    F=pd.DataFrame(index=d.index)
    F["type"]=d.type.values
    F["amount_band"]=np.select([a<1e4,a<1e5,a<1e6],["low","medium","high"],"very_high")
    sh=np.where(o>0,a/np.where(o>0,o,1),np.nan)
    F["balance_share"]=np.select([o==0,sh<.25,sh<.75,sh<.99,sh<=1.0],["no_balance","0-25","25-75","75-99","100"],"over_100")
    F["dest_was_zero"]=np.where(od==0,"yes","no")
    exact=(np.abs(o-a)<0.01)&(n==0)
    res=np.where(o>0,n/np.where(o>0,o,1),0)
    F["orig_state"]=np.select([o==0,exact,(n>0)&(res<0.02),res<0.5],["no_balance","exact_empty","near_empty","mostly_spent"],"kept")
    F["dest_consistent"]=np.where(np.abs(od+a-nd)<0.01,"yes","no")
    F["dest_new_zero"]=np.where(nd==0,"yes","no")
    F["dest_kind"]=np.where(d.nameDest.str.startswith("M").values,"M","C")
    la=np.log10(np.maximum(a,1));F["amount_fine"]=pd.cut(la,[-1,2,3,4,4.5,5,5.5,6,6.5,7,20],labels=False).astype(str)
    F["hour"]=((d.step.values%24)//6).astype(str)
    F["orig_consistent"]=np.where(np.abs(o-a-n)<0.01,"yes","no")
    return F
Ff,Fv,Fd=feats(fit),feats(val),feats(dev)
yf,yv,yd=fit.isFraud.values,val.isFraud.values,dev.isFraud.values
def nb(cols):
    prior=np.log(np.array([(yf==0).mean(),(yf==1).mean()]))
    def score(F):
        s=np.zeros((len(F),2))+prior
        for c in cols:
            for k in (0,1):
                cnt=Ff[c][yf==k].value_counts();levels=set(Ff[c])|set(F[c]);tot=cnt.sum()+len(levels)
                lp={v:np.log((cnt.get(v,0)+1)/tot) for v in levels}
                s[:,k]+=F[c].map(lp).values
        m=s.max(1,keepdims=True);e=np.exp(s-m);return e[:,1]/e.sum(1)
    return score
def prf(y,p):
    tp=((p==1)&(y==1)).sum();fp=((p==1)&(y==0)).sum();fn=((p==0)&(y==1)).sum()
    pr=tp/max(tp+fp,1);rc=tp/max(tp+fn,1);return pr,rc,2*pr*rc/max(pr+rc,1e-9),tp,fp,fn
def run(cols):
    sc=nb(cols);pv=sc(Fv);best=None
    for t in np.arange(.1,.91,.1):
        pr,rc,f,*_=prf(yv,(pv>=t).astype(int))
        if rc>=.8 and (best is None or (round(pr,6),f,t)>(best[0],best[1],best[2])): best=(round(pr,6),f,t)
    t=best[2];pd_=sc(Fd);r=prf(yd,(pd_>=t).astype(int));return t,r
base=["type","amount_band","balance_share","dest_was_zero"]
print("base",run(base),flush=True)
cands=["orig_state","dest_consistent","dest_new_zero","dest_kind","amount_fine","hour","orig_consistent"]
cur=list(base);bestf=run(cur)[1][2]
while True:
    res=[(run(cur+[c])[1][2],c) for c in cands if c not in cur]
    if not res:break
    f,c=max(res)
    print("try",[(round(x,4),n) for x,n in res],flush=True)
    if f>bestf+1e-4: cur.append(c);bestf=f;print("ADD",c,run(cur),flush=True)
    else:break
print("FINAL",cur,run(cur))
for alt in (["type","amount_band","orig_state","dest_consistent"],["type","orig_state","dest_consistent","dest_was_zero"]):
    print(alt,run(alt),flush=True)
