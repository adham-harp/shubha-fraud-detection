import os,sys,pandas as pd,numpy as np
R=os.path.expanduser("~/mnt/shubha-fraud-detection"); sys.path.insert(0,R+"/src")
from shubha.sampling import stratified_split
cols=["step","type","amount","nameOrig","oldbalanceOrg","newbalanceOrig","nameDest","oldbalanceDest","newbalanceDest","isFraud"]
key=lambda d:(d.step.astype(str)+"|"+d.nameOrig+"|"+d.nameDest+"|"+d.amount.astype(str))
tr=pd.read_csv(R+"/data/processed/train_sample.csv",usecols=cols)
te=pd.read_csv(R+"/data/processed/test_natural.csv",usecols=cols)
fit,val=stratified_split(tr,test_fraction=0.2,seed=42)
excl=set(key(tr))|set(key(te)); print("excl",len(excl),flush=True)
parts=[]
for ch in pd.read_csv(R+"/data/processed/clean.csv",usecols=cols,chunksize=1000000):
    ch=ch[(ch.isFraud==0)]; ch=ch[~key(ch).isin(excl)]; parts.append(ch.sample(frac=0.25,random_state=42)); print(len(ch),flush=True)
pool=pd.concat(parts)
dev=pd.concat([val,pool]);print("dev",len(dev),"fraud",dev.isFraud.sum(),"legit",(dev.isFraud==0).sum())
fit.to_pickle("/tmp/exp/fit.pkl");val.to_pickle("/tmp/exp/val.pkl");dev.to_pickle("/tmp/exp/dev.pkl")
