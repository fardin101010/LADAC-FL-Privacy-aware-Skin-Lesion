"""Supplementary matched diagnostics; not a formal privacy implementation."""
import argparse, copy, json, random
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, Dataset
from torchvision.models import resnet18, ResNet18_Weights
from torchvision import transforms
from PIL import Image

LABELS = ["akiec","bcc","bkl","df","mel","nv","vasc"]
def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
def split(df, seed=42):
    assert df.image_id.is_unique and df.lesion_id.notna().all()
    assert df.groupby("lesion_id").dx.nunique().max()==1
    g=df.drop_duplicates("lesion_id")
    tr, te=train_test_split(g,test_size=.2,stratify=g.dx,random_state=seed)
    tr, va=train_test_split(tr,test_size=.2,stratify=tr.dx,random_state=seed)
    sets=[set(x.lesion_id) for x in (tr,va,te)]
    assert not any(sets[i]&sets[j] for i in range(3) for j in range(i))
    return [np.flatnonzero(df.lesion_id.isin(x).to_numpy()) for x in sets]
def partition(df, idx, k, alpha, seed):
    rng=np.random.default_rng(seed)
    g=df.iloc[idx].drop_duplicates("lesion_id")
    for _ in range(1000):
        bins=[[] for _ in range(k)]
        for label in LABELS:
            ids=g[g.dx==label].lesion_id.to_numpy().copy();rng.shuffle(ids)
            cuts=(np.cumsum(rng.dirichlet([alpha]*k))[:-1]*len(ids)).astype(int)
            for b, chunk in zip(bins,np.split(ids,cuts)): b.extend(chunk)
        clients=[idx[df.iloc[idx].lesion_id.isin(b).to_numpy()] for b in bins]
        if min(map(len,clients))>=32:
            assert np.array_equal(np.sort(np.concatenate(clients)),np.sort(idx))
            return clients
    raise RuntimeError("Could not partition; adjust number of clients or alpha.")
class Images(Dataset):
    def __init__(self,df,root,size):
        self.df=df;self.root=root
        self.tf=transforms.Compose([transforms.Resize((size,size)),transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    def __len__(self):return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; paths=[self.root/"data"/part/(r.image_id+".jpg") for part in ("HAM10000_images_part_1","HAM10000_images_part_2")]
        path=Path(r.image_path) if "pad_path" in self.df.columns else next((p for p in paths if p.exists()),None)
        if path is None: raise FileNotFoundError(r.image_id)
        with Image.open(path) as im:return self.tf(im.convert("RGB"))
def cache_features(df,root,out,size,device,batch):
    import hashlib
    key=hashlib.sha256(df[["image_id","lesion_id","dx"]].to_csv(index=False).encode()).hexdigest()[:16]
    path=out/f"features_{size}_{key}.pt"
    backbone=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    if path.exists():return torch.load(path,map_location="cpu"),backbone
    prefix=nn.Sequential(backbone.conv1,backbone.bn1,backbone.relu,backbone.maxpool,backbone.layer1,backbone.layer2,backbone.layer3,backbone.layer4[0]).to(device).eval()
    chunks=[]
    with torch.inference_mode():
        for i,x in enumerate(DataLoader(Images(df,root,size),batch_size=batch,num_workers=0)):
            chunks.append(prefix(x.to(device)).cpu().half())
            if i%20==0: print("Feature cache batch",i,flush=True)
    x=torch.cat(chunks);torch.save(x,path);return x,backbone
def head(backbone):
    return nn.Sequential(copy.deepcopy(backbone.layer4[1]),nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(512,len(LABELS)))
def groups(params):
    return {n:("residual" if n.startswith("0.") else "classifier") for n in params}
def beta_update(deltas,gm,mode):
    score={}
    for group in sorted(set(gm.values())):
        u=torch.stack([torch.cat([d[n].flatten() for n in gm if gm[n]==group]) for d in deltas])
        if mode=="original":
            score[group]=float(u.norm(dim=1).var(unbiased=False))
        else:
            norms=u.norm(dim=1); valid=norms>1e-12
            q=u[valid]/norms[valid,None]
            score[group]=float((1-q.mean(0).square().sum()).clamp(0,1)) if len(q)>1 else 0.
    m=np.mean(list(score.values()))
    return {g:float(np.clip(1+.5*(v/m-1),.5,1.5)) if m>1e-12 else 1. for g,v in score.items()},score
def loader(x,y,idx,batch,shuffle,seed):
    return DataLoader(TensorDataset(x[idx],y[idx]),batch_size=batch,shuffle=shuffle,generator=torch.Generator().manual_seed(seed))
@torch.no_grad()
def evaluate(model,x,y,idx,a,device):
    model.eval(); pred=[]
    for v,t in loader(x,y,idx,a.batch,False,0):pred.extend(model(v.to(device).float()).argmax(1).cpu().tolist())
    true=y[idx].numpy()
    return dict(accuracy=float(accuracy_score(true,pred)),macro_f1=float(f1_score(true,pred,labels=list(range(len(LABELS))),average="macro",zero_division=0)),balanced_accuracy=float(balanced_accuracy_score(true,pred)))
def run(method,init,x,y,clients,val,test,a,seed,device,out):
    seed_all(seed); model=copy.deepcopy(init).to(device)
    names=dict(model.named_parameters());gm=groups(names)
    c={n:torch.zeros_like(v,device="cpu") for n,v in names.items()}
    cs=[{n:torch.zeros_like(v) for n,v in c.items()} for _ in clients]
    beta={g:1. for g in set(gm.values())}; hist=[]; best=-1.;best_state=None
    # Global class counts are accessible in this simulation; no formal DP claim.
    counts=torch.bincount(y[np.concatenate(clients)],minlength=len(LABELS)).float()
    weights=(counts.sum()/(len(LABELS)*counts.clamp_min(1))).to(device) if a.weighted else None
    loss_fn=nn.CrossEntropyLoss(weight=weights)
    for r in range(a.rounds):
        old={n:v.detach().cpu().clone() for n,v in model.named_parameters()}
        ds=[]; dcs=[]; used=beta.copy(); buffers=[]
        for i,idx in enumerate(clients):
            local=copy.deepcopy(model).to(device); local.train()
            for mod in local.modules():
                if isinstance(mod,nn.BatchNorm2d) and not a.live_bn:mod.eval()
            opt=torch.optim.SGD(local.parameters(),lr=a.lr)
            steps=0
            train_idx=idx
            if a.equal_steps:
                rng=np.random.default_rng(seed*10000+r*100+i)
                # Equal image draws per client, while preserving client membership.
                target=int(np.ceil(sum(map(len,clients))/len(clients)/a.batch))*a.batch
                train_idx=rng.choice(idx,size=target,replace=True)
            for v,t in loader(x,y,train_idx,a.batch,True,seed*10000+r*100+i):
                opt.zero_grad(); loss=loss_fn(local(v.to(device).float()),t.to(device));loss.backward()
                with torch.no_grad():
                    for n,w in local.named_parameters():
                        if method=="fedprox":w.grad.add_(a.mu*(w-old[n].to(device)))
                        if method in ("scaffold","original","adaptive"):
                            w.grad.add_(used[gm[n]]*(c[n]-cs[i][n]).to(device))
                opt.step();steps+=1
            delta={n:w.detach().cpu()-old[n] for n,w in local.named_parameters()};ds.append(delta)
            if a.live_bn: buffers.append({n:v.detach().cpu().clone() for n,v in local.named_buffers()})
            if method in ("scaffold","original","adaptive"):
                # Corrected Option II for a beta-scaled correction, no weight decay.
                new={n:-delta[n]/(steps*a.lr)-used[gm[n]]*(c[n]-cs[i][n]) for n in c}
                dcs.append({n:new[n]-cs[i][n] for n in c});cs[i]=new
            del local,opt
        weights_agg=np.array([len(i) for i in clients],dtype=float);weights_agg/=weights_agg.sum()
        # Uniform aggregation for all methods here matches the uniform control objective.
        if not a.sample_weighted: weights_agg[:]=1/len(clients)
        with torch.no_grad():
            for n,w in model.named_parameters():w.add_(sum(float(q)*d[n] for q,d in zip(weights_agg,ds)).to(device))
        if a.live_bn:
            # Explicit policy: average floating running statistics; preserve maximum integer counters.
            with torch.no_grad():
                for n,v in model.named_buffers():
                    if v.is_floating_point():v.copy_(sum(float(q)*b[n] for q,b in zip(weights_agg,buffers)).to(device))
                    else:v.copy_(torch.stack([b[n] for b in buffers]).amax(dim=0).to(device))
        if dcs:
            for n in c:c[n]+=sum(d[n] for d in dcs)/len(clients)
        score={}
        if method in ("original","adaptive"):beta,score=beta_update(ds,gm,method)
        metrics=evaluate(model,x,y,val,a,device)
        hist.append(dict(round=r+1,beta_used=used,beta_next=beta.copy(),disagreement=score,**metrics))
        if metrics["macro_f1"]>best:
            best=metrics["macro_f1"];best_state={n:v.detach().cpu().clone() for n,v in model.state_dict().items()}
        print(method,seed,a.alpha,r+1,metrics,flush=True)
        (out/"history.json").write_text(json.dumps(hist,indent=2))
    model.load_state_dict(best_state);torch.save(best_state,out/"best.pt")
    # Test is deliberately separate: no test evaluation during tuning.
    if a.final_test:
        (out/"test.json").write_text(json.dumps(evaluate(model,x,y,test,a,device),indent=2))

def pad_metadata(folder):
    folder=Path(folder).resolve()
    files=list(folder.rglob("metadata.csv"));assert len(files)==1,"Expected exactly one metadata.csv"
    d=pd.read_csv(files[0]);required={"patient_id","lesion_id","img_id","diagnostic"};assert required<=set(d.columns),d.columns
    assert d[list(required)].notna().all().all()
    index={}
    for p in folder.rglob("*"):
        if p.suffix.lower() in (".png",".jpg",".jpeg"):
            assert p.stem not in index,"Duplicate image name: "+p.stem
            index[p.stem]=str(p)
    df=pd.DataFrame({"image_id":d.img_id.map(lambda z:Path(str(z)).stem),"lesion_id":d.patient_id.astype(str)+"/"+d.lesion_id.astype(str),"patient_id":d.patient_id.astype(str),"dx":d.diagnostic.astype(str)})
    df["image_path"]=df.image_id.map(index);df["pad_path"]=True
    assert len(df)==2298 and df.image_id.is_unique and df.image_path.notna().all(),"Dataset incomplete or duplicate"
    assert set(df.dx)=={"ACK","BCC","MEL","NEV","SCC","SEK"}
    return df

def pad_split(df):
    from sklearn.model_selection import GroupShuffleSplit
    labels=set(df.dx); all_idx=np.arange(len(df))
    # Fixed search based only on labels/group membership, not model outcomes.
    for tr0,te in GroupShuffleSplit(n_splits=100,test_size=.2,random_state=42).split(df,groups=df.patient_id):
        for i,j in GroupShuffleSplit(n_splits=100,test_size=.2,random_state=43).split(df.iloc[tr0],groups=df.iloc[tr0].patient_id):
            tr,va=tr0[i],tr0[j]
            if all(set(df.iloc[x].dx)==labels for x in (tr,va,te)):
                sets=[set(df.iloc[x].patient_id) for x in (tr,va,te)]
                assert not any(sets[i]&sets[j] for i in range(3) for j in range(i))
                return tr,va,te
    raise RuntimeError("No valid patient split")

def pad_partition(df,idx,k,alpha,seed):
    # Patients are indivisible; modal diagnosis determines the allocation stratum.
    d=df.iloc[idx];g=d.groupby("patient_id").dx.agg(lambda x:x.value_counts().sort_index().idxmax());rng=np.random.default_rng(seed)
    for _ in range(1000):
        bins=[[] for _ in range(k)]
        for label in LABELS:
            ids=g[g==label].index.to_numpy().copy();rng.shuffle(ids)
            cuts=(np.cumsum(rng.dirichlet([alpha]*k))[:-1]*len(ids)).astype(int)
            for b,c in zip(bins,np.split(ids,cuts)):b.extend(c.tolist())
        clients=[idx[d.patient_id.isin(b).to_numpy()] for b in bins]
        if min(map(len,clients))>=32:
            assert np.array_equal(np.sort(np.concatenate(clients)),np.sort(idx));return clients
    raise RuntimeError("No valid patient-level client partition")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--size",type=int,default=112);p.add_argument("--batch",type=int,default=32);p.add_argument("--lr",type=float,default=.001)
    p.add_argument("--alpha",type=float,default=.5);p.add_argument("--clients",type=int,default=5);p.add_argument("--mu",type=float,default=.01)
    p.add_argument("--seeds",type=int,nargs="+",default=[42]);p.add_argument("--methods",nargs="+",choices=["fedavg","fedprox","scaffold","original","adaptive"],default=["scaffold","adaptive"])
    p.add_argument("--weighted",action="store_true");p.add_argument("--final-test",action="store_true")
    p.add_argument("--live-bn",action="store_true");p.add_argument("--equal-steps",action="store_true");p.add_argument("--sample-weighted",action="store_true");p.add_argument("--pad",type=Path,default=None);a=p.parse_args()
    if a.sample_weighted and any(m not in ("fedavg","fedprox") for m in a.methods):p.error("Sample weighting is restricted to averaging/proximal arms; controls use the uniform objective.")
    root=a.root.resolve(); cache=root/"revision_v2"/"outputs";cache.mkdir(parents=True,exist_ok=True)
    out=root/"revision_v2"/"supplementary_outputs"/("pad" if a.pad else "ham");out.mkdir(parents=True,exist_ok=True)
    global LABELS
    if a.pad:
        df=pad_metadata(a.pad)
        LABELS=sorted(df.dx.unique())
        tr,va,te=pad_split(df)
        cache=out
    else:
        df=pd.read_csv(root/"data"/"metadata"/"HAM10000_metadata_clean.csv")
        tr,va,te=split(df)
    y=torch.tensor(df.dx.map({n:i for i,n in enumerate(LABELS)}).to_numpy(),dtype=torch.long)
    for name,idx in zip(("train","validation","test"),(tr,va,te)):df.iloc[idx].to_csv(out/f"{name}.csv",index=False)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu");print("Device:",device,"Split:",len(tr),len(va),len(te),flush=True)
    x,backbone=cache_features(df,root,cache,a.size,device,a.batch)
    for seed in a.seeds:
        seed_all(seed); init=head(backbone); clients=pad_partition(df,tr,a.clients,a.alpha,seed) if a.pad else partition(df,tr,a.clients,a.alpha,seed)
        for method in a.methods:
            dest=out/f"{method}_a{a.alpha}_k{a.clients}_s{seed}_r{a.rounds}_size{a.size}_lr{a.lr}_mu{a.mu}_weighted{a.weighted}_liveBN{a.live_bn}_equalSteps{a.equal_steps}_sampleWeighted{a.sample_weighted}"
            dest.mkdir(exist_ok=True);
            if (dest/"test.json").exists() or ((dest/"history.json").exists() and len(json.loads((dest/"history.json").read_text()))==a.rounds and not a.final_test):
                print("Skipping completed",dest.name);continue
            (dest/"config.json").write_text(json.dumps({**vars(a),"pad":str(a.pad) if a.pad else None,"root":str(root),"seed":seed,"method":method,"client_sizes":list(map(len,clients))},indent=2))
            run(method,init,x,y,clients,va,te,a,seed,device,dest)
if __name__=="__main__":main()
