"""Joint-message privacy/aggregation TRAINING diagnostic, not deployed security.
Run next to supplement.py. Fixed public membership; full participation; replacement
of one training client's whole local dataset. No private validation/model selection.
Only the ideal Gaussian release has the stated theoretical budget; the finite
precision implementation and central simulator are not certified DP or secure FL.
"""
import argparse, copy, json, math, secrets, time
from pathlib import Path
import numpy as np

SCALE = 2**24

def normcap(v, bound):
    return v * min(1., bound / max(float(np.linalg.norm(v)), 1e-30))

class Aggregate:
    def __init__(self, d, mode, C, sigma):
        self.d, self.mode, self.C, self.sigma = d, mode, C, sigma
        self.n = 0
        self.a = np.zeros(d, dtype=np.uint64)
        self.b = np.zeros(d, dtype=np.uint64)
        self.raw = np.zeros(d, dtype=np.float64) if mode == 'plain' else None
    def submit(self, v):
        v = np.asarray(v, dtype=np.float64)
        if v.shape != (self.d,) or not np.isfinite(v).all():
            raise ValueError('Nonfinite or invalid message')
        if self.mode == 'plain':
            self.raw += v
        else:
            if self.mode == 'dp': v = normcap(v, self.C)
            if np.max(np.abs(v))*SCALE*1000 >= 2**62:
                raise ValueError('Unsafe fixed-point range')
            q = np.rint(v*SCALE).astype(np.int64).view(np.uint64)
            mask = np.frombuffer(secrets.token_bytes(8*self.d), dtype=np.uint64)
            # Emulated separate recipients; neither individual share decodes v.
            self.a += mask
            self.b += q-mask
        self.n += 1
    def release(self):
        assert self.n > 0
        if self.mode == 'plain': return self.raw / self.n
        total = (self.a+self.b).view(np.int64).astype(np.float64)/SCALE
        if self.mode == 'dp':
            # TRUSTED noise boundary: unnoised sum is not returned/logged.
            # Include quantization in L2 replacement sensitivity bound.
            sensitivity = 2*self.C + math.sqrt(self.d)/SCALE
            rng = np.random.default_rng(secrets.randbits(128))
            total += rng.normal(0, self.sigma*sensitivity, size=self.d)
        return total/self.n

def budget(T,sigma,delta):
    rho=T/(2*sigma**2)
    return rho+2*math.sqrt(rho*math.log(1/delta))

def selftest():
    rng=np.random.default_rng(42); v=rng.normal(size=(5,37))
    a=Aggregate(37,'secure',1,5)
    for z in v: a.submit(z)
    err=float(np.max(np.abs(a.release()-v.mean(0))))
    assert err <= 0.5/SCALE+1e-12
    assert np.linalg.norm(normcap(v[0],1))<=1+1e-12
    b=Aggregate(37,'dp',1,5)
    for z in v:b.submit(z)
    assert np.isfinite(b.release()).all()
    print('Primitive self-test passed; mean recovery error:',err)
    return err

def run(s, torch, init, x, y, clients, te, a, seed, method, mode, out, device):
    s.seed_all(seed)
    model=copy.deepcopy(init).to(device)
    names=list(dict(model.named_parameters()))
    shapes=[p.shape for p in model.parameters()]; sizes=[p.numel() for p in model.parameters()]
    cuts=np.cumsum([0]+sizes); D=int(cuts[-1]); K=len(clients)
    gm=s.groups(dict(model.named_parameters())); groups=sorted(set(gm.values()))
    group_idx={g:np.concatenate([np.arange(cuts[j],cuts[j+1]) for j,n in enumerate(names) if gm[n]==g]) for g in groups}
    beta={g:1. for g in groups}
    c=np.zeros(D,np.float32); cs=[np.zeros(D,np.float32) for _ in clients]
    # Fixed public scales, no globally collected class counts.
    model_scale=.1; control_scale=1.; direction_scale=1.
    dim=3*D if method=='adaptive' else 2*D
    def flat(m):return torch.cat([p.detach().flatten() for p in m.parameters()]).cpu().numpy().copy()
    hist=[]; loss_fn=torch.nn.CrossEntropyLoss()
    start=time.time()
    for r in range(a.rounds):
        old=flat(model); used=beta.copy()
        bvec=np.empty(D,np.float32)
        for g,ix in group_idx.items(): bvec[ix]=beta[g]
        agg=Aggregate(dim,mode,a.clip,a.sigma)
        for i,idx in enumerate(clients):
            local=copy.deepcopy(model).to(device); local.train()
            for mod in local.modules():
                if isinstance(mod,torch.nn.BatchNorm2d):mod.eval()
            opt=torch.optim.SGD(local.parameters(),lr=a.lr)
            correction=bvec*(c-cs[i]); corr=[torch.from_numpy(correction[cuts[j]:cuts[j+1]].reshape(shapes[j])).to(device) for j in range(len(names))]
            steps=0
            for v,t in s.loader(x,y,idx,a.batch,True,seed*10000+r*100+i):
                opt.zero_grad(); loss=loss_fn(local(v.to(device).float()),t.to(device));loss.backward()
                with torch.no_grad():
                    for p,z in zip(local.parameters(),corr):p.grad.add_(z)
                opt.step();steps+=1
            delta=flat(local)-old
            new=-delta/(steps*a.lr)-correction
            dc=new-cs[i]; cs[i]=new
            blocks=[delta/model_scale,dc/control_scale]
            if method=='adaptive':
                q=np.zeros(D,np.float32)
                for ix in group_idx.values():
                    u=delta[ix]; n=float(np.linalg.norm(u))
                    if n>1e-12:q[ix]=u/n
                blocks.append(q/direction_scale)
            agg.submit(np.concatenate(blocks))
            del local,opt,corr,delta,dc,blocks
        z=agg.release()
        dw=z[:D]*model_scale; dc=z[D:2*D]*control_scale
        if mode=='dp':
            # Bounded post-processing to avoid exploding parameters under high-dimensional noise.
            dw=normcap(dw,1.); dc=normcap(dc,1.)
        with torch.no_grad():
            for j,p in enumerate(model.parameters()):
                p.add_(torch.from_numpy(dw[cuts[j]:cuts[j+1]].reshape(shapes[j])).to(device=device,dtype=p.dtype))
        c+=dc.astype(np.float32)
        scores={}
        if method=='adaptive':
            q=z[2*D:]*direction_scale
            for g,ix in group_idx.items():scores[g]=float(np.clip(1-np.dot(q[ix],q[ix]),0,1))
            m=np.mean(list(scores.values()))
            beta={g:float(np.clip(1+.5*(v/m-1),.5,1.5)) if m>1e-12 else 1. for g,v in scores.items()}
        # No raw client statistics or validation metrics are logged.
        hist.append({'round':r+1,'beta_used':used,'beta_next':beta.copy(),'released_direction_score':scores})
        (out/'history.json').write_text(json.dumps(hist,indent=2))
        print(mode,method,seed,'round',r+1,flush=True)
    metrics=s.evaluate(model,x,y,te,a,device)
    torch.save(model.state_dict(),out/'final.pt')
    report={'method':method,'mode':mode,'seed':seed,'rounds':a.rounds,'clients':K,'dimension':dim,'alpha':a.alpha,'lr':a.lr,'weighted':False,'selection':'fixed final round','model_scale':model_scale,'control_scale':control_scale,'direction_scale':direction_scale,'clip':a.clip if mode=='dp' else None,'sigma':a.sigma if mode=='dp' else None,'delta':a.delta if mode=='dp' else None,'ideal_single_run_epsilon':budget(a.rounds,a.sigma,a.delta) if mode=='dp' else None,'quantized_sensitivity_bound':2*a.clip+math.sqrt(dim)/SCALE if mode=='dp' else None,'scope':'single-process trusted aggregation simulation; ideal Gaussian client-replacement budget conditional on fixed public partitions and public/disjoint evaluation; finite-precision sampling not certified; no joint release guarantee with nonprivate arms','elapsed_seconds':time.time()-start}
    (out/'config.json').write_text(json.dumps(report,indent=2))
    (out/'test.json').write_text(json.dumps(metrics,indent=2));print(metrics,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--rounds',type=int,default=30);p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);p.add_argument('--modes',nargs='+',choices=['plain','secure','dp'],default=['plain','secure','dp']);p.add_argument('--methods',nargs='+',choices=['scaffold','adaptive'],default=['scaffold','adaptive']);p.add_argument('--sigma',type=float,default=5);p.add_argument('--clip',type=float,default=1);p.add_argument('--delta',type=float,default=1e-5);p.add_argument('--alpha',type=float,default=.5);p.add_argument('--lr',type=float,default=.003);p.add_argument('--size',type=int,default=112);p.add_argument('--batch',type=int,default=32);a=p.parse_args()
    if not (a.rounds>0 and a.sigma>0 and a.clip>0 and 0<a.delta<1):p.error('Invalid parameters')
    selftest()
    if a.self_test:return
    import supplement as s
    import torch, pandas as pd
    root=Path(__file__).resolve().parents[1]; base=root/'revision_v2'/'remaining_outputs'/'privacy_training';base.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(root/'data'/'metadata'/'HAM10000_metadata_clean.csv');tr,va,te=s.split(df)
    y=torch.tensor(df.dx.map({n:i for i,n in enumerate(s.LABELS)}).to_numpy(),dtype=torch.long)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');print('Device:',device,flush=True)
    x,backbone=s.cache_features(df,root,root/'revision_v2'/'outputs',a.size,device,a.batch)
    for seed in a.seeds:
        s.seed_all(seed);init=s.head(backbone);clients=s.partition(df,tr,5,a.alpha,seed)
        for method in a.methods:
            for mode in a.modes:
                out=base/f'{method}_{mode}_s{seed}_r{a.rounds}_a{a.alpha}_lr{a.lr}_b{a.batch}_size{a.size}_C{a.clip}_sigma{a.sigma}_delta{a.delta}'
                out.mkdir(exist_ok=True)
                if (out/'test.json').exists():print('Skipping',out.name);continue
                run(s,torch,init,x,y,clients,te,a,seed,method,mode,out,device)
if __name__=='__main__':main()
