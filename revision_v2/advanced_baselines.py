"""Matched frozen-prefix adaptations, not official reproductions.
FedLAMA: epoch-clock version of AAAI 2023 Algorithms 1-2, phi=2.
FedLWS: ICLR 2025 Eq. 8-9, uniform aggregation, delta as pseudo-gradient.
FedLSC intentionally omitted: full algorithm not verified.
"""
import argparse, copy, json, math, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
import supplement as s


def layer_map(model):
    groups = {}
    for n,p in model.named_parameters():
        groups.setdefault(n.rsplit('.',1)[0], []).append(n)
    return groups


def vector(state, names):
    return torch.cat([state[n].reshape(-1) for n in names])


def snapshot(model):
    return {n:p.detach().cpu().clone() for n,p in model.named_parameters()}


def intervals(scores, sizes, phi=2):
    total = sum(scores[g]*sizes[g] for g in scores)
    size = sum(sizes.values())
    d = z = 0.
    result = {}
    for g in sorted(scores, key=lambda g:(scores[g],g)):
        d += scores[g]*sizes[g]
        z += sizes[g]
        result[g] = phi if total > 1e-30 and d/total < 1-z/size else 1
    return result


def shrink(old, states, names, beta=.01):
    w = vector(old,names)
    updates = torch.stack([vector(x,names)-w for x in states])
    mean = updates.mean(0)
    tau = (updates-mean).norm(dim=1).mean().item()
    norm = w.norm().item()
    denom = norm+beta*tau*mean.norm().item()
    return norm/denom if denom>0 else 1.


def local_epoch(model, x, y, idx, loss_fn, a, seed, device):
    model.train()
    for m in model.modules():
        if isinstance(m,nn.BatchNorm2d): m.eval()
    opt=torch.optim.SGD(model.parameters(),lr=a.lr)
    for v,t in s.loader(x,y,idx,a.batch,True,seed):
        opt.zero_grad()
        loss=loss_fn(model(v.to(device).float()),t.to(device))
        loss.backward();opt.step()
    return snapshot(model)


def run(method, init, x,y,clients,val,test,a,seed,device,out):
    s.seed_all(seed)
    global_model=copy.deepcopy(init).to(device)
    layers=layer_map(global_model)
    old=snapshot(global_model)
    sizes={g:sum(old[n].numel() for n in ns) for g,ns in layers.items()}
    schedule={g:1 for g in layers}
    client_states=[copy.deepcopy(old) for _ in clients]
    counts=torch.bincount(y[np.concatenate(clients)],minlength=len(s.LABELS)).float()
    loss_fn=nn.CrossEntropyLoss(weight=(counts.sum()/(len(s.LABELS)*counts.clamp_min(1))).to(device))
    hist=[]; best=-1.; best_state=None; sent=0
    start=time.perf_counter()
    for r in range(1,a.rounds+1):
        old=snapshot(global_model)
        states=[]
        for i,idx in enumerate(clients):
            local=copy.deepcopy(global_model)
            if method=='fedlama_epoch':
                with torch.no_grad():
                    for n,p in local.named_parameters():p.copy_(client_states[i][n].to(device))
            states.append(local_epoch(local,x,y,idx,loss_fn,a,seed*10000+(r-1)*100+i,device))
            del local
        scores={}; factors={}; used=schedule.copy()
        synced=[]
        with torch.no_grad():
            params=dict(global_model.named_parameters())
            for g,ns in layers.items():
                if method=='fedlama_epoch' and r%schedule[g]!=0: continue
                synced.append(g)
                mean={n:sum(st[n] for st in states)/len(states) for n in ns}
                if method=='fedlws_uniform':
                    factor=shrink(old,states,ns,a.beta)
                    factors[g]=factor
                else:
                    factor=1.
                    scores[g]=sum(sum((st[n]-mean[n]).square().sum().item() for n in ns) for st in states)/(len(states)*schedule[g]*sizes[g])
                for n in ns:
                    params[n].copy_((mean[n]*factor).to(device))
                    if method=='fedlama_epoch':
                        for st in states: st[n]=mean[n].clone()
                sent+=2*len(clients)*sizes[g]
        if method=='fedlama_epoch':
            client_states=states
            if r%a.phi==0:
                assert len(scores)==len(layers)
                schedule=intervals(scores,sizes,a.phi)
        # Only fully synchronized global checkpoints are candidates for FedLAMA.
        full_sync=len(synced)==len(layers)
        metrics=s.evaluate(global_model,x,y,val,a,device) if full_sync else None
        if metrics is not None and metrics['macro_f1']>best:
            best=metrics['macro_f1'];best_state={n:v.detach().cpu().clone() for n,v in global_model.state_dict().items()}
        hist.append({'round':r,'validation':metrics,'full_sync':full_sync,'interval_used':used if method=='fedlama_epoch' else None,'interval_next':schedule if method=='fedlama_epoch' else None,'gamma':factors,'discrepancy':scores,'cumulative_parameter_transfers':sent})
        (out/'history.json').write_text(json.dumps(hist,indent=2))
        print(method,seed,r,metrics,flush=True)
    assert best_state is not None
    global_model.load_state_dict(best_state)
    torch.save(best_state,out/'best.pt')
    result=s.evaluate(global_model,x,y,test,a,device)
    result.update(elapsed_seconds=time.perf_counter()-start,parameter_transfers=sent,best_validation_macro_f1=best)
    (out/'test.json').write_text(json.dumps(result,indent=2))


def self_test():
    assert intervals({'a':1.,'b':9.},{'a':1,'b':1})=={'a':2,'b':1}
    w={'p':torch.tensor([1.,2.])}
    st=[{'p':torch.tensor([2.,2.])},{'p':torch.tensor([2.,2.])}]
    assert shrink(w,st,['p'])==1.
    st[1]['p']=torch.tensor([1.,3.])
    assert 0<shrink(w,st,['p'])<1
    print('Aggregation primitive tests passed.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--dataset',choices=['ham','pad','both'],default='both');p.add_argument('--alphas',type=float,nargs='+',default=[.5]);p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44]);p.add_argument('--rounds',type=int,default=30);p.add_argument('--self-test',action='store_true');args=p.parse_args()
    self_test()
    if args.self_test:return
    if args.rounds<2 or args.rounds%2:p.error('Rounds must be positive and even.')
    root=args.root.resolve();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for dataset in (['ham','pad'] if args.dataset=='both' else [args.dataset]):
        a=SimpleNamespace(rounds=args.rounds,size=112,batch=32,lr=.003,clients=5,beta=.01,phi=2)
        if dataset=='ham':
            s.LABELS=['akiec','bcc','bkl','df','mel','nv','vasc']
            df=pd.read_csv(root/'data'/'metadata'/'HAM10000_metadata_clean.csv');tr,va,te=s.split(df);cache=root/'revision_v2'/'outputs'
        else:
            df=s.pad_metadata(root/'data'/'PAD-UFES-20');s.LABELS=sorted(df.dx.unique());tr,va,te=s.pad_split(df);cache=root/'revision_v2'/'supplementary_outputs'/'pad'
        cache.mkdir(parents=True,exist_ok=True)
        y=torch.tensor(df.dx.map({n:i for i,n in enumerate(s.LABELS)}).to_numpy(),dtype=torch.long)
        x,backbone=s.cache_features(df,root,cache,a.size,device,a.batch)
        for alpha in args.alphas:
            for seed in args.seeds:
                s.seed_all(seed);init=s.head(backbone)
                clients=(s.partition if dataset=='ham' else s.pad_partition)(df,tr,a.clients,alpha,seed)
                for method in ['fedlama_epoch','fedlws_uniform']:
                    out=root/'revision_v2'/'remaining_outputs'/'advanced'/dataset/f'{method}_a{alpha}_s{seed}_r{a.rounds}'
                    out.mkdir(parents=True,exist_ok=True)
                    if (out/'test.json').exists(): print('Skipping',out);continue
                    (out/'config.json').write_text(json.dumps({**vars(a),'alpha':alpha,'seed':seed,'method':method,'dataset':dataset,'client_sizes':list(map(len,clients)),'split_sizes':[len(tr),len(va),len(te)],'aggregation':'uniform','weighted':True,'scope':'matched frozen-prefix adaptation; FedLAMA synchronizes at epoch boundaries rather than equal SGD-step intervals; FedLWS uses local model deltas as pseudo-gradients; no privacy mechanism'},indent=2))
                    run(method,init,x,y,clients,va,te,a,seed,device,out)
        del x,backbone
    print('Advanced baseline runs complete.')
if __name__=='__main__':main()
