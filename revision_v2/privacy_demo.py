"""Toy aggregate-only and Gaussian-mechanism diagnostic, NOT production security.
Two noncolluding aggregators receive additive integer shares. This single-process
emulation does not establish a secure transport protocol. No medical training.
"""
import argparse, json, math, secrets
from pathlib import Path
import numpy as np

def secure_sum_demo(vectors,scale=2**20):
    # Fixed-point encoding, uint64 modular arithmetic, fresh OS-generated shares.
    x=np.asarray(vectors,dtype=np.float64)
    if not np.isfinite(x).all() or np.max(np.abs(x))*scale*len(x)>=2**62:
        raise ValueError('Unsafe fixed-point range')
    a=np.zeros(x.shape[1],dtype=np.uint64); b=a.copy()
    for v in x:
        q=np.rint(v*scale).astype(np.int64).view(np.uint64)
        mask=np.frombuffer(secrets.token_bytes(8*len(v)),dtype=np.uint64)
        a+=mask; b+=q-mask
    return (a+b).view(np.int64).astype(np.float64)/scale

def clip(v,C):
    return v*min(1.,C/max(np.linalg.norm(v),1e-30))

def epsilon_zcdp(T,sigma,delta):
    # Gaussian standard deviation = sigma times replacement sensitivity 2C.
    rho=T/(2*sigma**2)
    return rho+2*math.sqrt(rho*math.log(1/delta))

def main():
    p=argparse.ArgumentParser();p.add_argument('--rounds',type=int,default=30);p.add_argument('--sigma',type=float,default=5.0);p.add_argument('--delta',type=float,default=1e-5);a=p.parse_args()
    if not (a.rounds>0 and a.sigma>0 and 0<a.delta<1):p.error('Invalid budget parameters')
    rng=np.random.default_rng(42); C=1.; k=5
    # Synthetic model, control, direction blocks jointly clipped, not separate releases.
    raw=rng.normal(size=(k,18)); clipped=np.array([clip(v,C) for v in raw]); secure=secure_sum_demo(clipped)
    err=float(np.max(np.abs(secure-clipped.sum(0)))); assert err<=k/(2*2**20)+1e-12
    # The demonstration below uses deterministic noise solely for reproducible testing;
    # it is NOT a DP release. A trusted noise mechanism with protected RNG is required.
    demo_noisy=secure+rng.normal(0,2*C*a.sigma,size=secure.shape)
    report={'scope':'synthetic fixed-point aggregate recovery; theoretical continuous Gaussian budget only, no end-to-end DP or deployed cryptography','clients':k,'max_quantization_error':err,'joint_clip_norm':C,'replacement_sensitivity_continuous':2*C,'sigma_multiplier':a.sigma,'rounds':a.rounds,'delta':a.delta,'theoretical_epsilon_zcdp':epsilon_zcdp(a.rounds,a.sigma,a.delta),'synthetic_noisy_output_norm':float(np.linalg.norm(demo_noisy)),'conditions':'fixed client membership, full participation, all released model/control/direction data jointly clipped, trusted noise mechanism, no raw statistics or private validation leakage. Fixed-point sensitivity and finite-precision noise need separate analysis.'}
    out=Path(__file__).resolve().parent/'supplementary_outputs'/'privacy_demo';out.mkdir(parents=True,exist_ok=True);(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
