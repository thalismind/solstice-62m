"""Alternating timing of cumulative options on the full fast stack. About a minute with warm compiler caches."""
import json, statistics, sys, time
from pathlib import Path
import torch, train_lora as T
from lora_triton import install
from fused_adapter import Shadow, install as enable_ab
dev=torch.device("cuda"); amp=dict(device_type="cuda",dtype=torch.bfloat16); B=16
T.TEACHER=Path("pytorch/d62-1224/teacher.safetensors"); T.G.CONFIG=T.load_config("configs/d62-1224.json")
d=torch.load("forest.pt",weights_only=True); x0=T.to_x0(d["rgba"].numpy(),dev)
pool=d["pool"].to(dev); tok,mask=T.trim_prompt(d["tokens"].to(dev),d["mask"].to(dev)); bk=T.sc_bucket_sizes(B)
STEPS=("prefetch","kv","kv-split","kv-split-shadow")
def build(name):
    torch.manual_seed(42); m=T.load_teacher(dev); ad=T.add_adapters(m,16,16,"all","attn+mlp"); m.to(dev)
    ps=[p for a in ad.values() for p in (a.A,a.B)]
    T.precast_frozen(m); install(m,"all"); sh=Shadow(ad) if "shadow" in name else None
    enable_ab(ad,tiles=True,split="split" in name,shadow=sh); m.share_kv="kv" in name
    opt=torch.optim.AdamW(ps,lr=1e-4,betas=(.9,.99),weight_decay=0.)
    if sh: opt.register_step_post_hook(sh.refresh)
    return torch.compile(m,mode="reduce-overhead",fullgraph=True,dynamic=False),ps,opt
def draws(n,g):
    o=[]
    for _ in range(n):
        o.append((torch.randint(len(x0)-4,(B,),device=dev,generator=g),torch.randn(B,device=dev,generator=g).sigmoid().clamp(1e-4,1-1e-4),
                  torch.randn((B,*x0.shape[1:]),device=dev,generator=g),torch.rand(B,device=dev,generator=g)<.5))
    return [(*a,r) for a,r in zip(o,T.sc_indices([a[3] for a in o]))]
def block(s,seed,n=50):
    m,ps,opt=s; g=torch.Generator(device=dev).manual_seed(seed); torch.cuda.synchronize(); t0=time.perf_counter(); ls=[]
    for i,t,e,u,r in draws(n,g):
        x=x0[i]; tt=t[:,None,None,None]
        p=T.lora_prediction(m,(1-tt)*x+tt*e,t,pool[i],tok[i],mask[i],amp,sparse_sc=True,use_sc=u,sc_buckets=bk,sc_rows=r)
        l=(T.loss_weights(x)*(p.float()-(e-x)).square()).mean(); opt.zero_grad(set_to_none=True); l.backward()
        torch.nn.utils.clip_grad_norm_(ps,1.); opt.step(); ls.append(l.detach())
    torch.cuda.synchronize(); return 1e3*(time.perf_counter()-t0)/n, torch.stack(ls).tolist()
names=sys.argv[2:] or STEPS
torch._dynamo.config.recompile_limit=8*len(names)   # three batch shapes per mode, all on one forward()
S={k:build(k) for k in names}
for k,s in S.items():
    for z in bk:
        for _ in range(3):
            with torch.no_grad(),torch.autocast(**amp): s[0](x0[:z].clone(),x0.new_full((z,),.5),pool[:z].clone(),tok[:z].clone(),mask[:z].clone(),sc=torch.zeros_like(x0[:z]))
    block(s,1,20)
ms={k:[] for k in names}; ls={k:[] for k in names}
for rep in range(int(sys.argv[1]) if len(sys.argv)>1 else 6):
    for k in (names if rep%2==0 else names[::-1]):
        a,b=block(S[k],100+rep); ms[k].append(a); ls[k]+=b
for k in names:
    print(json.dumps(dict(mode=k,median_ms=round(statistics.median(ms[k]),2),min_ms=round(min(ms[k]),2),blocks=[round(v,2) for v in ms[k]],
        max_loss_rel_vs_first=max(abs(a-b)/b for a,b in zip(ls[k],ls[names[0]])))),flush=True)
