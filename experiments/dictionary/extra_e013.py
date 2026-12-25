"""E013 follow-up numbers, chosen AFTER seeing the results (descriptive only). Same demonstration bootstrap."""
import json, sys, numpy as np
for f in sys.argv[1:]:
    rng=np.random.default_rng(0); r=json.load(open(f)); dm=np.array(r.pop("demo")); ds=np.unique(dm); g=[np.nonzero(dm==d)[0] for d in ds]
    B=[np.concatenate([g[i] for i in rng.integers(0,len(ds),len(ds))]) for _ in range(4000)]
    T={c:np.array(v["true"])*100. for c,v in r.items()}; print(f)
    for a,b in (("own_goal","zero"),("plain1024","zero"),("zero","plain64"),("zero","raw"),("own_goal","plain1024")):
        d=T[a]-T[b]; print(f"  {a}-{b}: {d.mean():.1f} [%.0f, %.0f]"%tuple(np.percentile([d[i].mean() for i in B],[2.5,97.5])))
    u=lambda c:100*(T[c].mean()-T["none"].mean())/(T["own_goal"].mean()-T["none"].mean()); print("  useful",{c:round(u(c),2) for c in T}, {c:int(T[c].sum()/100) for c in T})
    for c in ("wrong_zero","wrong_own"):
        v=r[c]; n=(np.array(v["end_to_wrong"])<np.array(v["end_to_true"]))*100.; print("  nearer wrong",c,round(n.mean(),1))
