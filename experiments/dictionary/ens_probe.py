"""E010 dev probe: does averaging independent zero-match maps raise Facts? (dev windows)"""
from action_dictionary import *
m = np.load("../../results/e009/maps_twoway.npz"); fw, bw = Pair("ours","released","dev"), Pair("released","ours","dev")
def sc(p,W,b):
    s=p.score(lambda Q:Q@W+b); return f"{s['facts']:.0f}/{s['future']:.0f} ["+" ".join(f"{a:.0f}" for a,_ in s['groups'].values())+"]"
pr=lambda W:(lambda U,_,V:U@V)(*np.linalg.svd(W))
Ws=[m[f"f{k}W"] for k in range(10,15)]; mx,my=fw.pa.mean(0).astype(float),fw.pb.mean(0).astype(float)
for i in range(5): print(k:=i, sc(fw,Ws[i],my-mx@Ws[i]), sc(bw,Ws[i].T,mx-my@Ws[i].T), "cos to 0 %.2f"%((Ws[i]*Ws[0]).sum()/np.linalg.norm(Ws[i])/np.linalg.norm(Ws[0])))
for nm,W in (("avg",np.mean(Ws,0)),("avg->rotation",pr(np.mean(Ws,0)))): print(nm, sc(fw,W,my-mx@W), sc(bw,W.T,mx-my@W.T), np.round(np.linalg.svd(W)[1][[0,96,191]],2))
for p in (fw,bw):
    f=linear(p.X[:1024],p.Y[:1024]); z=np.zeros((1,192)); W=f(np.eye(192))-f(z); U,s,V=np.linalg.svd(W); print("linear1024",sc(p,W,f(z)[0]),np.round(s[[0,48,96,144,191]],2))
for m_ in ("ours","released"):
    e=np.linalg.eigvalsh(np.cov(D[m_+"_probe"].T.astype(float)))[::-1]; print(m_,"cov eigs",np.round(e[[0,10,48,96,144,191]],3))
