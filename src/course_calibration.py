"""Regularized marginal ML (1PL) candidate estimates; not automatic validation."""
import numpy as np
from collections import defaultdict

def calibrate(items, rows, min_n=30, min_outcome=5):
    # Select a single first ranked session per person; exclude previously exposed items.
    ids=[i["item_id"] for i in items]
    index={k:j for j,k in enumerate(ids)}
    first_ranked={}
    first_seen=set()
    selected=[]
    for r in rows:
        pair=(r["player_id"],r["item_id"])
        if r["mode"]=="ranked":
            first_ranked.setdefault(r["player_id"],r["attempt_id"])
            if first_ranked[r["player_id"]]==r["attempt_id"] and pair not in first_seen and r["item_id"] in index:
                selected.append(r)
        first_seen.add(pair)
    people=sorted({r["player_id"] for r in selected})
    by_person={p:k for k,p in enumerate(people)}
    data=np.full((len(people),len(ids)),np.nan)
    for r in selected:
        data[by_person[r["player_id"]],index[r["item_id"]]]=int(r["correct"])
    mask=np.isfinite(data)
    y=np.nan_to_num(data)
    n=mask.sum(axis=0)
    correct=y.sum(axis=0)
    original=np.array([float(i["b_value"]) for i in items])
    diagnostics=[{"Item":k,"VL":items[j]["lecture"],"n":int(n[j]),"richtig":int(correct[j]),
                  "falsch":int(n[j]-correct[j]),"p":float(correct[j]/n[j]) if n[j] else None,
                  "beta_expert":float(original[j])} for j,k in enumerate(ids)]
    def unavailable(message):
        return {"diagnostics":diagnostics,"parameters":None,"message":message}
    if np.any((n<min_n)|(correct<min_outcome)|((n-correct)<min_outcome)):
        return unavailable(f"Nicht genügend Kalibrierungsdaten: je Item mindestens {min_n} Erstbearbeitungen im ersten gewerteten Test, davon mindestens {min_outcome} richtige und falsche Antworten. Diese Grenzen sind Pilotregeln, keine Validitätsgarantie.")
    # Require a connected person-item incidence design.
    adjacency=mask.astype(int).T @ mask.astype(int)
    reachable={0}
    while True:
        expanded=reachable|{j for i in reachable for j in np.flatnonzero(adjacency[i])}
        if expanded==reachable:
            break
        reachable=expanded
    if len(reachable)!=len(ids):
        return unavailable("Das Person-Item-Design ist nicht verbunden; gemeinsame Skala nicht hinreichend abgesichert.")
    # Gauss-grid integration under N(0,1). Missing-by-design entries contribute no likelihood.
    grid=np.linspace(-5.,5.,201)
    prior=-.5*grid**2
    b=original.copy()
    ridge=.25
    converged=False
    for iteration in range(500):
        p=1/(1+np.exp(-(grid[:,None]-b[None,:])))
        p=np.clip(p,1e-10,1-1e-10)
        lp=y@np.log(p).T+(mask-y)@np.log1p(-p).T+prior[None,:]
        w=np.exp(lp-lp.max(axis=1,keepdims=True))
        w/=w.sum(axis=1,keepdims=True)
        expected=w.T@mask.astype(float)
        bnew=b.copy()
        # M-step: maximize expected complete log likelihood with weak normal penalty.
        for _ in range(30):
            p=1/(1+np.exp(-(grid[:,None]-bnew[None,:])))
            grad=(expected*p).sum(axis=0)-correct-ridge*(bnew-original)
            info=(expected*p*(1-p)).sum(axis=0)+ridge
            delta=np.clip(grad/info,-1.,1.)
            bnew+=delta
            if np.max(np.abs(delta))<1e-7:
                break
        if np.max(np.abs(bnew-b))<1e-5:
            b=bnew
            converged=True
            break
        b=bnew
    if not converged or not np.all(np.isfinite(b)):
        return unavailable("EM nicht konvergiert; keine Kandidaten freigeben.")
    for j,d in enumerate(diagnostics):
        d["beta_candidate"]=round(float(b[j]),4)
        d["delta"]=round(float(b[j]-original[j]),4)
    return {"diagnostics":diagnostics,"parameters":{k:float(b[j]) for j,k in enumerate(ids)},
            "message":f"Regularisierte 1PL-MML-Kandidatenschätzung mit fixierter N(0,1)-Personenverteilung; {len(people)} Personen. Vor Freigabe Modellfit, Unsicherheit, Dimensionalität, lokale Abhängigkeit, Stichprobeneffekte und Skalenvergleich prüfen. Kein Andersen-CML-Test."}
