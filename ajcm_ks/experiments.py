"""Named experiment configurations mapped to manuscript Tables 3–9."""
from dataclasses import replace
from .selector import SelectorConfig

WEIGHTS = {
    "W1": (1/3,1/3,1/3), "W2":(7/17,7/17,3/17),
    "W3":(8/17,6/17,3/17), "W4":(6/17,8/17,3/17),
    "W5":(3/8,3/8,1/4), "W6":(4/9,4/9,1/9),
}
DEFAULT_SEEDS = (42,123,2026)

def experiment(name, seed=42, budget=8):
    c = SelectorConfig(seed=seed,budget=budget)
    if name in ("ajcm","adaptive"):
        return c
    if name in ("uniform","random","motion"):
        return replace(c,method=name)
    if name in WEIGHTS:
        return replace(c,weights=WEIGHTS[name])
    if name.startswith("pool-"):
        p=int(name.split("-")[1])
        if p not in (17,34,51,68):
            raise ValueError("Supported manuscript pools: 17, 34, 51, 68")
        return replace(c,fixed_pool=p)
    if name.startswith("fitness-"):
        keep=name.split("-")[1]
        if keep not in ("R","C","M","RC","RM","CM","RCM"):
            raise ValueError("Invalid fitness subset")
        weights=tuple(w if key in keep else 0. for key,w in zip("RCM",c.weights))
        return replace(c,weights=tuple(w/sum(weights) for w in weights))
    if name=="no-ga":
        return replace(c,search="initial")
    if name=="fixed-ga":
        return replace(c,search="fixed",fixed_populations=40)
    if name.startswith("stop-"):
        _,p,e=name.split("-",2)
        return replace(c,patience=int(p),epsilon=float(e))
    raise ValueError(f"Unknown experiment: {name}")
