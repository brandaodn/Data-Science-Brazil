import sys, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, "revisao")
exec(open('revisao/carregar_notebook.py').read())
from lib_revisao import *
from lib_revisao import _bounds
from joblib import Parallel, delayed
d3, X3 = _dados_salario(df)
ufs = df.loc[d3.index, "uf"].astype(object).fillna("NA_" + df.loc[d3.index, "regiao"].astype(str)).to_numpy()
lo, hi = d3.salario_lo.to_numpy(), d3.salario_hi.to_numpy()
reg = d3.regiao_modelo.to_numpy()
cols = list(X3.columns)

def group_of(c):
    if c.startswith("regiao_modelo_"): return "REGION"
    if c == "const": return "const"
    if c.startswith("modalidade_"): return "work arrangement"
    if c.startswith("ano_"): return "year"
    for v in CONTROLES:
        if c.startswith(v): return v
    return "other"
groups = np.array([group_of(c) for c in cols])

def decompose(beta, X, reg):
    X = np.asarray(X, float)
    out = {}
    base = reg == "Sudeste"
    regterm = groups == "REGION"
    for r in ["Sul", "Nordeste", "Norte/Centro-Oeste"]:
        m = reg == r
        # original (notebook) method: medians of exp(Xb), region terms zeroed
        obs = np.median(np.exp(X[m] @ beta)); obs_ref = np.median(np.exp(X[base] @ beta))
        Xc = X[m].copy(); Xc[:, regterm] = 0
        cf = np.median(np.exp(Xc @ beta))
        gap = 100 * (obs / obs_ref - 1); gc = 100 * (cf / obs_ref - 1)
        out[(r, "total_pct")] = gap; out[(r, "composition_pct")] = gc; out[(r, "returns_pct")] = gap - gc
        # linear (mean log) detailed decomposition
        dX = X[m].mean(0) - X[base].mean(0)
        contrib = dX * beta
        out[(r, "mean_log_gap")] = contrib.sum()
        for g in np.unique(groups):
            out[(r, "ml_" + g)] = contrib[groups == g].sum()
    return out

fit = fit_interval(X3, lo, hi, hessian=False)
point = decompose(fit["beta"], X3, reg)

def boot(seed):
    rng = np.random.default_rng(seed)
    u = np.unique(ufs); pick = rng.choice(u, len(u), replace=True)
    idx = np.concatenate([np.where(ufs == p)[0] for p in pick])
    Xb = X3.iloc[idx]
    keep = Xb.std() > 0; keep["const"] = True
    Xb = Xb.loc[:, keep]
    if not all(c in Xb for c in ["regiao_modelo_Nordeste", "regiao_modelo_Sul", "regiao_modelo_Norte/Centro-Oeste"]): return None
    f = fit_interval(Xb, lo[idx], hi[idx], p0=None, hessian=False)
    beta = pd.Series(0.0, index=cols); beta[Xb.columns] = f["beta"]
    return decompose(beta.to_numpy(), X3.iloc[idx].to_numpy(), reg[idx])

B = int(sys.argv[1]) if len(sys.argv) > 1 else 999
reps = [r for r in Parallel(n_jobs=2)(delayed(boot)(1000 + i) for i in range(B)) if r is not None]
print("valid reps", len(reps))
keys = list(point.keys())
rows = []
for k in keys:
    dist = np.array([r[k] for r in reps if k in r]); dist = dist[np.isfinite(dist)]
    rows.append({"region": k[0], "quantity": k[1], "estimate": point[k], "se_boot": dist.std(ddof=1), "n_reps": len(dist),
                 "lo95": np.percentile(dist, 2.5), "hi95": np.percentile(dist, 97.5)})
res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print(res.round(4).to_string())
res.to_csv("resultados/tabelas/revisao_decomp.csv", index=False)
