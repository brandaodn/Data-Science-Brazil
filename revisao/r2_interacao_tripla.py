import sys; sys.path.insert(0, "revisao")
exec(open('revisao/carregar_notebook.py').read())
from lib_revisao import *
from lib_revisao import _bounds
d3, X3 = _dados_salario(df)
ufs = df.loc[d3.index, "uf"].astype(object).fillna("NA_" + df.loc[d3.index, "regiao"].astype(str))
print(pd.crosstab([d3.ano, d3.regiao_modelo], d3.modalidade).loc[(slice(None), ["Nordeste","Sudeste"]), :])
lo, hi = d3.salario_lo.to_numpy(), d3.salario_hi.to_numpy()

# (a) Pooled model: add region x year and region x Remote x year (all years, base 2024)
X = X3.copy()
regs = [c for c in X if c.startswith("regiao_modelo_") and ":" not in c]
anos = [c for c in X if c.startswith("ano_") and ":" not in c]
for r in regs:
    for a in anos:
        X[f"{r}:{a}"] = X[r] * X[a]
        X[f"{r}:modalidade_Remoto:{a}"] = X[r] * X["modalidade_Remoto"] * X[a]
fit = fit_interval(X, lo, hi)
V, G = cluster_vcov(fit, ufs)
print("triple model loglik", round(fit["loglik"],2), "conv", fit["converged"], "k", X.shape[1])
# LR test of the added block vs baseline
fit0 = fit_interval(X3, lo, hi, hessian=False)
from scipy.stats import chi2
lr = 2*(fit["loglik"]-fit0["loglik"]); dfree = X.shape[1]-X3.shape[1]
print(f"LR region x year + region x remote x year: {lr:.2f} df={dfree} p={1-chi2.cdf(lr,dfree):.4f}")
# Wald (cluster) test of triple terms only
names = fit["names"]
idx = [i for i,n in enumerate(names) if n.count(":")==2]
b = fit["params"][idx]; Vb = V[np.ix_(idx, idx)]
w = float(b @ np.linalg.solve(Vb, b))
print(f"Cluster Wald, region x remote x year (all regions): {w:.2f} df={len(idx)} p={1-chi2.cdf(w,len(idx)):.4f}")
idxNE = [i for i,n in enumerate(names) if n.count(":")==2 and "Nordeste" in n]
b = fit["params"][idxNE]; Vb = V[np.ix_(idxNE, idxNE)]
w = float(b @ np.linalg.solve(Vb, b))
print(f"Cluster Wald, NE x remote x year: {w:.2f} df={len(idxNE)} p={1-chi2.cdf(w,len(idxNE)):.4f}")

rows = []
NE = "regiao_modelo_Nordeste"
for y in ["2021","2022","2023","2024","2025"]:
    ya = f"ano_{y}"
    w_on = {NE: 1}
    if f"{NE}:{ya}" in names: w_on[f"{NE}:{ya}"] = 1
    w_rem = dict(w_on); w_rem[f"{NE}:modalidade_Remoto"] = 1
    if f"{NE}:modalidade_Remoto:{ya}" in names: w_rem[f"{NE}:modalidade_Remoto:{ya}"] = 1
    w_int = {k:v for k,v in w_rem.items() if "Remoto" in k}
    for lab, ww in [("on-site gap", w_on), ("remote gap", w_rem), ("interaction", w_int)]:
        e, s = lincom(fit, V, ww)
        rows.append({"year": y, "quantity": lab, "log": e, "se_cl": s,
                     "pct": 100*(np.exp(e)-1), "lo95": 100*(np.exp(e-1.96*s)-1), "hi95": 100*(np.exp(e+1.96*s)-1),
                     "p": 2*(1-norm.cdf(abs(e/s)))})
res = pd.DataFrame(rows)
print(res.round(3).to_string())
res.to_csv("resultados/tabelas/revisao_triple_byyear.csv", index=False)

# 2025 vs 2022-2024 average, for remote gap and interaction (pooled-contrast)
def avg_w(q):
    out = {}
    for y,wgt in [("2025",1)]+[(y,-1/3) for y in ["2022","2023","2024"]]:
        ya=f"ano_{y}"
        keys=[f"{NE}:{ya}"] if q=="on" else ([f"{NE}:{ya}", f"{NE}:modalidade_Remoto:{ya}"] if q=="rem" else [f"{NE}:modalidade_Remoto:{ya}"])
        for k in keys:
            if k in names: out[k]=out.get(k,0)+wgt
    return out
for q,lab in [("on","on-site gap"),("rem","remote gap"),("int","interaction")]:
    e,s = lincom(fit, V, avg_w(q))
    print(f"2025 minus mean(2022-24), {lab}: {e:+.4f} log pts (se {s:.4f}), p={2*(1-norm.cdf(abs(e/s))):.3f}")
