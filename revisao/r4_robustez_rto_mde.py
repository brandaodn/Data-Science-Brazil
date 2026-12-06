import sys; sys.path.insert(0, "revisao")
exec(open('revisao/carregar_notebook.py').read())
from lib_revisao import *
from lib_revisao import _bounds
from scipy.stats import chi2
# ---- hybrid coefficients (to interpret arrangement composition)
d3, X3 = _dados_salario(df)
ufs = df.loc[d3.index, "uf"].astype(object).fillna("NA_" + df.loc[d3.index, "regiao"].astype(str))
lo, hi = d3.salario_lo.to_numpy(), d3.salario_hi.to_numpy()
fit = fit_interval(X3, lo, hi)
t = coef_table(fit, ufs)
print(t[t.term.str.startswith("modalidade_") & ~t.term.str.contains("ano")].round(4).to_string())
print(pd.crosstab(d3.regiao_modelo, d3.modalidade, normalize="index").round(3))

# ---- Item 4: region x year fixed effects (absorbs region-specific price trends)
X = X3.copy()
for r in [c for c in X if c.startswith("regiao_modelo_") and ":" not in c]:
    for a in [c for c in X if c.startswith("ano_") and ":" not in c]:
        X[f"{r}:{a}"] = X[r] * X[a]
f2 = fit_interval(X, lo, hi)
t2 = coef_table(f2, ufs, ["regiao_modelo_Nordeste:modalidade_Remoto", "regiao_modelo_Sul:modalidade_Remoto",
                          "regiao_modelo_Norte/Centro-Oeste:modalidade_Remoto", "modalidade_Remoto"])
print("\nRegion x year FE model:"); print(t2.round(4).to_string())
t2.to_csv("resultados/tabelas/revisao_regionyearFE.csv", index=False)

# ---- Item 6: RTO logit among non-on-site workers
d = df[df.ano.isin(["2024", "2025"]) & df.rto_sairia.notna()].copy()
cols = ["rto_sairia", "modalidade", "regiao_modelo", "ano"] + CONTROLES
d = d[cols + ["uf", "regiao"]].dropna(subset=cols)
d["uf"] = d.uf.astype(object).fillna("NA_" + d.regiao.astype(str))
print("\nRTO full n:", len(d), "| by arrangement:", d.modalidade.value_counts().to_dict())
print("share would leave by arrangement:", d.groupby("modalidade", observed=True).rto_sairia.mean().round(3).to_dict())
dn = d[d.modalidade != "Presencial"].copy()
Xr = matriz_desenho(dn, ["modalidade", "regiao_modelo", "ano"] + CONTROLES,
                    base={"modalidade": "Híbrido fixo", "regiao_modelo": "Sudeste", "ano": "2024",
                          "nivel_harmonizado": "Pleno", "situacao": "Empregado (CLT)"})
Xr = sm.add_constant(Xr.astype(float), has_constant="add")
y = dn.rto_sairia.astype(int)
m = sm.Logit(y, Xr).fit(disp=0, maxiter=300, cov_type="cluster", cov_kwds={"groups": pd.factorize(dn.uf)[0]})
print("non-on-site n:", len(dn), "base rate:", round(100*y.mean(),1))
rows=[]
for mod in ["Híbrido flexível", "Remoto"]:
    col = f"modalidade_{mod}"
    X0 = Xr.copy()
    for c in [c for c in Xr if c.startswith("modalidade_")]: X0[c] = 0.0
    X1 = X0.copy(); X1[col] = 1.0
    ame = 100*(m.predict(X1).mean() - m.predict(X0).mean())
    # delta-method-free: cluster bootstrap would be costlier; report coef p and AME
    rows.append({"arrangement": mod, "coef": m.params[col], "se_cl": m.bse[col], "p_cl": m.pvalues[col],
                 "odds_ratio": np.exp(m.params[col]), "AME_pp_vs_fixed_hybrid": ame})
rto = pd.DataFrame(rows); print(rto.round(4).to_string())
yr = m.params.get("ano_2025"); print("year 2025 coef", round(yr,4), "p", round(m.pvalues.get("ano_2025"),3))
rto.to_csv("resultados/tabelas/revisao_rto_nononsite.csv", index=False)
# regional AMEs of Remote vs fixed hybrid
for r in REGIOES_MODELO:
    mk = (dn.regiao_modelo == r).to_numpy()
    X0 = Xr[mk].copy()
    for c in [c for c in Xr if c.startswith("modalidade_")]: X0[c] = 0.0
    X1 = X0.copy(); X1["modalidade_Remoto"] = 1.0
    print(r, "AME remote vs fixed hybrid:", round(100*(m.predict(X1).mean()-m.predict(X0).mean()),1), "n", mk.sum())

# ---- Item 7: MDE
for (a,b,n1,n2,p) in [("2022","2023",3618,4647,.46),("2023","2024",4647,4719,.46),("2024","2025",4719,3108,.43)]:
    print(f"MDE {a}->{b}: {100*mde_two_prop(p,n1,n2):.2f} pp")
