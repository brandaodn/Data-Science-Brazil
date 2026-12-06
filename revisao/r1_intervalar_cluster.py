import time, sys
sys.path.insert(0, "revisao")
exec(open('revisao/carregar_notebook.py').read())
from lib_revisao import *
from lib_revisao import _bounds
from scipy.optimize import check_grad

d3, X3 = _dados_salario(df)
ufs = df.loc[d3.index, "uf"].astype(object).fillna("NA_" + df.loc[d3.index, "regiao"].astype(str))
print("missing uf:", ufs.isna().sum())
lo, hi = d3.salario_lo.to_numpy(), d3.salario_hi.to_numpy()
loglo, loghi = _bounds(lo, hi)
Xv = X3.to_numpy()
p_test = np.r_[np.random.default_rng(0).normal(0, .01, Xv.shape[1]), np.log(.4)]
p_test[0] = 8.8
err = check_grad(lambda p: negll_and_grad(p, Xv, loglo, loghi)[0],
                 lambda p: negll_and_grad(p, Xv, loglo, loghi)[1], p_test)
print("grad check err:", err)
t = time.time()
fit = fit_interval(X3, lo, hi)
print("fit time", round(time.time() - t, 1), "loglik", round(fit["loglik"], 2), "conv", fit["converged"])
terms = ["regiao_modelo_Nordeste", "regiao_modelo_Sul", "regiao_modelo_Norte/Centro-Oeste", "modalidade_Remoto",
         "regiao_modelo_Nordeste:modalidade_Remoto", "regiao_modelo_Sul:modalidade_Remoto",
         "regiao_modelo_Norte/Centro-Oeste:modalidade_Remoto"]
tab = coef_table(fit, ufs, terms)
print("clusters:", tab.attrs.get("G"))
print(tab.round(4).to_string())
V, G = cluster_vcov(fit, ufs)
est, se = lincom(fit, V, {"regiao_modelo_Nordeste": 1, "regiao_modelo_Nordeste:modalidade_Remoto": 1})
print("NE gap among remote:", round(100*(np.exp(est)-1),2), "% ; se(log)", round(se,4), "p", 2*(1-norm.cdf(abs(est/se))))
tab.to_csv("resultados/tabelas/revisao_t2_clustered.csv", index=False)
