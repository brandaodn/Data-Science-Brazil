"""Sensibilidade à seleção em não observáveis (Oster, 2019) para a interação Nordeste x Remoto.

Oster usa R² de MQO, então a análise usa o log do ponto médio da faixa salarial
(faixa inferior: R$ 500; faixa superior aberta: 1,25 x R$ 40.001). Compara o modelo
sem controles individuais com o modelo completo e calcula:
  - delta: quanto a seleção em não observáveis teria de ser, relativa à seleção em
    observáveis, para zerar o coeficiente;
  - beta*: coeficiente ajustado supondo delta = 1.
Rmax = min(1, 1,3 x R² do modelo completo), como recomendado por Oster.
"""
import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "revisao")
exec(open("revisao/carregar_notebook.py").read())
import statsmodels.api as sm

d3, X3 = _dados_salario(df)
lo, hi = d3.salario_lo.to_numpy(), d3.salario_hi.to_numpy()
mid = np.where(np.isinf(hi), 1.25 * lo, np.where(lo <= 0, 500, (lo + hi) / 2))
y = np.log(mid)
ufs = df.loc[d3.index, "uf"].astype(object).fillna("NA_" + df.loc[d3.index, "regiao"].astype(str))

ctrl_cols = [c for c in X3 if any(c.startswith(v) for v in CONTROLES)]
X_full = X3
X_short = X3.drop(columns=ctrl_cols)
target = "regiao_modelo_Nordeste:modalidade_Remoto"

def ols(X):
    m = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(ufs)[0]})
    return m.params[target], m.bse[target], m.rsquared

b0, s0, r0 = ols(X_short)
b1, s1, r1 = ols(X_full)
rows = []
for mult in [1.3, 1.5, 2.0]:
    rmax = min(1.0, mult * r1)
    delta = b1 * (r1 - r0) / ((b0 - b1) * (rmax - r1)) if b0 != b1 else np.inf
    bstar = b1 - 1.0 * (b0 - b1) * (rmax - r1) / (r1 - r0)
    rows.append({"Rmax_mult": mult, "Rmax": rmax, "delta_for_beta0": delta, "beta_star_delta1": bstar})
print(f"Sem controles: beta={b0:.4f} (EP {s0:.4f}), R2={r0:.3f}")
print(f"Com controles: beta={b1:.4f} (EP {s1:.4f}), R2={r1:.3f}")
res = pd.DataFrame(rows); print(res.round(4).to_string())
out = pd.DataFrame([{"modelo": "sem controles", "beta": b0, "se_cl": s0, "R2": r0},
                    {"modelo": "com controles", "beta": b1, "se_cl": s1, "R2": r1}])
out.to_csv("resultados/tabelas/revisao_oster_modelos.csv", index=False)
res.to_csv("resultados/tabelas/revisao_oster.csv", index=False)
# same check for the Northeast on-site gap
t2 = "regiao_modelo_Nordeste"
m0 = sm.OLS(y, X_short).fit(); m1 = sm.OLS(y, X_full).fit()
print(f"Nordeste (presencial): sem controles {m0.params[t2]:.4f}, com controles {m1.params[t2]:.4f}")
