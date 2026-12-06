import sys, time, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "revisao")
exec(open('revisao/carregar_notebook.py').read())
B = int(sys.argv[1])
d2, X2, y2, ufs2 = _dados_mnl(df)
modelo = _ajustar_mnl(X2, y2)
ame = _ame_ano_por_regiao(modelo, X2, d2)
t0 = time.time()
reps = Parallel(n_jobs=2)(delayed(_boot_uma)(SEED + i, d2, X2, y2, ufs2) for i in range(B))
reps = [r for r in reps if r is not None]
print(f"{len(reps)} valid reps in {time.time()-t0:.0f}s")
rows = []
for reg, val in ame.items():
    dist = np.array([r[reg] for r in reps if reg in r]); dist = dist[np.isfinite(dist)]
    lo_, hi_ = np.percentile(dist, [2.5, 97.5])
    p = 2 * min((dist <= 0).mean(), (dist >= 0).mean())
    rows.append({"scope": reg, "AME_pp": round(val, 2), "lo95": round(lo_, 2), "hi95": round(hi_, 2),
                 "p_boot": round(p, 4), "se_boot": round(dist.std(ddof=1), 2), "n_reps": len(dist)})
tab = pd.DataFrame(rows); print(tab.to_string())
tab.to_csv(f"resultados/tabelas/revisao_mnl_boot_{B}.csv", index=False)
