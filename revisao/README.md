# Análises adicionais da revisão (itens 1, 3, 4, 6 e 7 do parecer)

Rodar a partir da raiz do repositório, depois de executar o notebook até a seção 3
(gera `data/df_modalidade.parquet`). Resultados vão para `resultados/tabelas/revisao_*.csv`.

| Script | O que faz | Tempo aprox. |
|---|---|---|
| `r1_intervalar_cluster.py` | Regressão intervalar com gradiente analítico e EPs clusterizados por UF (Tabela 2) | < 1 min |
| `r2_interacao_tripla.py` | Região × modalidade × ano: o diferencial do Nordeste mudou em 2025? (Tabela 3) | < 1 min |
| `r3_decomposicao.py 999` | Decomposição composição/retorno com bootstrap por UF e decomposição linear detalhada (Tabela 4) | ~7 min |
| `r4_robustez_rto_mde.py` | Efeitos fixos região × ano; logit de saída só entre não presenciais; poder dos testes | < 1 min |
| `r6_oster.py` | Sensibilidade à seleção em não observáveis (Oster, 2019) para a interação Nordeste × Remoto | < 1 min |
| `r5_bootstrap_mnl.py 999` | Bootstrap por UF com 999 réplicas para os efeitos marginais do logit multinomial | ~10 min (2 núcleos) |

```bash
python revisao/r1_intervalar_cluster.py
python revisao/r2_interacao_tripla.py
python revisao/r3_decomposicao.py 999
python revisao/r4_robustez_rto_mde.py
python revisao/r5_bootstrap_mnl.py 999
python revisao/r6_oster.py
```

Observação: `lib_revisao.fit_interval` usa o gradiente analítico da log-verossimilhança.
Ele converge para um ótimo ligeiramente melhor que o da função do notebook (log-verossimilhança
−21.971,5 contra −21.972,0), o que muda os coeficientes na segunda casa decimal
(ex.: Nordeste −17,2% em vez de −17,4%).
