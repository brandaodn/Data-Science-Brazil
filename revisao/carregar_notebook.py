"""Carrega as funções e constantes do notebook elisafrota.ipynb sem executá-lo inteiro.

Uso (a partir da raiz do repositório): exec(open("revisao/carregar_notebook.py").read())
Requer data/df_modalidade.parquet, gerado pela seção 3 do notebook.
"""
import json as _json
_nb = _json.load(open("elisafrota.ipynb", encoding="utf-8"))
_CELULAS = [2, 4, 5, 7, 13, 28, 32, 42]   # config, registry, pré-processamento, utilitários, MNL, intervalar, RTO
import matplotlib; matplotlib.use("Agg")
display = print
for _i in _CELULAS:
    exec("".join(_nb["cells"][_i]["source"]))
ANOS = YEARS
MODALIDADES = MODALIDADE_ORDEM
AGRUPAMENTO_REGIAO = {"Norte": "Norte/Centro-Oeste", "Centro-Oeste": "Norte/Centro-Oeste"}
REGIOES_MODELO = ["Sudeste", "Sul", "Nordeste", "Norte/Centro-Oeste"]
CONTROLES = ["nivel_harmonizado", "cargo", "setor", "numero_funcionarios",
             "nivel_ensino", "situacao", "tempo_area_dados_anos", "idade"]
df = pd.read_parquet("data/df_modalidade.parquet")
