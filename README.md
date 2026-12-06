# Do remoto ao escritório: transformações territoriais e salariais no mercado brasileiro de dados (2021–2025)

Análise de cinco edições da pesquisa **State of Data Brasil** (2021–2025) sobre a retração do trabalho 100% remoto entre profissionais de dados, suas diferenças territoriais e sua relação com remuneração, modalidade desejada e intenção de saída.

## Dados

As cinco edições (`state_of_data_2021.csv` … `state_of_data_2025.csv`) devem ser colocadas em `data/raw/`; os dados brutos não são versionados neste repositório.

Após a harmonização, o painel contém **20.921 observações e 42 variáveis**. A amostra de análise tem **18.416 observações**, após excluir residentes no exterior e respondentes para os quais a pesquisa não disponibiliza informação sobre modalidade de trabalho.

---

## Metodologia

**Harmonização.** As edições mudam nomes, códigos e categorias das variáveis. Um registro explícito de correspondências entre edições garante comparabilidade longitudinal, com validações que interrompem a execução quando uma variável esperada não é encontrada — alterações na estrutura das bases não entram silenciosamente no pipeline.

**Remuneração.** A pesquisa informa faixas salariais. Em vez do ponto médio ou de uma categoria ordinal, a análise preserva os limites observados: `R$ 8.001 a R$ 12.000` é tratada como o intervalo `[8001, 12000]`, e as faixas extremas como censura à esquerda e à direita. A estimação é por **regressão intervalar por máxima verossimilhança**.

**Modalidade.** Escala Presencial → Híbrido fixo → Híbrido flexível → Remoto. A evolução do remoto é analisada por proporções com intervalos de confiança e testes direcionais, com verificação de monotonicidade antes de qualquer teste de tendência. As diferenças territoriais são estimadas por **logit multinomial** (ano × região, com Norte e Centro-Oeste agrupados nos modelos principais) e erros-padrão por **bootstrap de cluster de UF**.

**Desalinhamento.** Índice ordinal próprio, construído a partir da distância entre a modalidade praticada e a desejada na escala `Presencial (0) → Híbrido fixo (1) → Híbrido flexível (2) → Remoto (3)`.

**Robustez.** Pós-estratificação, sensibilidade das especificações, especificação territorial alternativa, placebo entre anos sem ruptura aparente e detecção de *churn* de categorias — relevante porque algumas categorias surgem apenas em 2025, e mudanças devidas ao instrumento não podem ser lidas como mudanças reais do mercado.

---

## Principais resultados

**1. Ruptura do trabalho remoto em 2025.** A participação evolui de 56,8% (2021) → 45,6% → 46,3% → 45,5% → **40,0% (2025)**. A queda de 2024 para 2025 é de **5,51 p.p.** [IC95%: −7,75; −3,28; *p* = 1,5 × 10⁻⁶]. As transições 2022→2023 e 2023→2024 não apresentam evidência de mudança, funcionando como **placebos internos** da ruptura.

**2. Contexto territorial heterogêneo.** O efeito ajustado de 2024→2025 é de aproximadamente **−6,41 p.p.** A interação ano × região tem **LR = 51,19; gl = 36; *p* = 0,048** — significância limítrofe, com grande número de parâmetros, e por isso interpretada com cautela.

**3. O remoto reduz a penalidade salarial territorial.** Profissionais do Nordeste têm remuneração estimada **17,32% inferior** à do Sudeste; a interação Nordeste × Remoto é de **+14,03%**, ou seja, a diferença territorial é substancialmente menor entre quem trabalha remotamente. Leitura de **convergência salarial associada ao trabalho remoto**, não de causalidade.

**4. Distância crescente entre praticado e desejado.** A proporção cuja modalidade praticada difere da desejada passa de **22,6% para 39,3%**. Em 2025, apenas **1,9%** apontam o presencial como modalidade ideal, contra **20,8%** que o praticam.

**5. Retorno ao presencial e mobilidade profissional.** Entre quem responde à questão, **75,8% (n = 6.101)** afirmam que procurariam outro emprego diante de um retorno ao trabalho 100% presencial.

---

## Estrutura e reprodutibilidade

```text
.
├── data/
│   ├── raw/              
│   ├── df_full.parquet
│   └── df_modalidade.parquet
├── resultados/
│   ├── figuras/
│   └── tabelas/
└── elisafrota.ipynb
```

O notebook segue doze seções: configuração (0), harmonização e pré-processamento (1–3), utilitários estatísticos (4), evolução da modalidade (5), modelagem territorial (6), remuneração (7), desalinhamento (8), intenção de saída (9), robustez (10) e síntese (11).

Requer **Python 3.10+**:

```bash
pip install pandas numpy scipy matplotlib statsmodels joblib pyarrow jupyter
mkdir -p data/raw
jupyter lab elisafrota.ipynb
```

Todas as análises usam `SEED = 42`. O bootstrap territorial está configurado para desenvolvimento; para a versão final dos resultados, aumente o número de réplicas.

---

## Revisão para submissão (dez/2026)

- `revisao/` — análises adicionais pedidas no parecer: erros-padrão clusterizados por UF,
  interação região × modalidade × ano, decomposição com bootstrap por UF, efeitos fixos
  região × ano, logit de intenção de saída entre não presenciais, bootstrap de 999 réplicas
  do logit multinomial e sensibilidade à seleção (Oster, 2019). Ver `revisao/README.md`.
- `resultados/tabelas/revisao_*.csv` — tabelas geradas por esses scripts.
- `artigo/` — manuscrito em inglês no modelo Springer Nature (`sn-article.tex`).
  Compilar com pdflatex → bibtex → pdflatex → pdflatex.
