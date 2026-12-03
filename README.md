# CAT 168 — Interfaceamento de Sistemas, Smart Sensors e Sensores Virtuais

**Disciplina:** CAT 168 – Interfaceamento de Sistemas  
**Autor:** Vinicius Henrique do Carmo Oliveira (Matrícula: `22.1.1037`)  
**Curso / Instituição:** Engenharia de Controle e Automação — Universidade Federal de Ouro Preto (UFOP)  
**E-mail Acadêmico:** `vinicius.carmo@aluno.ufop.edu.br`  
**Semestre Letivo:** 2º Semestre de 2026  

---

## Visão Geral

Este repositório reúne a implementação computacional, análise metrológica, artigos científicos (*surveys* no padrão IEEE) e aplicação web desenvolvidos para a disciplina **CAT 168 – Interfaceamento de Sistemas** (UFOP). O projeto integra a teoria de **Smart Sensors (IEEE 1451)** e **Sensores Virtuais (*Soft Sensors*)** com modelagem prática por Redes Neurais Artificiais Perceptron Multicamadas (**PMC / MLP**) aplicadas a sensores ópticos (LDRs), motores de combustão interna, transformadores de potência (óleo isolante) e previsão recursiva de carga elétrica.

---

## Entregáveis Principais

### Relatórios Técnicos e Completos (Modelo Oficial DECAT/CECAU/UFOP)
* **Relatório Completo do Trabalho Individual (Questões 1 a 7):** [RELATORIO_TRABALHO_INDIVIDUAL.md](RELATORIO_TRABALHO_INDIVIDUAL.md) | [RELATORIO_TRABALHO_INDIVIDUAL.docx](RELATORIO_TRABALHO_INDIVIDUAL.docx) | [RELATORIO_TRABALHO_INDIVIDUAL.pdf](RELATORIO_TRABALHO_INDIVIDUAL.pdf)
* **Relatório Técnico dos Exercícios 1 e 2 (LDRs e Motores):** [RELATORIO_TECNICO.pdf](RELATORIO_TECNICO.pdf)

### Artigos Científicos (Padrão IEEE Conference A4 — 2 Colunas)
Cada levantamento analisa criticamente **5 artigos reais (2015–2025)** indexados com DOI, formatados a partir de [`Trabalho Individual/conference-template-a4.docx`](Trabalho%20Individual/conference-template-a4.docx):

* **Questão 3 — Transdutores Inteligentes (IEEE 1451):** [artigo_survey_ieee1451.pdf](Trabalho%20Individual/artigo_survey_ieee1451.pdf) | [artigo_survey_ieee1451.docx](Trabalho%20Individual/artigo_survey_ieee1451.docx)  
  *Artigos analisados:* Kumar et al. (2015), Aguiar et al. (2020), Pinheiro et al. (2022), Spencer et al. (2025) e Chen et al. (2025 — IEEE P1451.9).
* **Questão 4 — Sensores Virtuais (*Soft Sensors*):** [artigo_survey_soft_sensors.pdf](Trabalho%20Individual/artigo_survey_soft_sensors.pdf) | [artigo_survey_soft_sensors.docx](Trabalho%20Individual/artigo_survey_soft_sensors.docx)  
  *Artigos analisados:* Curreri et al. (2021), Sobreira et al. (2023), Sul et al. (2023), Li et al. (2023) e Yan et al. (2024).

### Notebooks Jupyter (Google Colab / GitHub)
* [exercicio_ldrs.ipynb](exercicio_ldrs.ipynb) — Exercício 1 / Questão 5: Sensor Virtual de Posição com LDRs
* [exercicio_motores.ipynb](exercicio_motores.ipynb) — Exercício 2: Soft Sensors de Torque e Emissões NOE em Motores
* [exercicio_trafos.ipynb](exercicio_trafos.ipynb) — Questão 6: Classificação de Pureza de Óleo Mineral com PMC
* [exercicio_carga_eletrica.ipynb](exercicio_carga_eletrica.ipynb) — Questão 7: Previsor Neural de Carga Elétrica (1 a 24 Passos Recursivos)

---

## Resumo dos Resultados Experimentais

### Questão 5 / Exercício 1 — Sensor Virtual de Posição com LDRs (`exercicio_ldrs.py`)
Modelagem da posição vertical de uma esfera metálica (`0.000` a `2.825 pol` / `0.000` a `7.1755 cm`) a partir de duas tensões ópticas $(v_1, v_2)$ sobre **67 amostras** experimentais (`ball_pt.xlsx`), seguindo protocolo **70% treino / 15% validação / 15% teste** e critério de parcimônia via **BIC**.

| Etapa / Conjunto | Arquitetura | Parâmetros ($k$) | RMSE (pol) | RMSE (cm) | $R^2$ | Destaque |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Treino (70% — 46 am.)** | PMC `2-4-1` (`tanh`, L-BFGS) | 17 | `0.01656` | `0.04206` | `0.99955` | 182 épocas até convergência |
| **Validação (15% — 10 am.)** | PMC `2-4-1` (`tanh`, L-BFGS) | 17 | `0.01517` | `0.03853` | `0.99970` | **Mínimo BIC (`-312.19`)** |
| **Teste Cego (15% — 11 am.)** | PMC `2-4-1` (`tanh`, L-BFGS) | 17 | `0.02957` | `0.07511` | `0.99885` | MAE `0.01734 pol`, 100% faixa ±5% |
| **Teste Robusto (1000 am.)** | PMC `2-4-1` + ruído $\sigma=0.015\text{ V}$ | 17 | `0.02060` | `0.05231` | `0.99936` | Conformidade ±5% em 100.0% |

---

### Exercício 2 — Soft Sensors para Motores de Combustão (`exercicio_motores.py`)
Estimação simultânea de **Torque (Nm)** e **Emissões de Óxidos de Nitrogênio — NOE (ppm)** a partir de *Fuel Rate* e *Speed* (`motores.xlsx`, 1199 amostras em protocolo 70/15/15 + banco robusto de 2500 amostras).

| Grandeza | Estratégia | Arquitetura | RMSE Teste | NRMSE (%) | $R^2_{\text{adj}}$ | RMSE Robusto (2500 am.) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Torque (Nm)** | **Conjunta (Multi-Output)** | `2-48-24-2` | **16.93 Nm** | **0.88%** | **0.9990** | **23.12 Nm** |
| **Torque (Nm)** | Separada (Single-Output) | `2-48-24-1` | 17.75 Nm | 0.92% | 0.9989 | 24.05 Nm |
| **NOE (ppm)** | Conjunta (Multi-Output) | `2-48-24-2` | 46.99 ppm | 2.77% | 0.9889 | 51.34 ppm |
| **NOE (ppm)** | **Separada (Single-Output)** | `2-48-24-1` | **38.11 ppm** | **2.24%** | **0.9928** | **42.18 ppm** |

> A estratégia separada reduz o RMSE do NOE em **18,9%** no teste cego ao evitar a interferência dos gradientes dominantes do Torque sobre os pesos compartilhados.

---

### Questão 6 — Classificação de Pureza de Óleo Mineral (`exercicio_trafos.py`)
Classificação binária de amostras de óleo de transformadores (`Trabalho Individual/Transformadores/dadosTrafos.xlsx`: 30 amostras de treino e 10 de teste) com rede PMC **`3-3-1`** ($\tanh$ bipolar, classes $C_1 = -1$ e $C_2 = +1$) em dois treinamentos estocásticos independentes com inicialização em $[0, 1]$.

| Treinamento | Épocas até Parada ($\text{MSE} \le 0.05$) | MSE Final | Acurácia Treino | Classificação Teste Cego (10 am.) | Concordância T1 vs T2 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **T1 (Semente `10`)** | `588 épocas` | `0.049994` | `100.0%` (30/30) | `4 × C1` (1, 7, 9, 10) \| `6 × C2` (2–6, 8) | **100% (10/10)** |
| **T2 (Semente `42`)** | `713 épocas` | `0.049965` | `100.0%` (30/30) | `4 × C1` (1, 7, 9, 10) \| `6 × C2` (2–6, 8) | **100% (10/10)** |

---

### Questão 7 — Previsor Neural de Carga Elétrica 1 a 24 Passos (`exercicio_carga_eletrica.py`)
Previsão horária recursiva de Potência Ativa (**PA em MW**) sobre **936 medições horárias** (`Trabalho Individual/Carga Elétrica/carga_eletrica.xlsx`: 768 h de treino e 168 h / 7 dias completos de teste-cego em janelas recursivas de 24 h).

| Modelo / Arquitetura | Lags de Entrada (`k - lag`) | Neurônios | 1-Passo RMSE | 1-Passo MAPE | 24h Recursivo RMSE | 24h Recursivo MAPE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Persistência Diária** | `24` | — | — | — | `285.18 MW` | `6.92%` |
| Candidato 1 (PMC Mínimo) | `1, 2, 24` | 6 | `77.98 MW` | `2.15%` | `348.95 MW` | `9.81%` |
| Candidato 2 (PMC Mínimo) | `1, 2, 24` | 10 | `75.51 MW` | `2.14%` | `308.05 MW` | `9.35%` |
| **Candidato 3 (PMC Expandido — Campeão)** | **`1, 2, 3, 23, 24, 25`** | **10** | **`49.09 MW`** | **`1.38%`** | **`242.61 MW`** | **`6.57%`** |
| Candidato 4 (PMC Expandido) | `1, 2, 3, 23, 24, 25` | 15 | `45.48 MW` | `1.29%` | `250.49 MW` | `6.69%` |

---

## Galeria de Resultados Visuais

| Sensor Virtual LDR (Q5 / Ex. 1) | Convergência Óleo Mineral (Q6) | Previsão Recursiva 24h Carga (Q7) |
| :---: | :---: | :---: |
| ![Predição vs Real LDR](graficos/ldr_predicao_vs_real.png) | ![Convergência Trafos](graficos/trafos_convergencia.png) | ![Previsão Recursiva 24h](graficos/carga_previsao_24h_recursiva.png) |

---

## Estrutura de Diretórios

```text
interfaceamento/
├── README.md                         # Documentação principal do repositório
├── requirements.txt                  # Dependências Python do projeto
├── .gitignore                        # Exclusão de caches (.pyc, .venv, .DS_Store) e PDFs de terceiros
├── RELATORIO_TRABALHO_INDIVIDUAL.md  # Relatório analítico completo em Markdown (Questões 1 a 7)
├── RELATORIO_TRABALHO_INDIVIDUAL.docx # Relatório formal no padrão ABNT/DECAT/CECAU/UFOP (Word)
├── RELATORIO_TRABALHO_INDIVIDUAL.pdf # Versão oficial ABNT/DECAT/UFOP em PDF (300 DPI)
├── RELATORIO_TECNICO.pdf             # Relatório técnico oficial DECAT/UFOP (LDRs e Motores) em PDF
├── assets/
│   └── ufop/                         # Logos oficiais UFOP e Escola de Minas (DECAT/CECAU)
│
├── exercicio_ldrs.py                 # Q5 / Ex. 1: Sensor Virtual LDR (estudo de parcimônia e teste robusto)
├── exercicio_motores.py              # Ex. 2: Benchmark Multi-Output vs Single-Output para motores
├── exercicio_trafos.py               # Q6: PMC 3-3-1 com Backpropagation e momento para óleo isolante
├── exercicio_carga_eletrica.py       # Q7: Previsor autoregressivo de carga com realimentação 1..24h
│
├── exercicio_ldrs.ipynb              # Notebook Colab/Jupyter — LDRs
├── exercicio_motores.ipynb           # Notebook Colab/Jupyter — Motores
├── exercicio_trafos.ipynb            # Notebook Colab/Jupyter — Transformadores (Óleo Mineral)
├── exercicio_carga_eletrica.ipynb    # Notebook Colab/Jupyter — Carga Elétrica
│
├── gerar_notebooks.py                # Gerador dos notebooks Ex. 1 e Ex. 2
├── gerar_notebooks_trabalho.py       # Gerador dos notebooks Q6 e Q7
├── gerar_artigos_docx.py             # Gerador dos artigos Survey IEEE 1451 e Soft Sensors (.docx)
├── gerar_relatorios_ufop.py          # Gerador oficial ABNT/DECAT/UFOP (.docx e .pdf) dos relatórios
├── gerar_pdfs_trabalho.py            # Orquestrador dos PDFs IEEE (2 colunas) e relatórios UFOP
│
├── ball_pt.xlsx                      # Dados experimentais — LDRs
├── motores.xlsx                      # Dados experimentais — Motores de combustão
├── Trabalho Individual/              # Bases, enunciado PDF, template IEEE e artigos (.docx/.pdf)
│   ├── cat168-TrabalhoIndividual-2sem2026.pdf
│   ├── conference-template-a4.docx
│   ├── artigo_survey_ieee1451.docx / .pdf
│   ├── artigo_survey_soft_sensors.docx / .pdf
│   ├── LDR/ball_pt.xlsx
│   ├── Transformadores/dadosTrafos.xlsx
│   └── Carga Elétrica/carga_eletrica.xlsx
├── graficos/                         # Figuras científicas exportadas em 300 DPI (.png)
├── modelos/                          # Modelos e scalers serializados (.joblib)
└── app/                              # Aplicação Web: Soft Sensors Studio
    ├── server.py                     # Servidor HTTP multi-thread e API REST em Python puro
    └── static/                       # Front-end HTML5 / CSS3 / JS (Plotly.js)
```

---

## Como Instalar e Executar

### 1. Instalar Dependências
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Executar os Scripts dos Exercícios e Questões
```bash
python3 exercicio_ldrs.py
python3 exercicio_motores.py
python3 exercicio_trafos.py
python3 exercicio_carga_eletrica.py
```

### 3. Regenerar Notebooks, Artigos (`.docx`) e Relatórios UFOP (`.docx`/`.pdf`)
```bash
python3 gerar_notebooks.py
python3 gerar_notebooks_trabalho.py
python3 gerar_artigos_docx.py
python3 gerar_relatorios_ufop.py
python3 gerar_pdfs_trabalho.py
```
> *Nota:* `gerar_pdfs_trabalho.py` utiliza o Google Chrome em modo *headless* no macOS para gerar os PDFs A4.

### 4. Executar a Interface Web (*Soft Sensors Studio*)
```bash
python3 app/server.py
```
Acesse no navegador: `http://127.0.0.1:8000`

**Endpoints REST disponíveis em `app/server.py`:**
* `GET /api/status` — *Health-check* e lista de módulos (`ldr`, `motores`, `trafos`, `carga_eletrica`)
* `GET /api/trafos/results` — Resultados dos treinamentos T1/T2 e das 10 amostras de teste (Q6)
* `GET /api/carga/results` — Métricas consolidadas do previsor campeão e baseline de persistência (Q7)
* `POST /api/ldr/train` e `POST /api/ldr/predict` — Retreino e inferência para o Sensor Virtual LDR
* `POST /api/motores/train` e `POST /api/motores/predict` — Retreino e inferência para Torque e NOE
