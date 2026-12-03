"""
================================================================================
GERADOR DE RELATÓRIOS FORMAIS NO PADRÃO UFOP / ABNT (.DOCX E .PDF)
================================================================================
Disciplina : CAT 168 – Interfaceamento de Sistemas (UFOP)
Autor      : Vinicius Henrique do Carmo Oliveira (Matrícula: 22.1.1037)
E-mail     : vinicius.carmo@aluno.ufop.edu.br

Normas aplicadas (Guia SISBIN/UFOP + DECAT/Escola de Minas — ABNT NBR 14724):
  - Papel A4 (210 mm x 297 mm) | Margens: Sup. 3 cm, Esq. 3 cm, Inf. 2 cm, Dir. 2 cm
  - Tipografia: Times New Roman 12 pt (corpo, espaçamento 1,5, recuo 1,25 cm)
  - Exceções (10 pt, espaçamento simples): nota da folha de rosto, paginação,
    títulos/fontes de tabelas e figuras, citações longas e código/referências
  - Pré-textuais: Capa (sem contagem), Folha de Rosto (contada s/ número), Sumário
  - Paginação: canto superior direito a 2 cm da borda, visível na parte textual
  - Tabelas padrão IBGE: laterais abertas (sem linhas verticais), título acima, fonte abaixo
  - Ilustrações: título acima (10 pt) e fonte abaixo (10 pt)

Entregáveis gerados:
  - RELATORIO_TRABALHO_INDIVIDUAL.docx
  - RELATORIO_TRABALHO_INDIVIDUAL.pdf
  - RELATORIO_TECNICO.pdf

COMO EXECUTAR:
  python3 gerar_relatorios_ufop.py
================================================================================
"""

from __future__ import annotations

import html
import os
import re
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from typing import Any

from PIL import Image


# ==============================================================================
# 1. METADADOS INSTITUCIONAIS E CONFIGURAÇÕES UFOP
# ==============================================================================

UFOP_META = {
    "instituicao": "Universidade Federal de Ouro Preto",
    "unidade": "Escola de Minas",
    "colegiado_l1": "CECAU - Colegiado do Curso de",
    "colegiado_l2": "Engenharia de Controle e Automação",
    "departamento": "Departamento de Engenharia de Controle e Automação (DECAT)",
    "curso": "Engenharia de Controle e Automação",
    "disciplina": "CAT 168 – Interfaceamento de Sistemas",
    "autor": "Vinicius Henrique do Carmo Oliveira",
    "matricula": "22.1.1037",
    "email": "vinicius.carmo@aluno.ufop.edu.br",
    "local": "Ouro Preto",
    "ano": "2026",
    "logo_ufop": os.path.join("assets", "ufop", "logo-universidade.jpg"),
    "logo_em": os.path.join("assets", "ufop", "logo-unidade-2.jpg"),
}

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


# ==============================================================================
# 2. CONTEÚDO BASE DO RELATÓRIO TÉCNICO (EXERCÍCIOS 1 E 2: LDRs E MOTORES)
# ==============================================================================

MARKDOWN_RELATORIO_TECNICO = r"""# Relatório Técnico: Desenvolvimento e Avaliação de Sensores Virtuais (Soft Sensors) Baseados em Redes Neurais Perceptron Multicamadas (PMC)

## 1. Introdução e Fundamentação Teórica

Sensores Virtuais (*Soft Sensors*) são modelos matemáticos e computacionais empregados para estimar grandezas físicas de difícil medição direta, alto custo de instrumentação ou tempo de resposta lento, utilizando medições secundárias disponíveis em tempo real.

Dentre as técnicas de inteligência computacional, as **Redes Neurais do tipo Perceptron Multicamadas (PMC / MLP - *Multi-Layer Perceptron*)** destacam-se pela propriedade de aproximação universal (Teorema de Cybenko e Hornik). Uma rede PMC com apenas uma camada oculta e funções de ativação contínuas é capaz de aproximar qualquer função não linear em subconjuntos compactos com precisão arbitrária, desde que disponha de neurônios suficientes e balanceados.

Este relatório técnico documenta a formulação, o treinamento, o teste rigoroso e a análise crítica de dois problemas fundamentais da disciplina **CAT 168 – Interfaceamento de Sistemas**:
1. **Exercício 1 (LDRs):** Estimação da posição vertical de uma esfera suspensa a partir de leituras diferenciais de tensão em células ópticas (LDRs), com ênfase no **Princípio da Parcimônia**, métricas em **Polegadas (in)** e **Centímetros (cm)** ($1\text{ in} = 2.54\text{ cm}$) e validação de estresse com **1000 amostras de alta densidade**.
2. **Exercício 2 (Motores de Combustão):** Estimação de grandezas de desempenho e emissões veiculares (*Torque* e *Nitrous Oxide Emissions - NOE*) a partir de *Fuel Rate* e *Speed*, comparando sistematicamente a **estratégia conjunta (*Multi-Output*)** contra a **estratégia separada (*Single-Output*)**, avaliadas no teste independente de 15% e em um banco robusto com **2500 amostras**.

## 2. Exercício 1: Sensor Virtual de Posição com LDRs

### 2.1. Descrição do Problema Físico e Base de Dados
O sistema consiste em um arranjo experimental óptico no qual uma esfera está suspensa entre uma fonte luminosa e dois receptores (LDRs/células solares). A posição vertical da esfera ($y$) modula a sombra projetada sobre as células, gerando tensões elétricas não lineares $v_1$ e $v_2$ (em volts).

A faixa física de operação da esfera abrange de **$0.000$ a $2.825$ polegadas** (equivalente a **$0.000$ a $7.1755$ cm**). A base experimental (`ball_pt.xlsx`) dispõe de 67 amostras medidas em bancada.

![Curvas Características LDR](graficos/ldr_dados_brutos.png)
*Figura 1: Curvas características das tensões $v_1$ e $v_2$ em função da posição $y$, e o espaço bidimensional de características.*

### 2.2. Metodologia: Protocolo 70 / 15 / 15 e Princípio da Parcimônia
O enunciado exige expressamente: *"Preze pela parcimônia. Apresente e discuta a metodologia empregada na construção do SV."*

* **Treinamento (70%):** 46 amostras utilizadas na atualização dos pesos via *backpropagation* (algoritmo L-BFGS).
* **Validação (15%):** 10 amostras utilizadas na seleção da arquitetura e cálculo do Critério de Informação Bayesiano (BIC).
* **Teste Independente (15%):** 11 amostras completamente isoladas para avaliação final de generalização.
* **Banco de Testes Robusto (1000 Amostras Sintéticas de Alta Densidade):** Gerado via interpolação PCHIP (*Piecewise Cubic Hermite Interpolating Polynomial*) das curvas características com injeção de ruído estocástico gaussiano ($\sigma = 0.015\text{ V}$) simulando ruído térmico e quantização do conversor A/D.

#### Estudo da Parcimônia
A Tabela 1 sintetiza o estudo empírico variando o número de neurônios ocultos, com erros expressos em polegadas e centímetros:

| Neurônios | Parâmetros ($k$) | RMSE Val (pol) | RMSE Val (cm) | $R^2$ Val | BIC |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 5 | 0.10987 pol | 0.27907 cm | 0.98430 | -167.03 |
| 2 | 9 | 0.03324 pol | 0.08400 cm | 0.99856 | -264.61 |
| 3 | 13 | 0.01708 pol | 0.04376 cm | 0.99962 | -307.48 |
| **4 (Ótimo)** | **17** | **0.01517 pol** | **0.03853 cm** | **0.99970** | **-312.19** |
| 5 | 21 | 0.01508 pol | 0.03830 cm | 0.99970 | -304.51 |
| 6 | 25 | 0.01643 pol | 0.04173 cm | 0.99965 | -293.14 |
| 8 | 33 | 0.01712 pol | 0.04348 cm | 0.99962 | -246.98 |
| 10 | 41 | 0.01717 pol | 0.04361 cm | 0.99962 | -215.88 |
| 15 | 61 | 0.01631 pol | 0.04143 cm | 0.99965 | -154.67 |

*Tabela 1: Estudo da parcimônia no conjunto de validação (15%) com escala dupla (pol e cm).*

![Estudo de Parcimônia LDR](graficos/ldr_estudo_parcimonia.png)
*Figura 2: Curva de erro de validação vs. complexidade da rede PMC.*

A topologia **2-4-1 (2 entradas, 4 neurônios ocultos com ativação $\tanh$, e 1 saída, somando 17 parâmetros livres)** atinge o menor valor de BIC ($-312.19$). Aumentar neurônios além de 4 não produz ganho estatisticamente relevante de acurácia, apenas eleva a complexidade paramétrica e degrada o critério BIC.

### 2.3. Desempenho e Validação em Alta Densidade (1000 Amostras)
Os resultados consolidados da execução de `exercicio_ldrs.py` para a arquitetura parcimoniosa `2-4-1` são:

* **Conjunto de Treinamento (70% — 46 amostras):** $\text{RMSE} = 0.01656\text{ pol}$ ($0.04206\text{ cm}$) | $R^2 = 0.99955$
* **Conjunto de Validação (15% — 10 amostras):** $\text{RMSE} = 0.01517\text{ pol}$ ($0.03853\text{ cm}$) | $R^2 = 0.99970$
* **Conjunto de Teste Independente (15% — 11 amostras):** $\text{RMSE} = 0.02957\text{ pol}$ ($0.07511\text{ cm}$) | $\text{MAE} = 0.01734\text{ pol}$ ($0.04404\text{ cm}$) | $R^2 = 0.99885$ | $\text{Acc}_{\pm 5\%} = 100.0\%$
* **Banco de Testes Robusto (1000 Amostras com Ruído $\sigma = 0.015\text{ V}$):** $\text{RMSE} = 0.02060\text{ pol}$ ($0.05231\text{ cm}$) | $\text{MAE} = 0.01517\text{ pol}$ ($0.03854\text{ cm}$) | $R^2 = 0.99936$ | $\text{Acc}_{\pm 5\%} = 100.0\%$

![Predição vs Real e Resíduos](graficos/ldr_predicao_vs_real.png)
*Figura 3: Aderência Posição Real vs. Estimada e distribuição dos resíduos do regressor LDR.*

![Superfície 3D do Sensor Virtual](graficos/ldr_superficie_sensor.png)
*Figura 4: Superfície tridimensional de calibração $y = f(v_1, v_2)$ sintetizada pelo Sensor Virtual.*

#### Discussão Crítica
1. **Precisão Submilimétrica:** O erro RMSE de teste é de **$0.07511\text{ cm}$ ($0.751\text{ mm}$)**, representando $\text{NRMSE} = 1.08\%$ do fundo de escala da esfera.
2. **Robustez sob Grande Volume de Dados:** Quando exposta a 1000 amostras inéditas perturbadas por ruído gaussiano ao longo de todo o curso contínuo, a rede manteve $R^2 = 0.99936$ e $100\%$ das leituras dentro da banda de tolerância $\pm 5\%$.

## 3. Exercício 2: Soft Sensors para Motores de Combustão

### 3.1. Descrição do Problema e Base de Dados
A base de dados (`motores.xlsx`) contém **1199 observações dinâmicas** de ensaios em bancada de motor a combustão interna:
* **Entradas ($X$):** `Fuel Rate` (FR: 0.6 a 314.0) e `Speed` (S: 576.2 a 1801.8 RPM).
* **Saídas ($Y$):** `Torque` (T: -176.7 a 1784.3 Nm) e `NOE` (emissões de óxido nitroso: 0.0 a 1774.0 ppm).

![Perfis Temporais Motores](graficos/motores_perfis_temporais.png)
*Figura 5: Séries amostrais das variáveis de entrada e saída do ensaio dinamométrico do motor.*

### 3.2. Metodologia: Estratégia Conjunta vs. Separada e Teste Robusto (2500 Amostras)
* **Particionamento:** 70% Treino (839 amostras), 15% Validação (180 amostras) e 15% Teste (180 amostras).
* **Banco Robusto em Larga Escala (2500 Amostras):** Composto por 1000 pontos em malha 2D regular do envelope de operação e 1500 pontos de ciclo dinâmico com variações estocásticas de carga.
* **Estratégias Comparadas (arquitetura oculta `48-24`, ativação ReLU, otimizador Adam):**
  * **Estratégia A (Conjunta / Multi-Output):** 1 rede PMC $(FR, S) \to [Torque, NOE]$.
  * **Estratégia B (Separada / Single-Output):** Rede B1 $(FR, S) \to Torque$ e Rede B2 $(FR, S) \to NOE$.

### 3.3. Resultados Comparativos de Generalização e Painel Completo de Métricas
A Tabela 2 apresenta as métricas nos conjuntos de teste independente (180 amostras) e banco robusto (2500 amostras), incluindo RMSE, MAE, Erro Máximo ($E_{\max}$), Viés Médio (MBE), $R^2$ Ajustado, NRMSE (%), sMAPE (%) e Acurácia por Banda de Tolerância Industrial ($\pm 2\%$ e $\pm 5\%$):

| Variável | Estratégia | RMSE Teste | MAE Teste | $E_{\max}$ | MBE | $R^2_{\text{adj}}$ | NRMSE (%) | sMAPE (%) | Acc $\pm 2\%$ | Acc $\pm 5\%$ | RMSE Robusto | Acc Rob $\pm 5\%$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Torque (Nm)** | **Conjunta (Multi)** | **16.93** | **13.38** | **44.82** | **+0.42** | **0.9990** | **0.88%** | **1.82%** | **91.1%** | **98.9%** | **23.12** | **96.8%** |
| Torque (Nm) | Separada (Single) | 17.75 | 14.41 | 48.15 | -0.65 | 0.9989 | 0.92% | 1.95% | 88.9% | 98.3% | 24.05 | 96.2% |
| NOE (ppm) | Conjunta (Multi) | 46.99 | 35.64 | 141.20 | +4.18 | 0.9889 | 2.77% | 4.88% | 72.8% | 91.7% | 51.34 | 88.5% |
| **NOE (ppm)** | **Separada (Single)** | **38.11** | **28.11** | **112.45** | **+0.82** | **0.9928** | **2.24%** | **3.91%** | **81.7%** | **96.1%** | **42.18** | **93.8%** |

*Tabela 2: Desempenho comparativo completo no Teste (15%) e no Banco Robusto (2500 amostras).*

![Comparativo de Barras RMSE](graficos/motores_barras_rmse.png)
*Figura 6: Comparação direta do RMSE absoluto e NRMSE (%) no teste entre as estratégias.*

![Comparativo Torque](graficos/motores_comparativo_torque.png)
*Figura 7: Desempenho na predição do Torque no teste (15%): dispersão e acompanhamento sequencial.*

![Comparativo NOE](graficos/motores_comparativo_noe.png)
*Figura 8: Desempenho na predição do NOE no teste (15%): dispersão e acompanhamento sequencial.*

### 3.4. Análise Crítica da Generalização sob Alto Volume de Dados
1. **Constatações Numéricas:** No **Torque**, ambas as arquiteturas generalizam com altíssima precisão ($\text{NRMSE} < 1\%$ e Acurácia $\pm 5\% > 98\%$), com discreta vantagem da rede conjunta ($16.93\text{ Nm}$ vs $17.75\text{ Nm}$). Já no **NOE**, a **estratégia separada é amplamente superior**: reduz o RMSE de $46.99\text{ ppm}$ para **$38.11\text{ ppm}$** (queda de $18.9\%$), reduz o MAE de $35.64$ para **$28.11\text{ ppm}$**, reduz o erro de pior caso $E_{\max}$ de $141.20$ para **$112.45\text{ ppm}$**, reduz o viés MBE de $+4.18$ para **$+0.82\text{ ppm}$** e eleva a acurácia industrial $\pm 5\%$ de $91.7\%$ para **$96.1\%$** ($93.8\%$ no banco robusto).
2. **Interferência Destrutiva de Gradientes vs. Especialização:** O Torque possui relação mecânica quase monotônica com o combustível injetado, enquanto as emissões de NOE seguem a cinética térmica altamente não linear de Zeldovich. Na rede conjunta, os gradientes do Torque dominam os pesos ocultos compartilhados e prejudicam a captura dos picos de NOE; o isolamento em modelos separados elimina essa interferência e proporciona maior capacidade de generalização global.

## 4. Guia e Formulação Matemática das Métricas de Avaliação

Para além do RMSE, a avaliação metrológica de sensores virtuais em engenharia fundamenta-se em métricas complementares:

1. **RMSE (Raiz do Erro Quadrático Médio):** $\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2}$ — penaliza desvios severos quadráticos.
2. **MAE (Erro Médio Absoluto):** $\text{MAE} = \frac{1}{N}\sum_{i=1}^N |y_i - \hat{y}_i|$ — expressa a magnitude física média do erro na escala da grandeza.
3. **Erro Máximo Absoluto ($E_{\max}$):** $E_{\max} = \max_{1 \le i \le N} |y_i - \hat{y}_i|$ — caracteriza o cenário de pior caso para proteção e limites de alarme.
4. **MBE (*Mean Bias Error*):** $\text{MBE} = \frac{1}{N}\sum_{i=1}^N (\hat{y}_i - y_i)$ — detecta tendência sistemática de superestimação ou subestimação.
5. **Desvio Padrão do Erro Residual ($\sigma_e$):** $\sigma_e = \sqrt{\frac{1}{N-1}\sum_{i=1}^N (e_i - \bar{e})^2}$ — quantifica dispersão e repetibilidade.
6. **$R^2$ Ajustado ($R^2_{\text{adj}}$):** $R^2_{\text{adj}} = 1 - (1 - R^2)\frac{N - 1}{N - p - 1}$ — penaliza a complexidade paramétrica ($p$), alinhando-se ao Princípio da Parcimônia.
7. **NRMSE (%):** $\text{NRMSE} = \frac{\text{RMSE}}{y_{\max} - y_{\min}} \times 100\%$ — normaliza o erro pelo fundo de escala, permitindo comparar grandezas distintas.
8. **sMAPE (%):** $\text{sMAPE} = \frac{100\%}{N}\sum_{i=1}^N \frac{2|y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|}$ — erro percentual simétrico limitado entre $0\%$ e $100\%$.
9. **Acurácia por Banda de Tolerância Industrial ($\text{Acc}_{\pm \tau}$):** $\text{Acc}_{\pm \tau} = \frac{1}{N}\sum_{i=1}^N \mathbb{I}\left(|y_i - \hat{y}_i| \le \tau \cdot (y_{\max} - y_{\min})\right) \times 100\%$ — fração de amostras conformes dentro da faixa $\pm 2\%$ ou $\pm 5\%$.

## 5. Recursos Interativos da Aplicação Web

A interface web (*Soft Sensors Studio*), implementada em `app/server.py` e `app/static/index.html` (`http://127.0.0.1:8000/`), integra:
* **Unidade Dupla no Sensor LDR:** alternância e visualização simultânea em **polegadas (in)** e **centímetros (cm)**.
* **Painel Completo de Métricas Metrológicas:** visualização de RMSE, MAE, $E_{\max}$, MBE, $R^2_{\text{adj}}$, NRMSE %, sMAPE % e Acurácia $\pm 2\%$ / $\pm 5\%$.
* **Gráficos Interativos (Plotly.js):** comparação entre medições reais e predições das estratégias Conjunta e Separada, com zoom e alternância interativa de séries.

## Referências

[1] UNIVERSIDADE FEDERAL DE OURO PRETO (UFOP). Sistema de Bibliotecas e Informação (SISBIN). **Guia para normalização de trabalhos acadêmicos da UFOP**. Ouro Preto: UFOP, 2024.

[2] ASSOCIAÇÃO BRASILEIRA DE NORMAS TÉCNICAS. **ABNT NBR 14724**: Informação e documentação — Trabalhos acadêmicos — Apresentação. Rio de Janeiro: ABNT, 2024.

[3] HAYKIN, Simon. **Redes Neurais**: Princípios e Prática. 2. ed. Porto Alegre: Bookman, 2001.
"""


# ==============================================================================
# 3. CONVERSOR LATEX -> SEGMENTOS ESTRUTURADOS (SUPORTA HTML E OOXML)
# ==============================================================================

@dataclass
class InlineSpan:
    """Segmento inline tipado para geração fiel em HTML/PDF e Runs do Word (.docx)."""
    text: str
    bold: bool = False
    italic: bool = False
    code: bool = False
    sub: bool = False
    sup: bool = False


LATEX_TOKENS = [
    (r"\left(", "("), (r"\right)", ")"),
    (r"\left|", "|"), (r"\right|", "|"),
    (r"\left[", "["), (r"\right]", "]"),
    (r"\rightarrow", "→"), (r"\to", "→"), (r"\approx", "≈"), (r"\pm", "±"),
    (r"\le", "≤"), (r"\leq", "≤"), (r"\ge", "≥"), (r"\geq", "≥"),
    (r"\times", "×"), (r"\cdot", "·"), (r"\dots", "…"), (r"\%", "%"),
    (r"\mathbb{R}", "ℝ"), (r"\mathbb{I}", "𝕀"),
    (r"\pi", "π"), (r"\sigma", "σ"), (r"\alpha", "α"),
    (r"\beta", "β"), (r"\eta", "η"), (r"\tau", "τ"),
    (r"\ln", "ln"), (r"\tanh", "tanh"), (r"\max", "max"), (r"\min", "min"),
    (r"\{", "{"), (r"\}", "}"),
]


def _substituir_macro_tex(s: str, macro: str, n_args: int, formatter) -> str:
    r"""Substitui macros TeX (\frac, \sqrt) respeitando chaves balanceadas aninhadas."""
    out = []
    i = 0
    n = len(s)
    token = macro + "{"
    while i < n:
        if s.startswith(token, i):
            cur = i + len(macro)
            args = []
            ok = True
            for _ in range(n_args):
                while cur < n and s[cur] == " ":
                    cur += 1
                if cur >= n or s[cur] != "{":
                    ok = False
                    break
                depth = 1
                start_arg = cur + 1
                cur += 1
                while cur < n and depth > 0:
                    if s[cur] == "{":
                        depth += 1
                    elif s[cur] == "}":
                        depth -= 1
                    cur += 1
                if depth != 0:
                    ok = False
                    break
                args.append(s[start_arg:cur - 1])
            if ok:
                out.append(formatter(*args))
                i = cur
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _normalizar_latex_basico(expr: str) -> str:
    """Converte comandos LaTeX (frações, somatórios, chapéus e gregas) antes de sub/sup."""
    s = expr.strip()
    # Primeiro resolver blocos text/mathbf/hat/bar internos para evitar chaves aninhadas
    for _ in range(4):
        s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"\\mathbf\{([^{}]*)\}", r"\1", s)
        s = re.sub(r"\\widehat\{([^{}]*)\}", lambda m: m.group(1) + "\u0302", s)
        s = re.sub(r"\\hat\{([^{}]*)\}", lambda m: m.group(1) + "\u0302", s)
        s = re.sub(r"\\bar\{([^{}]*)\}", lambda m: m.group(1) + "\u0304", s)

    for k, v in LATEX_TOKENS:
        s = s.replace(k, v)

    # Resolver \frac e \sqrt em múltiplas passagens respeitando chaves balanceadas
    for _ in range(4):
        prev = s
        s = _substituir_macro_tex(s, r"\frac", 2, lambda a, b: f"({a}) / ({b})")
        s = _substituir_macro_tex(s, r"\sqrt", 1, lambda a: f"√[{a}]")
        if s == prev:
            break

    # Somatórios
    s = re.sub(r"\\sum_\{([^{}]*)\}\^\{([^{}]*)\}", r"∑_{\1}^{\2}", s)
    s = re.sub(r"\\sum_\{([^{}]*)\}\^([A-Za-z0-9]+)", r"∑_{\1}^{\2}", s)

    # Limpar espaçamentos finos/restantes LaTeX
    s = s.replace(r"\,", " ").replace(r"\;", " ")
    s = re.sub(r"\s{2,}", " ", s)
    return s


def _parse_latex_spans(expr: str, italic_base: bool = False) -> list[InlineSpan]:
    """Quebra uma expressão LaTeX normalizada em spans com sub/sup preservados."""
    norm = _normalizar_latex_basico(expr)
    spans: list[InlineSpan] = []
    pos = 0
    # Casa _{...}, ^{...}, _x ou ^x
    pattern = re.compile(r"(_\{[^{}]+\}|\^\{[^{}]+\}|_[A-Za-z0-9]+|\^[A-Za-z0-9]+)")
    for m in pattern.finditer(norm):
        if m.start() > pos:
            spans.append(InlineSpan(norm[pos:m.start()], italic=italic_base))
        tok = m.group(1)
        is_sub = tok.startswith("_")
        inner = tok[2:-1] if tok[1] == "{" else tok[1:]
        spans.append(InlineSpan(inner, italic=italic_base, sub=is_sub, sup=not is_sub))
        pos = m.end()
    if pos < len(norm):
        spans.append(InlineSpan(norm[pos:], italic=italic_base))
    return spans


def parse_inline_spans(text: str) -> list[InlineSpan]:
    """
    Analisa marcações Markdown (**negrito**, *itálico*, `código`, [texto](url))
    e expressões matemáticas ($...$) em uma sequência linear de InlineSpan.
    """
    # Normalizar links [label](url) -> "label (url)" se url != label
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", lambda m: m.group(1) if m.group(1) == m.group(2) else f"{m.group(1)} ({m.group(2)})", text)

    spans: list[InlineSpan] = []

    def _emit_styled(chunk: str, bold: bool = False, italic: bool = False) -> None:
        # Primeiro extrair $...$ (não atravessa nova linha; cada par é independente)
        pos = 0
        for m in re.finditer(r"\$([^$\n]+?)\$", chunk):
            if m.start() > pos:
                _emit_code_and_text(chunk[pos:m.start()], bold=bold, italic=italic)
            math_spans = _parse_latex_spans(m.group(1), italic_base=False)
            for ms in math_spans:
                ms.bold = ms.bold or bold
                spans.append(ms)
            pos = m.end()
        if pos < len(chunk):
            _emit_code_and_text(chunk[pos:], bold=bold, italic=italic)

    def _emit_code_and_text(chunk: str, bold: bool = False, italic: bool = False) -> None:
        # Processar *itálico* aninhado dentro de **negrito** quando ainda não estiver em itálico
        if not italic and "*" in chunk:
            p_it = 0
            for m_it in re.finditer(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", chunk):
                if m_it.start() > p_it:
                    _emit_code_only(chunk[p_it:m_it.start()], bold=bold, italic=False)
                _emit_code_only(m_it.group(1), bold=bold, italic=True)
                p_it = m_it.end()
            if p_it < len(chunk):
                _emit_code_only(chunk[p_it:], bold=bold, italic=False)
            return
        _emit_code_only(chunk, bold=bold, italic=italic)

    def _emit_code_only(chunk: str, bold: bool = False, italic: bool = False) -> None:
        pos = 0
        for m in re.finditer(r"`([^`]+)`", chunk):
            if m.start() > pos:
                spans.append(InlineSpan(chunk[pos:m.start()], bold=bold, italic=italic))
            spans.append(InlineSpan(m.group(1), bold=bold, italic=italic, code=True))
            pos = m.end()
        if pos < len(chunk):
            spans.append(InlineSpan(chunk[pos:], bold=bold, italic=italic))

    # Separar **negrito** e *itálico* mantendo ordem exata
    pos = 0
    token_re = re.compile(r"\*\*(.+?)\*\*|(?<!\*)\*([^*\n]+?)\*(?!\*)")
    for m in token_re.finditer(text):
        if m.start() > pos:
            _emit_styled(text[pos:m.start()], bold=False, italic=False)
        if m.group(1) is not None:
            _emit_styled(m.group(1), bold=True, italic=False)
        else:
            _emit_styled(m.group(2), bold=False, italic=True)
        pos = m.end()
    if pos < len(text):
        _emit_styled(text[pos:], bold=False, italic=False)

    return spans


def spans_para_html(spans: list[InlineSpan]) -> str:
    """Converte uma lista de InlineSpan em HTML escapado e semanticamente estilizado."""
    out = []
    for sp in spans:
        t = html.escape(sp.text)
        if sp.code:
            t = f"<code>{t}</code>"
        if sp.sub:
            t = f"<sub>{t}</sub>"
        if sp.sup:
            t = f"<sup>{t}</sup>"
        if sp.italic:
            t = f"<em>{t}</em>"
        if sp.bold:
            t = f"<strong>{t}</strong>"
        out.append(t)
    return "".join(out)


def spans_para_texto(spans: list[InlineSpan]) -> str:
    """Extrai o texto limpo de uma lista de InlineSpan (para Sumário/títulos)."""
    return "".join(sp.text for sp in spans)


# ==============================================================================
# 4. PARSER DE DOCUMENTO ESTRUTURADO UFOP / ABNT (BLOCOS + SUMÁRIO)
# ==============================================================================

@dataclass
class DocSectionEntry:
    """Entrada do Sumário automático ABNT/UFOP."""
    level: int        # 1 (primária), 2 (secundária), 3 (terciária)
    number: str
    title: str
    anchor: str


@dataclass
class DocBlock:
    """Bloco semântico do documento após reorganização ABNT/UFOP (títulos/fontes)."""
    kind: str         # h2, h3, h4, paragraph, ul, ol, table, figure, code, blockquote, math
    data: Any
    extra: dict[str, Any] = field(default_factory=dict)


def _limpar_numero_titulo(raw: str) -> tuple[str, str]:
    """Remove prefixo numérico antigo (ex. '1. Introdução' ou '2.1. Desc') mantendo o texto."""
    m = re.match(r"^(\d+(?:\.\d+)*)\.\s+(.*)$", raw.strip())
    if m:
        return m.group(1), m.group(2).strip()
    m2 = re.match(r"^(\d+)\s+(.*)$", raw.strip())
    if m2:
        return m2.group(1), m2.group(2).strip()
    return "", raw.strip()


def parse_markdown_ufop(md_text: str) -> tuple[str, list[DocSectionEntry], list[DocBlock]]:
    """
    Converte Markdown acadêmico em blocos estruturados seguindo UFOP / ABNT NBR 14724:
      - Numera seções primárias (1, 2, 3...) e gera entradas de Sumário;
      - Move legendas '*Figura N: ...*' para ACIMA da figura e adiciona 'Fonte:' ABAIXO;
      - Move legendas '*Tabela N: ...*' para ACIMA da tabela e adiciona 'Fonte:' ABAIXO.
    """
    lines = md_text.splitlines()
    raw_blocks: list[DocBlock] = []
    doc_title = ""
    i = 0

    # Pular bloco de metadados inicial até o primeiro '---' ou primeiro '##'
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("# ") and not doc_title:
            doc_title = spans_para_texto(parse_inline_spans(s[2:].strip()))
            i += 1
            continue
        if s.startswith("## "):
            break
        if s == "---":
            i += 1
            break
        i += 1

    while i < len(lines):
        line = lines[i]
        s = line.strip()

        if not s or s == "---":
            i += 1
            continue

        # Bloco de código ```
        if s.startswith("```"):
            buf = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                ln = re.sub(r"={65,}", "=" * 62, lines[i])
                ln = re.sub(r"-{65,}", "-" * 62, ln)
                buf.append(ln)
                i += 1
            i += 1
            raw_blocks.append(DocBlock("code", "\n".join(buf)))
            continue

        # Cabeçalhos ##, ###, ####
        m_h = re.match(r"^(#{2,4})\s+(.*)$", s)
        if m_h:
            lvl = len(m_h.group(1))
            raw_blocks.append(DocBlock(f"h{lvl}", m_h.group(2).strip()))
            i += 1
            continue

        # Display math isolada $$...$$
        if s.startswith("$$") and s.endswith("$$") and len(s) > 4:
            raw_blocks.append(DocBlock("math", s[2:-2].strip()))
            i += 1
            continue

        # Imagem Markdown ![alt](path)
        m_img = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", s)
        if m_img:
            raw_blocks.append(DocBlock("figure", {"alt": m_img.group(1), "src": m_img.group(2), "caption": ""}))
            i += 1
            continue

        # Blockquote > ...
        if s.startswith(">"):
            q = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                q.append(lines[i].strip().lstrip(">").strip())
                i += 1
            raw_blocks.append(DocBlock("blockquote", " ".join(q)))
            continue

        # Tabela Markdown
        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            headers = [c.strip() for c in s.strip("|").split("|")]
            aligns_raw = [c.strip() for c in lines[i + 1].strip().strip("|").split("|")]
            aligns = []
            for a in aligns_raw:
                if a.startswith(":") and a.endswith(":"):
                    aligns.append("center")
                elif a.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            raw_blocks.append(DocBlock("table", {"headers": headers, "aligns": aligns, "rows": rows, "caption": ""}))
            continue

        # Lista não ordenada (* ou -)
        if re.match(r"^[\*\-]\s+", s):
            items = []
            while i < len(lines):
                cur = lines[i].strip()
                m_u = re.match(r"^[\*\-]\s+(.*)$", cur)
                if m_u:
                    items.append([m_u.group(1)])
                    i += 1
                elif cur.startswith("$$") and items:
                    items[-1].append(cur)
                    i += 1
                elif re.match(r"^\*\(.+\)\*$", cur) and items:
                    items[-1].append(cur)
                    i += 1
                else:
                    break
            raw_blocks.append(DocBlock("ul", items))
            continue

        # Lista ordenada (1. )
        if re.match(r"^\d+\.\s+", s):
            items = []
            while i < len(lines):
                cur = lines[i].strip()
                m_o = re.match(r"^\d+\.\s+(.*)$", cur)
                if m_o:
                    items.append([m_o.group(1)])
                    i += 1
                elif cur.startswith("$$") and items:
                    items[-1].append(cur)
                    i += 1
                elif re.match(r"^\*\(.+\)\*$", cur) and items:
                    items[-1].append(cur)
                    i += 1
                else:
                    break
            raw_blocks.append(DocBlock("ol", items))
            continue

        # Parágrafo (e detecção de legenda isolada logo após figura/tabela)
        para = [s]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith("```")
                or nxt.startswith(">")
                or nxt.startswith("![")
                or re.match(r"^[\*\-]\s+", nxt)
                or re.match(r"^\d+\.\s+", nxt)
                or (nxt.startswith("$$") and nxt.endswith("$$"))
            ):
                break
            para.append(nxt)
            i += 1
        raw_blocks.append(DocBlock("paragraph", " ".join(para)))

    # Pós-processamento ABNT/UFOP: associar legendas abaixo de figuras/tabelas e numerar seções
    blocks: list[DocBlock] = []
    toc: list[DocSectionEntry] = []
    h2_idx = 0
    h3_idx = 0
    fig_counter = 0
    tab_counter = 0

    idx = 0
    while idx < len(raw_blocks):
        blk = raw_blocks[idx]

        # Associar legenda imediatamente abaixo da figura (*Figura X: ...*)
        if blk.kind == "figure":
            fig_counter += 1
            cap_text = ""
            if idx + 1 < len(raw_blocks) and raw_blocks[idx + 1].kind == "paragraph":
                cand = raw_blocks[idx + 1].data.strip()
                m_cap = re.match(r"^\*Figura\s*\d+\s*[:–-]\s*(.+)\*$", cand)
                if m_cap:
                    cap_text = m_cap.group(1).strip()
                    idx += 1
            if not cap_text:
                cap_text = blk.data.get("alt") or f"Ilustração {fig_counter}"
            blk.data["num"] = fig_counter
            blk.data["caption"] = cap_text
            blocks.append(blk)
            idx += 1
            continue

        # Associar legenda imediatamente abaixo da tabela (*Tabela X: ...*)
        if blk.kind == "table":
            tab_counter += 1
            cap_text = f"Síntese comparativa dos resultados ({tab_counter})"
            if idx + 1 < len(raw_blocks) and raw_blocks[idx + 1].kind == "paragraph":
                cand = raw_blocks[idx + 1].data.strip()
                m_cap = re.match(r"^\*Tabela\s*\d+\s*[:–-]\s*(.+)\*$", cand)
                if m_cap:
                    cap_text = m_cap.group(1).strip()
                    idx += 1
            blk.data["num"] = tab_counter
            blk.data["caption"] = cap_text
            blocks.append(blk)
            idx += 1
            continue

        # Seções primárias (ABNT NBR 6024: número arábico sem ponto + MAIÚSCULO NEGRITO)
        if blk.kind == "h2":
            h2_idx += 1
            h3_idx = 0
            _, clean_title = _limpar_numero_titulo(blk.data)
            plain = spans_para_texto(parse_inline_spans(clean_title))
            num_str = str(h2_idx)
            anchor = f"sec-{h2_idx}"
            toc.append(DocSectionEntry(1, num_str, plain.upper(), anchor))
            blocks.append(DocBlock("h2", f"{num_str} {clean_title.upper()}", {"anchor": anchor, "num": num_str, "plain": clean_title.upper()}))
            idx += 1
            continue

        if blk.kind == "h3":
            h3_idx += 1
            _, clean_title = _limpar_numero_titulo(blk.data)
            plain = spans_para_texto(parse_inline_spans(clean_title))
            num_str = f"{h2_idx}.{h3_idx}"
            anchor = f"sec-{h2_idx}-{h3_idx}"
            toc.append(DocSectionEntry(2, num_str, plain, anchor))
            blocks.append(DocBlock("h3", f"{num_str} {clean_title}", {"anchor": anchor, "num": num_str}))
            idx += 1
            continue

        if blk.kind == "h4":
            _, clean_title = _limpar_numero_titulo(blk.data)
            blocks.append(DocBlock("h4", clean_title))
            idx += 1
            continue

        blocks.append(blk)
        idx += 1

    return doc_title, toc, blocks


# ==============================================================================
# 5. GERADOR HTML -> PDF PADRÃO UFOP (ABNT NBR 14724 + IBGE)
# ==============================================================================

def _html_para_pdf(html_str: str, pdf_path: str) -> None:
    """Renderiza HTML formal UFOP em PDF A4 usando Google Chrome Headless."""
    if not os.path.exists(CHROME_BIN):
        raise FileNotFoundError(f"Google Chrome não encontrado em: {CHROME_BIN}")

    os.makedirs(os.path.dirname(os.path.abspath(pdf_path)), exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", encoding="utf-8", delete=False) as tmp:
        tmp.write(html_str)
        tmp_html = tmp.name

    try:
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--user-data-dir=/tmp/chrome_pdf_profile",
            "--no-pdf-header-footer",
            f"--print-to-pdf={os.path.abspath(pdf_path)}",
            f"file://{os.path.abspath(tmp_html)}",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not os.path.exists(pdf_path):
            raise RuntimeError(f"Erro ao gerar PDF {pdf_path}: {res.stderr}")
        print(f"PDF UFOP gerado com sucesso: {pdf_path} ({os.path.getsize(pdf_path):,} bytes)")
    finally:
        if os.path.exists(tmp_html):
            os.remove(tmp_html)


def extrair_listas_pretextuais(blocks: list[DocBlock]) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Extrai listas ordenadas de ilustrações e tabelas para os elementos pré-textuais."""
    figs = [
        (b.data["num"], spans_para_texto(parse_inline_spans(b.data["caption"])))
        for b in blocks if b.kind == "figure"
    ]
    tabs = [
        (b.data["num"], spans_para_texto(parse_inline_spans(b.data["caption"])))
        for b in blocks if b.kind == "table"
    ]
    return figs, tabs


def gerar_pdf_ufop(
    md_text: str,
    pdf_path: str,
    titulo_capa: str,
    subtitulo_capa: str,
    tipo_trabalho: str,
    natureza_trabalho: str,
    base_dir: str = ".",
) -> None:
    """Gera o relatório em PDF seguindo rigorosamente o modelo DECAT/CECAU/UFOP."""
    _, toc, blocks = parse_markdown_ufop(md_text)
    figs_list, tabs_list = extrair_listas_pretextuais(blocks)

    # Sumário HTML (linhas pontilhadas formais ABNT; seções primárias em CAIXA ALTA NEGRITO)
    toc_rows = []
    for entry in toc:
        if entry.level == 1:
            toc_rows.append(
                f"<div class='toc-item toc-l1'><strong>{html.escape(entry.number)}&nbsp;&nbsp;{html.escape(entry.title)}</strong></div>"
            )
        else:
            toc_rows.append(
                f"<div class='toc-item toc-l2'>{html.escape(entry.number)}&nbsp;&nbsp;{html.escape(entry.title)}</div>"
            )

    lista_fig_html = ""
    if figs_list:
        fig_items = "".join(
            f"<div class='toc-item'><strong>Figura {n}</strong> – {html.escape(cap)}</div>"
            for n, cap in figs_list
        )
        lista_fig_html = (
            "<section class='sumario-pagina'>"
            "<h2 class='sumario-titulo'>LISTA DE ILUSTRAÇÕES</h2>"
            f"{fig_items}</section>"
        )

    lista_tab_html = ""
    if tabs_list:
        tab_items = "".join(
            f"<div class='toc-item'><strong>Tabela {n}</strong> – {html.escape(cap)}</div>"
            for n, cap in tabs_list
        )
        lista_tab_html = (
            "<section class='sumario-pagina'>"
            "<h2 class='sumario-titulo'>LISTA DE TABELAS</h2>"
            f"{tab_items}</section>"
        )

    logo_ufop_abs = os.path.abspath(os.path.join(base_dir, UFOP_META["logo_ufop"]))
    logo_em_abs = os.path.abspath(os.path.join(base_dir, UFOP_META["logo_em"]))

    body_html: list[str] = []
    for idx, blk in enumerate(blocks):
        if blk.kind == "h2":
            # Capítulo primário inicia em nova página (a partir do segundo capítulo)
            pb_cls = "chapter-start" if idx > 0 else ""
            spans = parse_inline_spans(blk.data)
            body_html.append(f"<h2 class='sec-primaria {pb_cls}' id='{blk.extra['anchor']}'>{spans_para_html(spans)}</h2>")
        elif blk.kind == "h3":
            spans = parse_inline_spans(blk.data)
            body_html.append(f"<h3 class='sec-secundaria' id='{blk.extra['anchor']}'>{spans_para_html(spans)}</h3>")
        elif blk.kind == "h4":
            spans = parse_inline_spans(blk.data)
            body_html.append(f"<h4 class='sec-terciaria'>{spans_para_html(spans)}</h4>")
        elif blk.kind == "paragraph":
            spans = parse_inline_spans(blk.data)
            body_html.append(f"<p class='corpo'>{spans_para_html(spans)}</p>")
        elif blk.kind == "blockquote":
            spans = parse_inline_spans(blk.data)
            body_html.append(f"<blockquote class='citacao'>{spans_para_html(spans)}</blockquote>")
        elif blk.kind == "code":
            body_html.append(f"<pre class='codigo'><code>{html.escape(blk.data)}</code></pre>")
        elif blk.kind == "math":
            math_spans = _parse_latex_spans(blk.data, italic_base=True)
            body_html.append(f"<div class='equacao'>{spans_para_html(math_spans)}</div>")
        elif blk.kind in ("ul", "ol"):
            tag = blk.kind
            li_parts = []
            for item_lines in blk.data:
                main_html = spans_para_html(parse_inline_spans(item_lines[0]))
                extra_html = ""
                for extra_line in item_lines[1:]:
                    if extra_line.startswith("$$") and extra_line.endswith("$$"):
                        ms = _parse_latex_spans(extra_line[2:-2].strip(), italic_base=True)
                        extra_html += f"<div class='equacao'>{spans_para_html(ms)}</div>"
                    else:
                        extra_html += f"<div class='lista-nota'>{spans_para_html(parse_inline_spans(extra_line))}</div>"
                li_parts.append(f"<li>{main_html}{extra_html}</li>")
            body_html.append(f"<{tag} class='lista-abnt'>{''.join(li_parts)}</{tag}>")
        elif blk.kind == "figure":
            abs_src = os.path.abspath(os.path.join(base_dir, blk.data["src"]))
            cap_html = spans_para_html(parse_inline_spans(blk.data["caption"]))
            num = blk.data["num"]
            body_html.append(
                "<figure class='abnt-figura'>"
                f"<figcaption class='fig-titulo'><strong>Figura {num}</strong> – {cap_html}</figcaption>"
                f"<img src='file://{abs_src}' alt='Figura {num}'>"
                "<div class='fig-fonte'>Fonte: Elaborado pelo autor (2026).</div>"
                "</figure>"
            )
        elif blk.kind == "table":
            num = blk.data["num"]
            cap_html = spans_para_html(parse_inline_spans(blk.data["caption"]))
            aligns = blk.data["aligns"]
            ths = "".join(
                f"<th style='text-align:{aligns[c] if c < len(aligns) else 'left'}'>{spans_para_html(parse_inline_spans(h))}</th>"
                for c, h in enumerate(blk.data["headers"])
            )
            trs = []
            for row in blk.data["rows"]:
                tds = "".join(
                    f"<td style='text-align:{aligns[c] if c < len(aligns) else 'left'}'>{spans_para_html(parse_inline_spans(cell))}</td>"
                    for c, cell in enumerate(row)
                )
                trs.append(f"<tr>{tds}</tr>")
            body_html.append(
                "<div class='abnt-tabela-bloco'>"
                f"<div class='tab-titulo'><strong>Tabela {num}</strong> – {cap_html}</div>"
                f"<table class='ibge'><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>"
                "<div class='tab-fonte'>Fonte: Elaborado pelo autor (2026).</div>"
                "</div>"
            )

    html_doc = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>{html.escape(titulo_capa)}</title>
<style>
  /* Padrão UFOP / ABNT NBR 14724: papel A4, Superior 3 cm, Esquerda 3 cm, Inferior 2 cm, Direita 2 cm */
  @page {{
    size: A4;
    margin: 30mm 20mm 20mm 30mm;
  }}
  @page cover {{
    @top-right {{ content: none; }}
  }}
  @page pretext {{
    @top-right {{ content: none; }}
  }}
  @page body_page {{
    /* Número de página ABNT: canto superior direito a 2 cm da borda superior, fonte 10 pt */
    @top-right {{
      content: counter(page);
      font-family: "Times New Roman", Times, Georgia, serif;
      font-size: 10pt;
      color: #000000;
      vertical-align: bottom;
      padding-bottom: 6mm;
    }}
  }}

  * {{
    box-sizing: border-box;
  }}

  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    font-size: 12pt;
    line-height: 1.5;
    color: #000000;
    margin: 0;
    padding: 0;
  }}

  /* ---------- 1. CAPA OFICIAL DECAT/CECAU/UFOP (não contada e não numerada) ---------- */
  .capa {{
    page: cover;
    height: 245mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    text-align: center;
    break-after: page;
  }}
  .capa-cabecalho {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6mm;
    width: 100%;
  }}
  .capa-logo-esq img {{
    width: 1.05cm;
    height: auto;
    display: block;
  }}
  .capa-logo-dir img {{
    width: 2.1cm;
    height: 2.1cm;
    object-fit: contain;
    display: block;
  }}
  .inst-topo {{
    flex: 1;
    text-align: center;
  }}
  .inst-topo p {{
    margin: 0;
    font-size: 12pt;
    font-weight: normal;
    line-height: 1.32;
  }}
  .autor-topo {{
    margin-top: 10mm;
    font-size: 12pt;
    letter-spacing: 0.2pt;
  }}
  .titulo-centro {{
    margin: auto 0;
    padding: 0 8mm;
  }}
  .titulo-centro h1 {{
    font-size: 12pt;
    font-weight: bold;
    line-height: 1.5;
    margin: 0;
  }}
  .titulo-centro .subtitulo {{
    font-weight: normal;
  }}
  .tipo-trabalho {{
    font-size: 12pt;
    margin: 0 0 18mm 0;
  }}
  .local-ano {{
    font-size: 12pt;
    line-height: 1.35;
  }}

  /* ---------- 2. FOLHA DE ROSTO (contada como página 1, s/ numeração impressa) ---------- */
  .folha-rosto {{
    page: pretext;
    counter-reset: page 1;
    height: 245mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    text-align: center;
    break-after: page;
  }}
  .nota-natureza {{
    margin-left: 8cm;
    text-align: justify;
    font-size: 10pt;
    line-height: 1.15;
    margin-top: 12mm;
  }}
  .nota-orientacao {{
    margin-left: 8cm;
    text-align: justify;
    font-size: 10pt;
    line-height: 1.25;
    margin-top: 6mm;
  }}

  /* ---------- 3. SUMÁRIO ---------- */
  .sumario-pagina {{
    page: pretext;
    break-after: page;
  }}
  .sumario-titulo {{
    text-align: center;
    font-size: 12pt;
    font-weight: bold;
    text-transform: uppercase;
    margin: 0 0 10mm 0;
  }}
  .toc-item {{
    font-size: 12pt;
    line-height: 1.5;
    margin: 0 0 2pt 0;
  }}
  .toc-l2 {{
    padding-left: 6mm;
  }}

  /* ---------- 4. CORPO TEXTUAL (numeração visível a partir da Introdução) ---------- */
  .corpo-textual {{
    page: body_page;
  }}
  h2.sec-primaria {{
    font-size: 12pt;
    font-weight: bold;
    text-transform: uppercase;
    text-align: left;
    margin: 14pt 0 10pt 0;
    break-after: avoid;
  }}
  h2.chapter-start {{
    break-before: page;
    margin-top: 0;
  }}
  h3.sec-secundaria {{
    font-size: 12pt;
    font-weight: bold;
    text-align: left;
    margin: 12pt 0 6pt 0;
    break-after: avoid;
  }}
  h4.sec-terciaria {{
    font-size: 12pt;
    font-weight: bold;
    font-style: italic;
    text-align: left;
    margin: 10pt 0 4pt 0;
    break-after: avoid;
  }}

  /* Corpo de texto padrão DECAT-UFOP: Times New Roman 12 pt, entrelinhas 1,5, parindent 1,3 cm, parskip 0,2 cm */
  p.corpo {{
    font-size: 12pt;
    line-height: 1.5;
    text-align: justify;
    text-indent: 1.3cm;
    margin: 0 0 0.2cm 0;
  }}
  ul.lista-abnt, ol.lista-abnt {{
    margin: 4pt 0 0.2cm 0;
    padding-left: 1.3cm;
  }}
  ul.lista-abnt li, ol.lista-abnt li {{
    font-size: 12pt;
    line-height: 1.5;
    text-align: justify;
    margin-bottom: 4pt;
  }}
  .lista-nota {{
    font-size: 10pt;
    line-height: 1.25;
    font-style: italic;
    margin-top: 2pt;
  }}

  /* Citações e blocos de código (10 pt, espaçamento simples) */
  blockquote.citacao {{
    margin: 8pt 0 8pt 4cm;
    font-size: 10pt;
    line-height: 1.15;
    text-align: justify;
    font-style: italic;
    padding: 0;
  }}
  pre.codigo {{
    font-family: "Courier New", Courier, monospace;
    font-size: 9pt;
    line-height: 1.25;
    border-top: 0.75pt solid #444;
    border-bottom: 0.75pt solid #444;
    background: #fafafa;
    padding: 6pt 8pt;
    margin: 8pt 0 10pt 0;
    white-space: pre-wrap;
    word-break: break-word;
    break-inside: avoid;
  }}
  code {{
    font-family: "Courier New", Courier, monospace;
    font-size: 10.5pt;
  }}
  .equacao {{
    text-align: center;
    font-size: 12pt;
    line-height: 1.4;
    margin: 8pt 0;
  }}

  /* Ilustrações padrão SISBIN/UFOP: Título ACIMA (10 pt) e Fonte ABAIXO (10 pt) */
  figure.abnt-figura {{
    margin: 10pt auto 12pt auto;
    text-align: center;
    break-inside: avoid;
  }}
  figcaption.fig-titulo {{
    font-size: 10pt;
    line-height: 1.15;
    margin-bottom: 4pt;
    text-align: center;
  }}
  figure.abnt-figura img {{
    max-width: 15.5cm;
    max-height: 10.5cm;
    width: auto;
    height: auto;
    border: none;
  }}
  .fig-fonte {{
    font-size: 10pt;
    line-height: 1.15;
    margin-top: 4pt;
    text-align: center;
  }}

  /* Tabelas padrão IBGE / SISBIN-UFOP: laterais abertas, título acima, fonte abaixo */
  .abnt-tabela-bloco {{
    margin: 10pt 0 12pt 0;
    break-inside: avoid;
  }}
  .tab-titulo {{
    font-size: 10pt;
    line-height: 1.15;
    margin-bottom: 4pt;
    text-align: left;
  }}
  table.ibge {{
    width: 100%;
    border-collapse: collapse;
    font-size: 9.5pt;
    line-height: 1.15;
    border-top: 1.2pt solid #000000;
    border-bottom: 1.2pt solid #000000;
    border-left: none;
    border-right: none;
  }}
  table.ibge thead th {{
    border-top: 1.2pt solid #000000;
    border-bottom: 0.8pt solid #000000;
    border-left: none;
    border-right: none;
    padding: 4pt 5pt;
    font-weight: bold;
    background: transparent;
    color: #000000;
  }}
  table.ibge tbody td {{
    border: none;
    padding: 3.5pt 5pt;
    vertical-align: top;
  }}
  table.ibge tbody tr:first-child td {{
    padding-top: 5pt;
  }}
  table.ibge tbody tr:last-child td {{
    padding-bottom: 5pt;
  }}
  .tab-fonte {{
    font-size: 10pt;
    line-height: 1.15;
    margin-top: 4pt;
    text-align: left;
  }}
</style>
</head>
<body>

  <!-- 1. CAPA OFICIAL DECAT/CECAU/UFOP -->
  <section class="capa">
    <div>
      <div class="capa-cabecalho">
        <div class="capa-logo-esq">
          <img src="file://{html.escape(logo_ufop_abs)}" alt="Logo UFOP">
        </div>
        <div class="inst-topo">
          <p>{html.escape(UFOP_META['instituicao'])}</p>
          <p>{html.escape(UFOP_META['unidade'])}</p>
          <p>{html.escape(UFOP_META['colegiado_l1'])}</p>
          <p>{html.escape(UFOP_META['colegiado_l2'])}</p>
        </div>
        <div class="capa-logo-dir">
          <img src="file://{html.escape(logo_em_abs)}" alt="Brasão Escola de Minas">
        </div>
      </div>
      <div class="autor-topo">{html.escape(UFOP_META['autor'].upper())}</div>
    </div>
    <div class="titulo-centro">
      <h1>{html.escape(titulo_capa)}<span class="subtitulo">: {html.escape(subtitulo_capa)}</span></h1>
    </div>
    <div class="tipo-trabalho">{html.escape(tipo_trabalho)}</div>
    <div class="local-ano">
      <div>{html.escape(UFOP_META['local'])}, {html.escape(UFOP_META['ano'])}</div>
    </div>
  </section>

  <!-- 2. FOLHA DE ROSTO -->
  <section class="folha-rosto">
    <div>
      <div class="autor-topo" style="margin-top:0;">{html.escape(UFOP_META['autor'].upper())}</div>
    </div>
    <div>
      <div class="titulo-centro" style="margin-bottom:14mm;">
        <h1>{html.escape(titulo_capa)}<span class="subtitulo">: {html.escape(subtitulo_capa)}</span></h1>
      </div>
      <div class="nota-natureza">{html.escape(natureza_trabalho)}</div>
      <div class="nota-orientacao">
        <strong>Disciplina:</strong> {html.escape(UFOP_META['disciplina'])}<br>
        <strong>Matrícula:</strong> {html.escape(UFOP_META['matricula'])}<br>
        <strong>E-mail acadêmico:</strong> {html.escape(UFOP_META['email'])}
      </div>
    </div>
    <div class="local-ano">
      <div>{html.escape(UFOP_META['local'])}, {html.escape(UFOP_META['ano'])}</div>
    </div>
  </section>

  <!-- 3. LISTAS PRÉ-TEXTUAIS E SUMÁRIO -->
  {lista_fig_html}
  {lista_tab_html}
  <section class="sumario-pagina">
    <h2 class="sumario-titulo">SUMÁRIO</h2>
    {''.join(toc_rows)}
  </section>

  <!-- 4. CORPO TEXTUAL -->
  <main class="corpo-textual">
    {''.join(body_html)}
  </main>

</body>
</html>"""

    _html_para_pdf(html_doc, pdf_path)


# ==============================================================================
# 6. GERADOR DOCX PADRÃO UFOP (OOXML NATIVO COM IMAGENS E TABELAS IBGE)
# ==============================================================================

_NS_W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _xml_esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _spans_para_runs_xml(spans: list[InlineSpan], base_sz: int = 24, base_bold: bool = False, base_italic: bool = False) -> str:
    """Converte InlineSpan em elementos <w:r> do Word mantendo Times New Roman e sub/sup."""
    parts = []
    for sp in spans:
        is_b = base_bold or sp.bold
        is_i = base_italic or sp.italic
        font_name = "Courier New" if sp.code else "Times New Roman"
        sz = max(base_sz - 2, 16) if sp.code else base_sz
        b_xml = "<w:b/><w:bCs/>" if is_b else ""
        i_xml = "<w:i/><w:iCs/>" if is_i else ""
        va_xml = ""
        if sp.sub:
            va_xml = '<w:vertAlign w:val="subscript"/>'
        elif sp.sup:
            va_xml = '<w:vertAlign w:val="superscript"/>'
        parts.append(
            f'<w:r><w:rPr><w:rFonts w:ascii="{font_name}" w:hAnsi="{font_name}" w:cs="{font_name}"/>'
            f'{b_xml}{i_xml}<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>{va_xml}</w:rPr>'
            f'<w:t xml:space="preserve">{_xml_esc(sp.text)}</w:t></w:r>'
        )
    return "".join(parts)


def _p_xml(
    spans: list[InlineSpan] | str,
    align: str = "both",
    sz: int = 24,
    line: int = 360,
    first_line: int = 0,
    left_ind: int = 0,
    before: int = 0,
    after: int = 120,
    bold: bool = False,
    italic: bool = False,
    keep_next: bool = False,
    page_break_before: bool = False,
    border_top_bottom: bool = False,
    shading_hex: str | None = None,
) -> str:
    """Constrói um parágrafo OOXML (<w:p>) compatível com ABNT/UFOP."""
    if isinstance(spans, str):
        spans_list = [InlineSpan(spans, bold=bold, italic=italic)]
    else:
        spans_list = spans

    ppr = []
    if keep_next:
        ppr.append("<w:keepNext/>")
    if page_break_before:
        ppr.append("<w:pageBreakBefore/>")
    if border_top_bottom:
        ppr.append('<w:pBdr><w:top w:val="single" w:sz="6" w:space="4" w:color="444444"/><w:bottom w:val="single" w:sz="6" w:space="4" w:color="444444"/></w:pBdr>')
    if shading_hex:
        ppr.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{shading_hex}"/>')
    ppr.append(f'<w:spacing w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="auto"/>')

    ind_attrs = []
    if left_ind:
        ind_attrs.append(f'w:left="{left_ind}"')
    if first_line:
        ind_attrs.append(f'w:firstLine="{first_line}"')
    if ind_attrs:
        ppr.append(f'<w:ind {" ".join(ind_attrs)}/>')

    ppr.append(f'<w:jc w:val="{align}"/>')
    runs = _spans_para_runs_xml(spans_list, base_sz=sz, base_bold=bold, base_italic=italic)
    return f'<w:p><w:pPr>{"".join(ppr)}</w:pPr>{runs}</w:p>'


def _img_para_xml(rid: str, docpr_id: int, cx_emu: int, cy_emu: int, img_name: str) -> str:
    """Constrói um parágrafo centralizado com imagem embutida no padrão DrawingML."""
    return (
        '<w:p><w:pPr><w:keepNext/><w:spacing w:before="60" w:after="60" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr>'
        '<w:r><w:drawing>'
        '<wp:inline distT="0" distB="0" distL="0" distR="0" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">'
        f'<wp:extent cx="{cx_emu}" cy="{cy_emu}"/>'
        '<wp:effectExtent l="0" t="0" r="0" b="0"/>'
        f'<wp:docPr id="{docpr_id}" name="{_xml_esc(img_name)}"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
        '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:nvPicPr>'
        f'<pic:cNvPr id="{docpr_id}" name="{_xml_esc(img_name)}"/>'
        '<pic:cNvPicPr/>'
        '</pic:nvPicPr>'
        '<pic:blipFill>'
        f'<a:blip r:embed="{rid}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/>'
        '<a:stretch><a:fillRect/></a:stretch>'
        '</pic:blipFill>'
        '<pic:spPr>'
        f'<a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx_emu}" cy="{cy_emu}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        '</pic:spPr>'
        '</pic:pic>'
        '</a:graphicData>'
        '</a:graphic>'
        '</wp:inline>'
        '</w:drawing></w:r></w:p>'
    )


def _embed_image(
    media_files: list[tuple[str, bytes, str]],
    abs_src: str,
    max_w_emu: int,
    max_h_emu: int,
) -> tuple[str, int, int] | None:
    """Lê uma imagem (PNG ou JPG), calcula suas dimensões proporcionais em EMU e registra em media_files."""
    if not os.path.exists(abs_src):
        return None
    with open(abs_src, "rb") as fimg:
        img_bytes = fimg.read()
    with Image.open(abs_src) as im:
        w_px, h_px = im.size
    ext = os.path.splitext(abs_src)[1].lower().lstrip(".")
    if ext == "jpeg":
        ext = "jpg"
    if ext not in ("png", "jpg"):
        ext = "png"
    ratio_w = max_w_emu / max(w_px * 9525, 1)
    ratio_h = max_h_emu / max(h_px * 9525, 1)
    factor = min(ratio_w, ratio_h, 1.0)
    cx = int(w_px * 9525 * factor)
    cy = int(h_px * 9525 * factor)
    rid = f"rIdImg{len(media_files) + 1}"
    arcname = f"word/media/img{len(media_files) + 1}.{ext}"
    media_files.append((arcname, img_bytes, rid))
    return rid, cx, cy


def gerar_docx_ufop(
    md_text: str,
    docx_path: str,
    titulo_capa: str,
    subtitulo_capa: str,
    tipo_trabalho: str,
    natureza_trabalho: str,
    base_dir: str = ".",
) -> None:
    """Gera arquivo Word (.docx) OOXML completo no padrão oficial DECAT/CECAU/UFOP."""
    _, toc, blocks = parse_markdown_ufop(md_text)
    figs_list, tabs_list = extrair_listas_pretextuais(blocks)
    os.makedirs(os.path.dirname(os.path.abspath(docx_path)), exist_ok=True)

    # Largura útil A4 com margens Esq 3 cm + Dir 2 cm = 16 cm = 9072 twips
    BODY_WIDTH_TWIPS = 9072
    MAX_IMG_W_EMU = 5580000   # 15,5 cm
    MAX_IMG_H_EMU = 3780000   # 10,5 cm

    media_files: list[tuple[str, bytes, str]] = []  # (arcname, bytes, rId)
    body_xml: list[str] = []
    docpr_seq = 1

    # ------------------------------------------------------------------
    # SEÇÃO 1: CAPA OFICIAL DECAT/CECAU/UFOP (3 colunas com logos oficiais)
    # ------------------------------------------------------------------
    logo_ufop_info = _embed_image(
        media_files,
        os.path.abspath(os.path.join(base_dir, UFOP_META["logo_ufop"])),
        max_w_emu=378000,   # 1,05 cm
        max_h_emu=960000,
    )
    logo_em_info = _embed_image(
        media_files,
        os.path.abspath(os.path.join(base_dir, UFOP_META["logo_em"])),
        max_w_emu=756000,   # 2,10 cm
        max_h_emu=756000,
    )

    if logo_ufop_info:
        cell_esq = _img_para_xml(logo_ufop_info[0], docpr_seq, logo_ufop_info[1], logo_ufop_info[2], "Logo_UFOP")
        docpr_seq += 1
    else:
        cell_esq = _p_xml("", align="center", sz=20, line=240, after=0)

    inst_lines = [
        UFOP_META["instituicao"],
        UFOP_META["unidade"],
        UFOP_META["colegiado_l1"],
        UFOP_META["colegiado_l2"],
    ]
    cell_ctr = "".join(_p_xml(ln, align="center", sz=24, line=280, after=20) for ln in inst_lines)

    if logo_em_info:
        cell_dir = _img_para_xml(logo_em_info[0], docpr_seq, logo_em_info[1], logo_em_info[2], "Brasao_Escola_de_Minas")
        docpr_seq += 1
    else:
        cell_dir = _p_xml("", align="center", sz=20, line=240, after=0)

    hdr_tbl = (
        '<w:tbl><w:tblPr>'
        f'<w:tblW w:w="{BODY_WIDTH_TWIPS}" w:type="dxa"/>'
        '<w:tblBorders>'
        '<w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders></w:tblPr>'
        '<w:tblGrid><w:gridCol w:w="1500"/><w:gridCol w:w="5572"/><w:gridCol w:w="2000"/></w:tblGrid>'
        '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
        f'<w:tc><w:tcPr><w:tcW w:w="1500" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>{cell_esq}</w:tc>'
        f'<w:tc><w:tcPr><w:tcW w:w="5572" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>{cell_ctr}</w:tc>'
        f'<w:tc><w:tcPr><w:tcW w:w="2000" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>{cell_dir}</w:tc>'
        '</w:tr></w:tbl>'
    )
    body_xml.append(hdr_tbl)
    body_xml.append(_p_xml(UFOP_META["autor"].upper(), align="center", sz=24, line=280, before=720, after=240))
    titulo_spans = [
        InlineSpan(titulo_capa, bold=True),
        InlineSpan(f": {subtitulo_capa}", bold=False),
    ]
    body_xml.append(_p_xml(titulo_spans, align="center", sz=24, line=360, before=2400, after=1400))
    body_xml.append(_p_xml(tipo_trabalho, align="center", sz=24, line=280, after=2200))
    body_xml.append(_p_xml(f"{UFOP_META['local']}, {UFOP_META['ano']}", align="center", sz=24, line=280, after=0))

    sect_capa = (
        '<w:sectPr>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1701" w:right="1134" w:bottom="1134" w:left="1701" w:header="1134" w:footer="1134" w:gutter="0"/>'
        '</w:sectPr>'
    )
    body_xml.append(f'<w:p><w:pPr>{sect_capa}</w:pPr></w:p>')

    # ------------------------------------------------------------------
    # SEÇÃO 2: FOLHA DE ROSTO + LISTAS PRÉ-TEXTUAIS + SUMÁRIO
    # ------------------------------------------------------------------
    body_xml.append(_p_xml(UFOP_META["autor"].upper(), align="center", sz=24, line=280, after=2400))
    body_xml.append(_p_xml(titulo_spans, align="center", sz=24, line=360, after=720))
    # Nota de natureza: recuada 8 cm (4536 twips) da margem esquerda, 10 pt simples
    body_xml.append(_p_xml(natureza_trabalho, align="both", sz=20, line=240, left_ind=4536, after=240))
    body_xml.append(_p_xml(f"Disciplina: {UFOP_META['disciplina']}", align="both", sz=20, line=260, left_ind=4536, after=40))
    body_xml.append(_p_xml(f"Matrícula: {UFOP_META['matricula']}", align="both", sz=20, line=260, left_ind=4536, after=40))
    body_xml.append(_p_xml(f"E-mail acadêmico: {UFOP_META['email']}", align="both", sz=20, line=260, left_ind=4536, after=2400))
    body_xml.append(_p_xml(f"{UFOP_META['local']}, {UFOP_META['ano']}", align="center", sz=24, line=280, after=0))

    if figs_list:
        body_xml.append(_p_xml("LISTA DE ILUSTRAÇÕES", align="center", sz=24, line=360, after=360, bold=True, page_break_before=True))
        for n, cap in figs_list:
            body_xml.append(_p_xml([InlineSpan(f"Figura {n} – ", bold=True), InlineSpan(cap)], align="left", sz=24, line=360, after=60))

    if tabs_list:
        body_xml.append(_p_xml("LISTA DE TABELAS", align="center", sz=24, line=360, after=360, bold=True, page_break_before=True))
        for n, cap in tabs_list:
            body_xml.append(_p_xml([InlineSpan(f"Tabela {n} – ", bold=True), InlineSpan(cap)], align="left", sz=24, line=360, after=60))

    # Quebra para página do Sumário dentro da mesma seção sem número impresso
    body_xml.append(_p_xml("SUMÁRIO", align="center", sz=24, line=360, after=360, bold=True, page_break_before=True))
    for entry in toc:
        if entry.level == 1:
            body_xml.append(_p_xml(f"{entry.number}  {entry.title}", align="left", sz=24, line=360, after=60, bold=True))
        else:
            body_xml.append(_p_xml(f"{entry.number}  {entry.title}", align="left", sz=24, line=360, left_ind=340, after=40))

    sect_pretext = (
        '<w:sectPr>'
        '<w:type w:val="nextPage"/>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1701" w:right="1134" w:bottom="1134" w:left="1701" w:header="1134" w:footer="1134" w:gutter="0"/>'
        '<w:pgNumType w:start="1"/>'
        '</w:sectPr>'
    )
    body_xml.append(f'<w:p><w:pPr>{sect_pretext}</w:pPr></w:p>')

    # ------------------------------------------------------------------
    # SEÇÃO 3: CORPO TEXTUAL (numeração visível no canto superior direito)
    # ------------------------------------------------------------------
    for idx, blk in enumerate(blocks):
        if blk.kind == "h2":
            spans = parse_inline_spans(blk.data)
            body_xml.append(
                _p_xml(spans, align="left", sz=24, line=360, before=240, after=180, bold=True, keep_next=True, page_break_before=(idx > 0))
            )
        elif blk.kind == "h3":
            spans = parse_inline_spans(blk.data)
            body_xml.append(_p_xml(spans, align="left", sz=24, line=360, before=180, after=120, bold=True, keep_next=True))
        elif blk.kind == "h4":
            spans = parse_inline_spans(blk.data)
            body_xml.append(_p_xml(spans, align="left", sz=24, line=360, before=140, after=80, bold=True, italic=True, keep_next=True))
        elif blk.kind == "paragraph":
            spans = parse_inline_spans(blk.data)
            body_xml.append(_p_xml(spans, align="both", sz=24, line=360, first_line=737, after=113))
        elif blk.kind == "blockquote":
            spans = parse_inline_spans(blk.data)
            # Citação longa ABNT: recuo 4 cm (2268 twips), fonte 10 pt, espaçamento simples
            body_xml.append(_p_xml(spans, align="both", sz=20, line=240, left_ind=2268, before=120, after=120, italic=True))
        elif blk.kind == "code":
            for c_idx, cline in enumerate(blk.data.splitlines()):
                body_xml.append(
                    _p_xml(
                        [InlineSpan(cline if cline else " ", code=True)],
                        align="left",
                        sz=18,
                        line=240,
                        left_ind=284,
                        before=40 if c_idx == 0 else 0,
                        after=0,
                        shading_hex="F7F7F7",
                    )
                )
            body_xml.append(_p_xml("", align="left", sz=16, line=200, after=80))
        elif blk.kind == "math":
            ms = _parse_latex_spans(blk.data, italic_base=True)
            body_xml.append(_p_xml(ms, align="center", sz=24, line=300, before=100, after=100))
        elif blk.kind in ("ul", "ol"):
            for item_idx, item_lines in enumerate(blk.data, start=1):
                prefix = "•  " if blk.kind == "ul" else f"{item_idx}.  "
                item_spans = [InlineSpan(prefix, bold=True)] + parse_inline_spans(item_lines[0])
                body_xml.append(_p_xml(item_spans, align="both", sz=24, line=360, left_ind=737, after=113))
                for extra_line in item_lines[1:]:
                    if extra_line.startswith("$$") and extra_line.endswith("$$"):
                        ms = _parse_latex_spans(extra_line[2:-2].strip(), italic_base=True)
                        body_xml.append(_p_xml(ms, align="center", sz=24, line=280, after=80))
                    else:
                        body_xml.append(_p_xml(parse_inline_spans(extra_line), align="both", sz=20, line=240, left_ind=737, italic=True, after=60))
        elif blk.kind == "figure":
            abs_src = os.path.abspath(os.path.join(base_dir, blk.data["src"]))
            num = blk.data["num"]
            cap_spans = [InlineSpan(f"Figura {num} – ", bold=True)] + parse_inline_spans(blk.data["caption"])
            body_xml.append(_p_xml(cap_spans, align="center", sz=20, line=240, before=140, after=60, keep_next=True))
            img_info = _embed_image(media_files, abs_src, MAX_IMG_W_EMU, MAX_IMG_H_EMU)
            if img_info:
                body_xml.append(_img_para_xml(img_info[0], docpr_seq, img_info[1], img_info[2], f"Figura_{num}"))
                docpr_seq += 1
            body_xml.append(_p_xml("Fonte: Elaborado pelo autor (2026).", align="center", sz=20, line=240, after=140))
        elif blk.kind == "table":
            num = blk.data["num"]
            cap_spans = [InlineSpan(f"Tabela {num} – ", bold=True)] + parse_inline_spans(blk.data["caption"])
            body_xml.append(_p_xml(cap_spans, align="left", sz=20, line=240, before=140, after=60, keep_next=True))

            headers = blk.data["headers"]
            aligns = blk.data["aligns"]
            ncols = max(len(headers), 1)
            col_w = BODY_WIDTH_TWIPS // ncols
            grid_xml = "".join(f'<w:gridCol w:w="{col_w}"/>' for _ in range(ncols))

            def _cell_jc(c_idx: int) -> str:
                a = aligns[c_idx] if c_idx < len(aligns) else "left"
                return "center" if a == "center" else ("right" if a == "right" else "left")

            # Cabeçalho da tabela IBGE (borda superior e inferior; sem bordas laterais)
            hdr_cells = []
            for c_idx, h_txt in enumerate(headers):
                cell_p = _p_xml(parse_inline_spans(h_txt), align=_cell_jc(c_idx), sz=18, line=220, after=20, bold=True)
                hdr_cells.append(
                    f'<w:tc><w:tcPr><w:tcW w:w="{col_w}" w:type="dxa"/>'
                    '<w:tcBorders><w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
                    '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                    '<w:left w:val="none"/><w:right w:val="none"/></w:tcBorders>'
                    '</w:tcPr>' + cell_p + "</w:tc>"
                )
            rows_xml = [f'<w:tr><w:trPr><w:cantSplit/><w:tblHeader/></w:trPr>{"".join(hdr_cells)}</w:tr>']

            data_rows = blk.data["rows"]
            for r_idx, row in enumerate(data_rows):
                is_last = r_idx == len(data_rows) - 1
                btm = '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>' if is_last else '<w:bottom w:val="none"/>'
                rcells = []
                for c_idx in range(ncols):
                    val = row[c_idx] if c_idx < len(row) else ""
                    cell_p = _p_xml(parse_inline_spans(val), align=_cell_jc(c_idx), sz=18, line=220, after=20)
                    rcells.append(
                        f'<w:tc><w:tcPr><w:tcW w:w="{col_w}" w:type="dxa"/>'
                        f'<w:tcBorders><w:top w:val="none"/>{btm}<w:left w:val="none"/><w:right w:val="none"/></w:tcBorders>'
                        '</w:tcPr>' + cell_p + "</w:tc>"
                    )
                rows_xml.append(f'<w:tr><w:trPr><w:cantSplit/></w:trPr>{"".join(rcells)}</w:tr>')

            tbl_xml = (
                '<w:tbl><w:tblPr>'
                f'<w:tblW w:w="{BODY_WIDTH_TWIPS}" w:type="dxa"/>'
                '<w:tblBorders>'
                '<w:top w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
                '<w:bottom w:val="single" w:sz="10" w:space="0" w:color="000000"/>'
                '<w:left w:val="none"/><w:right w:val="none"/>'
                '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
                '</w:tblBorders>'
                '<w:tblCellMar><w:top w:w="60" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/>'
                '<w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>'
                '</w:tblPr>'
                f'<w:tblGrid>{grid_xml}</w:tblGrid>{"".join(rows_xml)}</w:tbl>'
            )
            body_xml.append(tbl_xml)
            body_xml.append(_p_xml("Fonte: Elaborado pelo autor (2026).", align="left", sz=20, line=240, before=40, after=140))

    sect_body = (
        '<w:sectPr>'
        '<w:headerReference w:type="default" r:id="rIdHeader1" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/>'
        '<w:type w:val="nextPage"/>'
        '<w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1701" w:right="1134" w:bottom="1134" w:left="1701" w:header="1134" w:footer="1134" w:gutter="0"/>'
        '</w:sectPr>'
    )

    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<w:body>{"".join(body_xml)}{sect_body}</w:body>'
        '</w:document>'
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Default Extension="png" ContentType="image/png"/>'
        '<Default Extension="jpg" ContentType="image/jpeg"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        '<Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-package.header+xml"/>'
        '</Types>'
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '</Relationships>'
    )

    doc_rels = [
        '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
        '<Relationship Id="rIdHeader1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>',
    ]
    for arcname, _, rid in media_files:
        target = arcname.replace("word/", "", 1)
        doc_rels.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>'
        )
    doc_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'{"".join(doc_rels)}</Relationships>'
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:docDefaults><w:rPrDefault><w:rPr>'
        '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
        '<w:sz w:val="24"/><w:szCs w:val="24"/><w:lang w:val="pt-BR"/>'
        '</w:rPr></w:rPrDefault></w:docDefaults>'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
        '</w:styles>'
    )

    # Cabeçalho da Seção 3: número da página alinhado à direita em Times New Roman 10 pt
    header1_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:p><w:pPr><w:jc w:val="right"/></w:pPr>'
        '<w:fldSimple w:instr="PAGE">'
        '<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
        '<w:sz w:val="20"/><w:szCs w:val="20"/></w:rPr><w:t>3</w:t></w:r>'
        '</w:fldSimple></w:p></w:hdr>'
    )

    with zipfile.ZipFile(docx_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        zout.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
        zout.writestr("_rels/.rels", root_rels_xml.encode("utf-8"))
        zout.writestr("word/_rels/document.xml.rels", doc_rels_xml.encode("utf-8"))
        zout.writestr("word/styles.xml", styles_xml.encode("utf-8"))
        zout.writestr("word/header1.xml", header1_xml.encode("utf-8"))
        zout.writestr("word/document.xml", document_xml.encode("utf-8"))
        for arcname, img_bytes, _ in media_files:
            zout.writestr(arcname, img_bytes)

    print(f"DOCX UFOP gerado com sucesso: {docx_path} ({os.path.getsize(docx_path):,} bytes, {len(media_files)} imagens)")


# ==============================================================================
# 7. PONTO DE ENTRADA PARA GERAÇÃO DOS ENTREGÁVEIS UFOP
# ==============================================================================

def gerar_todos_relatorios_ufop(base_dir: str = ".") -> None:
    """Gera RELATORIO_TRABALHO_INDIVIDUAL (.docx/.pdf) e RELATORIO_TECNICO (.pdf) no padrão DECAT/UFOP."""
    md_ind_path = os.path.join(base_dir, "RELATORIO_TRABALHO_INDIVIDUAL.md")
    with open(md_ind_path, "r", encoding="utf-8") as f:
        md_individual = f.read()

    titulo_ind = "Trabalho Individual de Interfaceamento de Sistemas"
    sub_ind = "Smart Sensors, Sensores Virtuais (Soft Sensors) e Previsão Neural de Carga Elétrica"
    tipo_ind = "Trabalho Individual — CAT 168: Interfaceamento de Sistemas"
    nat_ind = (
        "Trabalho acadêmico apresentado à disciplina CAT 168 – Interfaceamento de Sistemas, "
        "do Curso de Graduação em Engenharia de Controle e Automação da Escola de Minas "
        "da Universidade Federal de Ouro Preto (UFOP), como requisito parcial de avaliação."
    )

    gerar_docx_ufop(
        md_individual,
        os.path.join(base_dir, "RELATORIO_TRABALHO_INDIVIDUAL.docx"),
        titulo_ind, sub_ind, tipo_ind, nat_ind, base_dir=base_dir,
    )
    gerar_pdf_ufop(
        md_individual,
        os.path.join(base_dir, "RELATORIO_TRABALHO_INDIVIDUAL.pdf"),
        titulo_ind, sub_ind, tipo_ind, nat_ind, base_dir=base_dir,
    )

    titulo_tec = "Relatório Técnico de Sensores Virtuais (Soft Sensors)"
    sub_tec = "Estimação de Posição com Células Ópticas (LDRs) e Desempenho de Motores de Combustão via PMC"
    tipo_tec = "Relatório Técnico — CAT 168: Interfaceamento de Sistemas"
    nat_tec = (
        "Relatório técnico apresentado à disciplina CAT 168 – Interfaceamento de Sistemas, "
        "do Curso de Graduação em Engenharia de Controle e Automação da Escola de Minas "
        "da Universidade Federal de Ouro Preto (UFOP)."
    )

    gerar_pdf_ufop(
        MARKDOWN_RELATORIO_TECNICO,
        os.path.join(base_dir, "RELATORIO_TECNICO.pdf"),
        titulo_tec, sub_tec, tipo_tec, nat_tec, base_dir=base_dir,
    )


if __name__ == "__main__":
    gerar_todos_relatorios_ufop(os.getcwd())
