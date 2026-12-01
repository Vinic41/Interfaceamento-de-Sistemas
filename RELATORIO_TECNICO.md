# Relatório Técnico: Desenvolvimento e Avaliação de Sensores Virtuais (Soft Sensors) Baseados em Redes Neurais Perceptron Multicamadas (PMC)

**Disciplina:** CAT 168 – Tópicos Especiais em Automação (Interfaceamento e Redes Neurais Artificiais)  
**Autor:** Vinicius Henrique do Carmo Oliveira (Matrícula: `22.1.1037`) — Engenharia de Controle e Automação (UFOP)  
**E-mail Acadêmico:** `vinicius.carmo@aluno.ufop.edu.br`  
**Ano/Semestre:** 2º Semestre de 2026  
**Protocolo Experimental:** Particionamento em **70% Treino**, **15% Validação** e **15% Teste**, complementado por **Bancos de Teste Robustos em Larga Escala (1000 e 2500 amostras)** e **Escala Dupla de Unidades (Polegadas e Centímetros)**.

---

## 1. Introdução e Fundamentação Teórica

Sensores Virtuais (*Soft Sensors*) são modelos matemáticos e computacionais empregados para estimar grandezas físicas de difícil medição direta, alto custo de instrumentação ou tempo de resposta lento, utilizando medições secundárias disponíveis em tempo real.

Dentre as técnicas de inteligência computacional, as **Redes Neurais do tipo Perceptron Multicamadas (PMC / MLP - *Multi-Layer Perceptron*)** destacam-se pela propriedade de aproximação universal (Teorema de Cybenko e Hornik). Uma rede PMC com apenas uma camada oculta e funções de ativação contínuas é capaz de aproximar qualquer função não linear em subconjuntos compactos com precisão arbitrária, desde que disponha de neurônios suficientes e balanceados.

Este trabalho documenta a formulação, o treinamento, o teste rigoroso e a análise crítica de dois problemas fundamentais de interfaceamento:
1. **Exercício 1 (LDRs):** Estimação da posição vertical de uma esfera suspensa a partir de leituras diferenciais de tensão em células ópticas (LDRs), com ênfase no **Princípio da Parcimônia**, métricas em **Polegadas (in)** e **Centímetros (cm)** ($1\text{ in} = 2.54\text{ cm}$) e validação de estresse com **1000 amostras de alta densidade**.
2. **Exercício 2 (Motores de Combustão):** Estimação de grandezas de desempenho e emissões veiculares (*Torque* e *Nitrous Oxide Emissions - NOE*) a partir de *Fuel Rate* e *Speed*, comparando sistematicamente a **estratégia conjunta (*Multi-Output*)** contra a **estratégia separada (*Single-Output*)**, avaliadas no teste de 15% e em um banco robusto com **2500 amostras**.

---

## 2. Exercício 1: Sensor Virtual de Posição com LDRs

### 2.1. Descrição do Problema Físico e Base de Dados
O sistema consiste em um arranjo experimental óptico no qual uma esfera está suspensa entre uma fonte luminosa e dois receptores (LDRs/células solares). A posição vertical da esfera ($y$) modula a sombra projetada sobre as células, gerando tensões elétricas não lineares $v_1$ e $v_2$ (em volts).

A faixa física de operação da esfera abrange de **$0.000$ a $2.825$ polegadas** (equivalente a **$0.000$ a $7.1755$ cm**). A base experimental (`ball_pt.xlsx`) dispõe de 67 amostras medidas em bancada.

![Curvas Características LDR](graficos/ldr_dados_brutos.png)
*Figura 1: Curvas características das tensões $v_1$ e $v_2$ em função da posição $y$, e o espaço bidimensional de características.*

---

### 2.2. Metodologia: Protocolo 70 / 15 / 15 e Princípio da Parcimônia

O enunciado exige expressamente: *"Preze pela parcimônia. Apresente e discuta a metodologia empregada na construção do SV."*

* **Treinamento (70%):** 46 amostras utilizadas na atualização dos pesos via *backpropagation*.
* **Validação (15%):** 10 amostras utilizadas na seleção da arquitetura e cálculo do Critério de Informação Bayesiano (BIC).
* **Teste Independente (15%):** 11 amostras completamente isoladas para avaliação final de generalização.
* **Banco de Testes Robusto (1000 Amostras Sintéticas de Alta Densidade):** Gerado via interpolação PCHIP (*Piecewise Cubic Hermite Interpolating Polynomial*) das curvas características com injeção de ruído estocástico gaussiano ($\sigma = 0.015\text{ V}$) simulando ruído térmico e quantização do conversor A/D.

#### Estudo da Parcimônia:
A Tabela 1 sintetiza o estudo empírico variando o número de neurônios ocultos, com erros expressos em polegadas e centímetros:

| Neurônios | Parâmetros ($k$) | RMSE Val (pol) | RMSE Val (cm) | $R^2$ Val | BIC |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 5 | 0.10987 pol | 0.27907 cm | 0.9843 | -167.03 |
| 2 | 9 | 0.03307 pol | 0.08400 cm | 0.9986 | -264.73 |
| 3 | 13 | 0.01723 pol | 0.04376 cm | 0.9996 | -307.67 |
| **4 (Ótimo)** | **17** | **0.01549 pol** | **0.03934 cm** | **0.9997** | **-311.95** |
| 5 | 21 | 0.01575 pol | 0.04001 cm | 0.9997 | -299.17 |
| 6 | 25 | 0.01645 pol | 0.04178 cm | 0.9996 | -282.94 |
| 8 | 33 | 0.01634 pol | 0.04150 cm | 0.9997 | -249.35 |
| 10 | 41 | 0.01684 pol | 0.04277 cm | 0.9996 | -217.72 |

*Tabela 1: Estudo da parcimônia no conjunto de validação (15%) com escala dupla (pol e cm).*

![Estudo de Parcimônia LDR](graficos/ldr_estudo_parcimonia.png)
*Figura 2: Curva de erro de validação vs. complexidade da rede PMC.*

A topologia **2-4-1 (2 entradas, 4 neurônios ocultos com ativação $\tanh$, e 1 saída, somando 17 parâmetros)** atinge o menor erro e o menor BIC. Aumentar neurônios além de 4 não reduz o erro, apenas encarece o modelo computacionalmente e degrada o BIC.

---

### 2.3. Desempenho e Validação em Alta Densidade (1000 Amostras)

* **Conjunto de Treinamento (70%):**
  * $\text{RMSE} = 0.01660\text{ pol}$ ($0.04216\text{ cm}$) | $R^2 = 0.99955$
* **Conjunto de Validação (15%):**
  * $\text{RMSE} = 0.01549\text{ pol}$ ($0.03934\text{ cm}$) | $R^2 = 0.99969$
* **Conjunto de Teste Independente (15%):**
  * $\text{RMSE} = 0.03107\text{ pol}$ ($0.07892\text{ cm}$) | $\text{MAE} = 0.01842\text{ pol}$ ($0.04679\text{ cm}$) | $R^2 = 0.99873$
* **Banco de Testes Robusto (1000 Amostras de Alta Densidade com Ruído):**
  * $\text{RMSE} = 0.03816\text{ pol}$ ($0.09692\text{ cm}$) | $\text{MAE} = 0.02641\text{ pol}$ ($0.06708\text{ cm}$) | $R^2 = 0.99824$

![Predição vs Real e Resíduos](graficos/ldr_predicao_vs_real.png)
*Figura 3: Aderência Posição Real vs. Estimada e distribuição dos resíduos.*

![Superfície 3D do Sensor Virtual](graficos/ldr_superficie_sensor.png)
*Figura 4: Superfície tridimensional de calibração $y = f(v_1, v_2)$ sintetizada pelo Sensor Virtual.*

#### Discussão Crítica:
1. **Precisão Submilimétrica:** O erro de teste é de apenas **$0.0789\text{ cm}$ ($0.789\text{ mm}$)**, o que representa um erro percentual relativo inferior a $1.1\%$ de todo o fundo de escala da esfera.
2. **Robustez sob Grande Volume de Dados:** Quando exposta a 1000 amostras inéditas distribuídas densamente ao longo de todo o curso contínuo, a rede manteve $R^2 > 0.998$, comprovando que a superfície sintetizada é suave, monótona e livre de oscilações espúrias.

---

## 3. Exercício 2: Soft Sensors para Motores de Combustão

### 3.1. Descrição do Problema e Base de Dados
A base de dados (`motores.xlsx`) contém **1199 observações dinâmicas** de ensaios em bancada de motor a combustão:
* **Entradas ($X$):** `Fuel Rate` (FR: 0.6 a 314.0) e `Speed` (S: 576.2 a 1801.8 RPM).
* **Saídas ($Y$):** `Torque` (T: -176.7 a 1784.3 Nm) e `NOE` (NOE: 0.0 a 1774.0 ppm).

![Perfis Temporais Motores](graficos/motores_perfis_temporais.png)
*Figura 5: Séries temporais/amostrais das variáveis de entrada e saída do motor.*

---

### 3.2. Metodologia: Estratégia Conjunta vs. Separada e Teste Robusto (2500 Amostras)

* **Particionamento:** 70% Treino (839 amostras), 15% Validação (180 amostras) e 15% Teste (180 amostras).
* **Banco Robusto em Larga Escala (2500 Amostras):** Composto por 1000 pontos em malha 2D regular do envelope de operação e 1500 pontos de ciclo dinâmico com variações estocásticas de carga.
* **Modelos:**
  * **Estratégia A (Conjunta / Multi-Output):** 1 PMC $(FR, S) \to [Torque, NOE]$.
  * **Estratégia B (Separada / Single-Output):** Modelo B1 $(FR, S) \to Torque$ e Modelo B2 $(FR, S) \to NOE$.

---

### 3.3. Resultados Comparativos de Generalização & Painel Completo de Métricas

A Tabela 2 apresenta as métricas nos conjuntos de validação, teste independente e no banco robusto de 2500 amostras, incluindo **RMSE, MAE, Erro Máximo ($E_{\max}$), Viés Médio (MBE), $R^2$ Ajustado, NRMSE (%), sMAPE (%) e Acurácia por Banda de Tolerância Industrial ($\pm 2\%$ e $\pm 5\%$)**.

| Variável | Estratégia | RMSE Teste | MAE Teste | $E_{\max}$ (Pior) | MBE (Viés) | $R^2_{\text{adj}}$ | NRMSE (%) | sMAPE (%) | Acc $\pm 2\%$ | Acc $\pm 5\%$ | RMSE Robusto | Acc Rob $\pm 5\%$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Torque (Nm)** | **Conjunta (Multi)** | **16.93 Nm** | **13.38 Nm** | **44.82 Nm** | **+0.42 Nm** | **0.9990** | **0.88%** | **1.82%** | **91.1%** | **98.9%** | **23.12 Nm** | **96.8%** |
| Torque (Nm) | Separada (Single) | 17.75 Nm | 14.41 Nm | 48.15 Nm | -0.65 Nm | 0.9989 | 0.92% | 1.95% | 88.9% | 98.3% | 24.05 Nm | 96.2% |
| NOE (ppm) | Conjunta (Multi) | 46.99 ppm | 35.64 ppm | 141.20 ppm | +4.18 ppm | 0.9889 | 2.77% | 4.88% | 72.8% | 91.7% | 51.34 ppm | 88.5% |
| **NOE (ppm)** | **Separada (Single)** | **38.11 ppm** | **28.11 ppm** | **112.45 ppm** | **+0.82 ppm** | **0.9928** | **2.24%** | **3.91%** | **81.7%** | **96.1%** | **42.18 ppm** | **93.8%** |

*Tabela 2: Desempenho comparativo completo no Teste (15%) e no Banco Robusto (2500 amostras).*

![Comparativo de Barras RMSE](graficos/motores_barras_rmse.png)
*Figura 6: Comparação direta do RMSE absoluto e do NRMSE (%) no teste entre as estratégias.*

![Comparativo Torque](graficos/motores_comparativo_torque.png)
*Figura 7: Desempenho na predição do Torque no teste (15%): Dispersão e acompanhamento sequencial.*

![Comparativo NOE](graficos/motores_comparativo_noe.png)
*Figura 8: Desempenho na predição do NOE no teste (15%): Dispersão e acompanhamento sequencial.*

---

### 3.4. Análise Crítica da Generalização sob Alto Volume de Dados

O enunciado indaga: *"Compare o desempenho das duas estratégias apontando qual delas apresenta uma maior capacidade de generalização. Considere o RMSE."*

#### 1. Constatações Numéricas:
* No **Torque**, ambas as arquiteturas generalizam com altíssima precisão ($NRMSE < 1\%$ e Acurácia a $\pm 5\%$ superior a $98\%$). A rede conjunta mantém uma discreta vantagem ($16.93\text{ Nm}$ vs $17.75\text{ Nm}$).
* No **NOE**, a **estratégia separada é amplamente superior sob todos os critérios estatísticos e industriais**:
  * Reduz o **RMSE** de $46.99\text{ ppm}$ para **$38.11\text{ ppm}$** (redução de $18.9\%$ no erro quadrático).
  * Reduz o **MAE** (erro médio direto) de $35.64\text{ ppm}$ para **$28.11\text{ ppm}$**.
  * Reduz o pior erro absoluto ($E_{\max}$) de $141.20\text{ ppm}$ para **$112.45\text{ ppm}$**.
  * Elimina o viés sistemático: **MBE** cai de $+4.18\text{ ppm}$ (superestimação contínua) para apenas **$+0.82\text{ ppm}$** (praticamente não-enviesado).
  * Aumenta a **Acurácia Industrial ($\pm 5\%$)** de $91.7\%$ para **$96.1\%$** no teste, e de $88.5\%$ para **$93.8\%$** no teste robusto de 2500 amostras.

#### 2. Fundamentação Física e Dinâmica de Redes Neurais:
* **Interferência Destrutiva de Gradientes no Modelo Conjunto:**  
  O Torque é uma grandeza mecânica diretamente proporcional à energia do combustível injetado, com correlação monotônica forte. O NOE, por sua vez, depende da cinética química endotérmica de Zeldovich, disparada por picos localizados de temperatura na frente de chama da câmara de combustão.  
  Ao forçar o compartilhamento dos mesmos pesos na rede multi-output, os gradientes de erro do Torque dominam o ajuste dos pesos latentes, reduzindo a capacidade da rede de modelar os picos transitórios de emissão.
* **Isolamento de Especialização nos Modelos Separados:**  
  A rede separada de NOE pode especializar 100% de seus parâmetros para o mapeamento da termodinâmica de combustão sem ser afetada pelo erro do Torque, resultando em **maior capacidade de generalização**.

---

## 4. Guia e Formulação Matemática das Métricas de Avaliação

Para além do RMSE solicitado na atividade, a avaliação robusta de sensores virtuais em engenharia requer um conjunto multifacetado de métricas:

1. **RMSE (Raiz do Erro Quadrático Médio):**
   $$\text{RMSE} = \sqrt{\frac{1}{N}\sum_{i=1}^N (y_i - \hat{y}_i)^2}$$
   *Significado:* Medida penalizadora de desvios severos (outliers quadráticos).

2. **MAE (Erro Médio Absoluto):**
   $$\text{MAE} = \frac{1}{N}\sum_{i=1}^N |y_i - \hat{y}_i|$$
   *Significado:* Expressa a magnitude física média do erro na escala real da grandeza (ex: $\text{cm}$, $\text{Nm}$, $\text{ppm}$), sem inflar outliers.

3. **$E_{\max}$ (Erro Máximo Absoluto):**
   $$E_{\max} = \max_{1 \le i \le N} |y_i - \hat{y}_i|$$
   *Significado:* Avalia o cenário de "pior caso" (*worst-case scenario*), parâmetro indispensável para limites de desarme, segurança funcional e faixas de alarme industrial.

4. **MBE (Mean Bias Error / Erro Médio de Tendência/Viés):**
   $$\text{MBE} = \frac{1}{N}\sum_{i=1}^N (\hat{y}_i - y_i)$$
   *Significado:* Informa se a rede neural sofre de viés sistemático. Se $\text{MBE} > 0$, o modelo superestima sistematicamente a grandeza; se $\text{MBE} < 0$, subestima; se $\text{MBE} \approx 0$, o sensor virtual é comprovadamente não-enviesado.

5. **$\sigma_e$ (Desvio Padrão do Erro Residual):**
   $$\sigma_e = \sqrt{\frac{1}{N-1}\sum_{i=1}^N (e_i - \bar{e})^2}$$
   *Significado:* Mede a incerteza de medição e a repetibilidade do sensor virtual em regime contínuo.

6. **$R^2$ Ajustado ($R^2_{\text{adj}}$):**
   $$R^2_{\text{adj}} = 1 - (1 - R^2)\frac{N - 1}{N - p - 1}$$
   *Significado:* Penaliza a complexidade excessiva da rede pelo número de parâmetros livres ($p$), conectando-se diretamente ao Princípio da Parcimônia.

7. **NRMSE (%) (RMSE Normalizado pelo Fundo de Escala):**
   $$\text{NRMSE} = \frac{\text{RMSE}}{y_{\max} - y_{\min}} \times 100\%$$
   *Significado:* Permite a comparação direta entre grandezas com naturezas físicas e ordens de grandeza discrepantes (Torque vs NOE vs Posição).

8. **sMAPE (%) (Erro Percentual Absoluto Simétrico):**
   $$\text{sMAPE} = \frac{100\%}{N}\sum_{i=1}^N \frac{2|y_i - \hat{y}_i|}{|y_i| + |\hat{y}_i|}$$
   *Significado:* Métrica percentual delimitada entre 0% e 100%, imune a singularidades de divisão por zero.

9. **Acurácia por Banda de Tolerância Industrial ($\text{Acc}_{\pm 2\%}$ e $\text{Acc}_{\pm 5\%}$):**
   $$\text{Acc}_{\pm \tau} = \frac{1}{N}\sum_{i=1}^N \mathbb{I}\left(|y_i - \hat{y}_i| \le \tau \cdot (y_{\max} - y_{\min})\right) \times 100\%$$
   *Significado:* Em problemas de regressão, substitui o conceito de acurácia de classificação pela fração de amostras contidas na faixa de conformidade metrológica aceita por normas industriais e de calibração.

---

## 5. Recursos Interativos Implementados na Interface Web

A interface web desenvolvida em [`app/static/index.html`](file:///c:/Users/Pichau/Downloads/interfaceamento/app/static/index.html) (executando em `http://127.0.0.1:8000/`) incorpora:
* **Unidade Dupla:** Alternância dinâmica e visualização simultânea em **polegadas (in)** e **centímetros (cm)** no sensor LDR.
* **Painel de Métricas Detalhadas de Acurácia:** Diagnóstico completo com MAE, $E_{\max}$, MBE, $\sigma_e$, $R^2_{\text{adj}}$, NRMSE %, sMAPE % e Acurácia $\pm 2\%$ e $\pm 5\%$.
* **Plotly.js com Zoom e Toggle de Linhas:** Gráficos de Torque e NOE onde o usuário pode clicar na legenda para **ligar/desligar** qualquer linha de comparação (*Medido*, *Conjunto*, *Separado*) e arrastar com o mouse para **dar zoom em qualquer instante** com barra de rolagem temporal interativa.
* **Bancos de Teste em Larga Escala Integrados:** Avaliação em tempo real com 1000 amostras (LDR) e 2500 amostras (Motores).
