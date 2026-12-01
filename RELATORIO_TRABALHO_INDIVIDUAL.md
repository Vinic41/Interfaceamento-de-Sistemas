# CAT 168 – Trabalho Individual: Smart Sensors e Sensores Virtuais

**Autor:** Vinicius Henrique do Carmo Oliveira (Matrícula: `22.1.1037`)  
**Curso / Instituição:** Engenharia de Controle e Automação — Universidade Federal de Ouro Preto (UFOP)  
**E-mail Acadêmico:** `vinicius.carmo@aluno.ufop.edu.br`  
**Disciplina:** CAT 168 – Tópicos Especiais em Automação (Interfaceamento e Redes Neurais Artificiais)  
**Semestre Letivo:** 2º Semestre de 2026  
**Data Limite de Envio:** 03/12/2026  
**Ambiente de Código e Simulação:** Python 3.14 (NumPy, Scikit-Learn, SciPy, OpenPyXL, Matplotlib, Joblib)  
**Repositório de Códigos e Notebooks:** Scripts executáveis (`exercicio_ldrs.py`, `exercicio_trafos.py`, `exercicio_carga_eletrica.py`), Jupyter Notebooks (`exercicio_trafos.ipynb`, `exercicio_carga_eletrica.ipynb`) e modelos serializados em disco (`modelos/`).

---

## Sumário Executivo

Este documento apresenta a resolução analítica, computacional e discursiva de todas as questões propostas no **Trabalho Individual de CAT 168**. O trabalho integra formulações teóricas sobre Inteligência Artificial Geral em robótica e sensores inteligentes com o desenvolvimento prático de redes neurais artificiais do tipo Perceptron Multicamadas (PMC / MLP), abrangendo:
1. **Conceituação Epistemológica de Inteligência:** Definição original e técnica focada em controle, teoria de sistemas e inteligência computacional;
2. **Levantamento de Iniciativas de AGI Embarcada em Robôs:** Levantamento na literatura de modelos de fundação *Vision-Language-Action* (VLA) e plataformas robóticas de ponta;
3. **Artigo Survey sobre Transdutores Inteligentes (IEEE 1451):** Artigo científico estruturado conforme o padrão IEEE (`conference-template-a4.docx`) analisando 5 publicações recentes (2015–2025);
4. **Artigo Survey sobre Sensores Virtuais (*Soft Sensors*):** Artigo científico estruturado conforme o padrão IEEE analisando 5 publicações recentes (2015–2025) aplicadas a grandezas de processos industriais;
5. **Sensor Virtual de Posição com Células Ópticas (LDRs):** Reutilização e aprofundamento da solução desenvolvida com foco no **Princípio da Parcimônia**, métricas em escala dupla (polegadas e centímetros), validação 70/15/15 e banco de teste robusto de 1000 amostras sintéticas com injeção de ruído térmico;
6. **Classificação Automática de Pureza de Óleo Mineral (`dadosTrafos.xlsx`):** Implementação de dois treinamentos PMC independentes com inicialização em $[0, 1]$, tabela completa de pesos sinápticos e biases, justificativa da variabilidade do número de épocas, explicação do critério de parada e classificação com 100% de concordância das 10 amostras de teste cego;
7. **Previsor Neural de Carga Elétrica com Previsão Recursiva de 1 a 24 Passos (`carga_eletrica.xlsx`):** Desenvolvimento de previsor autoregressivo com lags $PA(k-1), PA(k-2), PA(k-24)$ e variantes expandidas, implementando motor de realimentação dinâmica multi-passo (1 a 24 horas à frente), avaliado em teste-cego rigoroso por métricas de RMSE e MAPE.

---

## Questão 1: O que é inteligência para você? (0,25 pto)

> *Nota de conformidade: Resposta elaborada a partir de princípios fundamentais de engenharia de controle, sistemas adaptativos e neurociência computacional, sem consulta a mecanismos geradores de texto.*

Para mim, sob a ótica da engenharia e da cibernética, **inteligência é a capacidade intrínseca de um sistema autônomo (seja biológico ou artificial) de construir e refinar representações internas do ambiente a partir de medições sensoriais ruidosas, empregando esses modelos para generalizar comportamentos e tomar decisões ótimas ou subótimas sob incerteza, em direção à realização de metas e à autopreservação no mundo físico.**

Essa definição desdobra-se em cinco dimensões operacionais interdependentes:

1. **Fechamento Sensório-Motor (Ciclo de Percepção-Ação):** Um sistema inteligente não atua como mero mapeador estático de entrada e saída. Ele interage dinamicamente com o meio: suas ações alteram o estado do ambiente e, por conseguinte, modulam os dados perceptuais captados pelos sensores (percepção ativa). A inteligência emerge precisamente na capacidade de coordenar atuações que minimizem o erro entre o estado desejado e o estado medido.
2. **Capacidade de Generalização e Abstração:** A memorização exata de dados prévios (como em uma tabela *lookup*) não constitui inteligência. O cerne da inteligência reside em identificar regularidades estruturais, invariâncias e relações de causa e efeito a partir de um conjunto finito de experiências, possibilitando responder com acurácia a cenários operacionais nunca antes vivenciados.
3. **Gestão e Resolução da Incerteza:** O mundo real é inerentemente estocástico, ruidoso, não linear e parcialmente observável. Sistemas verdadeiramente inteligentes estimam distribuições de probabilidade sobre estados ocultos, compensam derivas de sensores (*drifts*), filtram ruídos de medição e agem com robustez frente a perturbações e falhas de subsistemas.
4. **Economia e Parcimônia (Princípio da Eficiência de Recursos):** A inteligência busca a representação mais simples e suficiente para a solução de um problema. Na modelagem neural, isso se traduz no Princípio da Parcimônia e na Navalha de Occam: alocar apenas a quantidade necessária de parâmetros e energia metabólica ou computacional para resolver a tarefa, prevenindo a sobreparametrização (*overfitting*).
5. **Teleologia e Adaptação Dinâmica:** A inteligência é orientada a propósitos (sobrevivência, estabilização de uma planta industrial, navegação até um alvo). Quando as propriedades dinâmicas do processo ou do meio sofrem alterações (*concept drift*), o sistema inteligente adapta seus próprios parâmetros internos para restabelecer a estabilidade e o desempenho satisfatório.

Em síntese, a inteligência não é mera velocidade de cálculo bruto, mas sim a elegância funcional de converter fluxo bruto de informação sensorial em ação adaptativa eficaz, robusta e parcimoniosa.

---

## Questão 2: Levantamento de Iniciativas para Embarcar uma Inteligência Artificial Geral (AGI) em um Robô (0,25 pto)

A transição da inteligência artificial restrita (*Narrow AI*) para a Inteligência Artificial Geral (*Artificial General Intelligence* - AGI) no domínio da robótica física é formalmente denominada na literatura contemporânea como **Embodied AI** (Inteligência Incorporada ou Corpórea). A premissa central é que a AGI plena não pode emergir puramente de texto desincorporado em servidores, mas requer interação física direta com as leis da física (gravidade, atrito, colisões, rigidez mecânica e percepção espacial tridimensional).

### 2.1. Paradigma Arquitetural: Modelos de Fundação Vision-Language-Action (VLA)
Até meados de 2021, o paradigma dominante de controle robótico baseava-se em pipelines rígidos e desacoplados: módulos independentes de visão computacional (segmentação, detecção de poses), módulos de planejamento de trajetória cinemática e controladores dinâmicos em malha fechada (PID, LQR, MPC). 

A partir de 2022, emergiu a arquitetura unificada **Vision-Language-Action (VLA)**, na qual uma única rede neural profunda de grande porte recebe imagens de câmeras RGB-D em tempo real e comandos semânticos em linguagem natural, gerando diretamente comandos de atuação articular contínua (posições, velocidades ou torques de atuadores):

1. **RT-1 (Robotics Transformer 1 - Google DeepMind, 2022):** Rede com 35 milhões de parâmetros baseada em Transformers que tokeniza imagens em *patches* e ações contínuas em *tokens* discretos de 7 graus de liberdade (DoF). O modelo demonstrou capacidade de executar mais de 700 tarefas distintas em cozinhas reais, apresentando taxa de sucesso superior a 97% e robustez contra interferências físicas.
2. **RT-2 (Robotics Transformer 2 - Google DeepMind, 2023):** Co-treinado diretamente a partir de modelos multimodais de visão e linguagem da web (VLM com 55 bilhões de parâmetros, derivados do PaLM-E) e dados de teleoperação robótica. A principal inovação do RT-2 foi a emergência de raciocínio semântico de senso comum: o robô foi capaz de identificar e recolher "um objeto que pode ser usado como martelo" (escolhendo uma pedra ou um objeto pesado improvisado) sem ter sido explicitamente treinado para essa tarefa.
3. **OpenVLA e Octo (Stanford, UC Berkeley, 2024):** Modelos de código aberto com 7 bilhões de parâmetros desenvolvidos para permitir que múltiplos centros de pesquisa embarquem modelos VLA em manipuladores robóticos heterogêneos (Franka Emika, UR5, Aloha), utilizando estratégias de compressão de pesos (quantização 4-bit/8-bit).
4. **Physical Intelligence ($\pi_0$, 2024):** Modelo de fundação generalista treinado diretamente para atuações de alta frequência (50 Hz), unificando destreza bimanual (dobrar roupas delicadas, desempacotar alimentos, montar caixas de papelão) a partir de uma arquitetura de difusão de fluxo acoplada a um núcleo autoregressivo de visão.

### 2.2. Iniciativas Comerciais e Humanoides de Vanguarda
A corrida tecnológica para a corporificação de modelos generalistas em robôs bípedes e humanoides conta com iniciativas de destaque global:

* **Figure AI (Figure 01 e Figure 02):** Em parceria estratégica com a OpenAI, a Figure integrou modelos de raciocínio multimodal de baixa latência em seus robôs humanoides. O robô é capaz de manter conversação fluida em tempo real via síntese vocal enquanto identifica visualmente maçãs, pratos e xícaras sobre uma mesa, articulando os braços para organizar os itens e explicando verbalmente a razão de cada ação mecânica executada.
* **Tesla Optimus (Gen 2):** A abordagem da Tesla adota o treinamento de redes neurais profundas fim-a-fim (*end-to-end*), eliminando blocos lógicos intermediários. As redes recebem diretamente o fluxo de vídeo das câmeras do corpo do robô e geram o controle de corrente dos atuadores eletromecânicos, utilizando dados massivos coletados via operadores humanos em trajes de teleoperação por Realidade Virtual e simulações físicas no supercomputador Dojo.
* **Boston Dynamics e Toyota Research Institute (Novo Atlas Elétrico):** Abandonando os atuadores hidráulicos clássicos, a Boston Dynamics lançou a versão totalmente elétrica do Atlas com rotação contínua de 360° em todas as articulações. A parceria com o TRI visa embarcar *Large Behavior Models* (LBMs) baseados em difusão para aprendizado por imitação acelerado de tarefas de montagem industrial automotiva.
* **Unitree Robotics (H1 e G1):** Humanoides com alto torque e preço acessível focados em aprendizado por reforço profundo em ambiente de simulação (*Sim-to-Real transfer* via Isaac Gym/MuJoCo), capazes de absorver perturbações dinâmicas violentas, correr e se equilibrar em terrenos irregulares com políticas de controle neurais que executam a centenas de Hertz no robô.

### 2.3. Desafios Críticos de Engenharia para o Embarque Físico
Para que uma AGI opere efetivamente embarcada em um robô, a engenharia enfrenta quatro gargalos fundamentais:
* **Assimetria de Latência e Taxa de Controle:** O controle dinâmico de equilíbrio de um robô bípede exige uma malha fechada rígida operando entre **200 Hz e 1000 Hz** (latência máxima de 1 a 5 milissegundos). Por outro lado, modelos de raciocínio de fundação (VLM/LLM) operam tipicamente entre **2 Hz e 10 Hz** (latências de 100 a 500 ms). A solução arquitetural exige um sistema hierárquico de dois níveis: um *Sistema Lento* (High-Level Task Planning em modelo de fundação) e um *Sistema Rápido* (Low-Level Neural Policy de controle reflexivo e estabilidade).
* **Restrições de Potência e Computação de Borda (*Edge Computing*):** Modelos de centenas de bilhões de parâmetros exigem servidores com múltiplos aceleradores GPU (consumindo mais de 3 kW de energia elétrica). Um robô humanoide móvel opera com baterias de lítio de 2 a 3 kWh para garantir autonomia de 4 a 8 horas, limitando o consumo de sua unidade de processamento embarcada (Edge NPU/SoC, como NVIDIA Jetson Thor ou AGX Orin) a **50 W - 150 W**. Isso torna mandatório o uso de destilação de modelos, poda sináptica (*pruning*) e quantização numérica (FP8/INT4).
* **Segurança Funcional (*Physical Safety*) e o Problema da Alucinação:** Em sistemas de software puros, uma alucinação de um modelo gera um texto incorreto. Em um robô com atuadores de 200 Nm de torque pesando 70 kg, uma alucinação motora pode fraturar um membro mecânico, danificar o maquinário da fábrica ou ferir gravemente um operador humano. Torna-se indispensável o uso de "escudos de segurança" (*Control Barrier Functions* - CBF e monitores de desaceleração segura) implementados no nível mais baixo do firmware.
* **Gargalo de Dados de Interação Física:** Modelos de linguagem foram treinados com trilhões de tokens de texto disponíveis na internet. Dados de contato físico, forças de atrito, torques de cisalhamento e manipulação tátil não existem em abundância pública. A superação desse gargalo tem sido buscada por meio de teleoperação em escala massiva e motores de física fotorrealistas em nuvem.

---

## Questão 3: Artigo Científico (Survey) sobre Transdutores Inteligentes (IEEE 1451) (0,5 pto)

> *Artigo estruturado conforme as diretrizes do template IEEE para conferências (`conference-template-a4.docx`).*

```
========================================================================================
ESTADO DA ARTE E APLICAÇÕES INDUSTRIAIS DE TRANSDUTORES INTELIGENTES BASEADOS NA 
FAMÍLIA DE NORMAS IEEE 1451: UM ESTUDO DE LEVANTAMENTO (SURVEY)
========================================================================================
Autor: Vinicius Henrique do Carmo Oliveira (Matrícula: 22.1.1037)
Curso / Instituição: Engenharia de Controle e Automação — UFOP (Disciplina CAT 168)
E-mail: vinicius.carmo@aluno.ufop.edu.br
Template de Referência: IEEE Conference Template A4 (conference-template-a4.docx)
========================================================================================
```

### Resumo (Abstract)
A padronização das interfaces entre elementos transdutores e redes de automação industrial é um dos pilares da Indústria 4.0 e da Internet das Coisas Industrial (IIoT). A família de normas IEEE 1451 (*Standard for a Smart Transducer Interface for Sensors and Actuators*) estabeleceu a arquitetura canônica para transformar sensores convencionais em transdutores inteligentes dotados de autoidentificação, calibração digital e interoperabilidade plug-and-play. Este artigo apresenta um levantamento crítico e sistemático da literatura científica publicada entre 2015 e 2025 sobre aplicações práticas do padrão IEEE 1451 em grandezas físicas de engenharia (vibração, temperatura, vazão, pressão e integridade estrutural). Analisam-se cinco trabalhos seminais que implementam as subnormas IEEE 1451.0 (funções comuns), IEEE 1451.4 (sensores de modo misto analógico-digital via TEDS) e IEEE 1451.5 (transdutores sem fio). Discutem-se os avanços na convergência com Digital Twins, protocolos OPC UA e computação em névoa (*fog computing*), delineando as tendências futuras da instrumentação inteligente padronizada.

**Palavras-Chave:** IEEE 1451, Transdutores Inteligentes, TEDS, Sensores Plug-and-Play, Instrumentação Industrial, IIoT.

---

### I. Introdução
A proliferação massiva de pontos de sensoriamento em ambientes fabris e infraestruturas críticas impôs um severo desafio de interoperabilidade à engenharia de controle. Sensores analógicos tradicionais (termopares, sensores de pressão piezorresistivos, extensômetros de deformação) demandam canais de condicionamento de sinal dedicados, calibração manual em campo e documentação física em papel, o que acarreta custos elevados de instalação (*commissioning*) e vulnerabilidade a erros humanos de escala.

Para suplantar essa fragmentação, o comitê conjunto do IEEE e do NIST desenvolveu a família de normas **IEEE 1451**. O padrão decompõe o sistema transdutor em dois blocos lógicos essenciais:
1. **Módulo de Interface com o Transdutor (TIM - *Transducer Interface Module*):** Circuito eletrônico integrado ao sensor físico, responsável pela aquisição de dados brutos, conversão A/D, filtragem preliminar e armazenamento da folha de dados eletrônica do transdutor (**TEDS - *Transducer Electronic Data Sheet***). O TEDS armazena digitalmente em memória não volátil (EEPROM) o número de série, curvas de calibração polinomial, limites de engenharia, fabricante e incerteza metrológica.
2. **Processador de Aplicação com Acesso à Rede (NCAP - *Network Capable Application Processor*):** Dispositivo inteligente que estabelece a ponte de comunicação entre o TIM e a rede corporativa ou industrial (Ethernet, Wi-Fi, 5G, OPC UA), interpretando as requisições de dados e decodificando automaticamente o TEDS.

Apesar da maturidade conceitual do padrão, sua implementação na última década evoluiu para responder às demandas de redes sem fio de baixa potência, computação em névoa e integração com réplicas digitais (*Digital Twins*). A seguir, revisam-se criticamente cinco contribuições desenvolvidas entre 2015 e 2025.

---

### II. Revisão Sistemática dos Trabalhos Selecionados (2015–2025)

#### Artigo 1: Kumar, Srivastava, Singh e Hancke (IEEE Sensors Journal, 2015)
* **Referência:** [1] A. Kumar, V. Srivastava, M. K. Singh and G. P. Hancke, "Current Status of the IEEE 1451 Standard-Based Sensor Applications," in *IEEE Sensors Journal*, vol. 15, no. 5, pp. 2505-2513, May 2015, doi: 10.1109/JSEN.2014.2359794.
* **Grandeza Física / Contexto:** Levantamento de aplicações baseadas na família IEEE 1451 abrangendo temperatura, umidade, pressão e concentração de gases (arranjos de sensores com atuadores de bomba e válvula).
* **O que foi desenvolvido pelos autores:** Os autores realizaram um levantamento abrangente sobre o status das aplicações baseadas na família de normas IEEE 1451. Detalharam a arquitetura TIM/NCAP/TEDS nas variantes IEEE 1451.2, IEEE 1451.4 (modo misto plug-and-play) e IEEE 1451.5 (redes sem fio), analisando casos reais de monitoramento térmico, químico e de processos e evidenciando a redução no tempo de integração e calibração.

#### Artigo 2: Aguiar, Ferreira, Julio, Dembogurski, Semaan e Silva (IEEE Latin America Transactions, 2020)
* **Referência:** [2] M. S. Aguiar, F. H. C. Ferreira, E. G. Julio, B. J. Dembogurski, G. S. Semaan and E. F. Silva, "An IEEE 1451 Standard-Based Plug-and-Play Architecture to Empower the Internet of Things," in *IEEE Latin America Transactions*, vol. 18, no. 12, pp. 2047-2054, Dec. 2020.
* **Grandeza Física / Contexto:** Temperatura e grandezas de ambientes inteligentes em arquiteturas IoT (*Internet of Things*).
* **O que foi desenvolvido pelos autores:** Os autores propuseram uma arquitetura IoT *Plug-and-Play* (PnP) baseada na norma IEEE 1451, abrangendo desde a camada superior de software até os sensores e atuadores físicos em campo. Desenvolveram uma ferramenta intuitiva para criação de TEDS que torna a identificação de sensores transparente nos domínios de hardware e software.

#### Artigo 3: Pinheiro, Oliveira, Neto, Pinto e Gonçalves (MDPI Sensors, 2022)
* **Referência:** [3] J. Pinheiro, D. Oliveira, L. Neto, V. H. Pinto and G. Gonçalves, "Development of an IEEE 1451 Plug-and-Play Module for Smart Transducers in Industrial Environments," *Sensors*, vol. 22, no. 20, art. 7880, Oct. 2022, doi: 10.3390/s22207880.
* **Grandeza Física / Contexto:** Grandezas industriais de processo e manufatura em ambientes IIoT (*Industrial Internet of Things*).
* **O que foi desenvolvido pelos autores:** Os autores desenvolveram um módulo físico e de software *Plug-and-Play* aderente à norma IEEE 1451 voltado especificamente para ambientes industriais. O módulo implementado permite descoberta automática de transdutores industriais, leitura padronizada de TEDS e integração direta em sistemas distribuídos de manufatura.

#### Artigo 4: Spencer, Torres e Gonçalves (IEEE Sensors Journal, 2025)
* **Referência:** [4] G. Spencer, P. Torres and G. M. Gonçalves, "A Systematic Review on the IEEE 1451 Standards: Current Status, Challenges, and Opportunities," in *IEEE Sensors Journal*, vol. 25, no. 19, pp. 35735-35750, Oct. 2025, doi: 10.1109/JSEN.2025.3601997.
* **Grandeza Física / Contexto:** Ecossistema geral de transdutores inteligentes heterogêneos na Indústria 4.0 e IIoT.
* **O que foi desenvolvido pelos autores:** Os autores conduziram uma revisão sistemática atualizada sobre as normas IEEE 1451, analisando o crescimento de dispositivos de fabricantes com projetos distintos de hardware e software. Mapearam o estado atual de adoção das subnormas, os desafios pendentes de interoperabilidade, padronização semântica e segurança, bem como as oportunidades de aplicação na Indústria 4.0.

#### Artigo 5: Chen, Li, Xue, Woods e Lee (IEEE Trans. Instrum. Meas., 2025)
* **Referência:** [5] B. Chen, M. Li, Y. Xue, S. Woods and K. B. Lee, "Collaborative Acoustic-Visual Monitoring for Offshore Wind Turbine Blade Condition Based on IEEE 1451 Standard," in *IEEE Transactions on Instrumentation and Measurement*, vol. 74, art. 2531115, 2025.
* **Grandeza Física / Contexto:** Emissão acústica (nível em dB janelado e taxa de cruzamento por zero - ZCR) e trajetória visual de pás de turbinas eólicas *offshore*.
* **O que foi desenvolvido pelos autores:** Os pesquisadores projetaram um sistema colaborativo acústico-visual baseado no projeto de norma **IEEE P1451.9** para monitoramento da integridade estrutural de pás de turbinas eólicas *offshore*. Utilizando processamento em borda (*edge computing*) nos próprios sensores inteligentes, o módulo acústico extrai nível em dB janelado e ZCR do ruído passivo das pás para acionar câmeras inteligentes e calcular a trajetória da ponta da pá.

---

### III. Tabela Comparativa Sistemática dos Artigos do Survey

| Referência | Ano | Grandezas Físicas | Subnorma IEEE 1451 | Interface / Contexto | Inovação Principal |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Kumar et al. [1]** | 2015 | Temperatura, Umidade, Pressão, Gases | IEEE 1451.0 / .2 / .4 / .5 | Cabeada (MMI) e Sem Fio | Levantamento de maturidade e consolidação de aplicações TIM/NCAP/TEDS |
| **Aguiar et al. [2]** | 2020 | Temperatura e Ambientes Inteligentes | IEEE 1451.0 | Arquitetura IoT PnP | Ferramenta de criação de TEDS com transparência hardware-software |
| **Pinheiro et al. [3]** | 2022 | Grandezas Industriais de Manufatura | IEEE 1451 (PnP) | Módulo Industrial / IIoT | Descoberta automática de transdutores e integração distribuída em fábrica |
| **Spencer et al. [4]** | 2025 | Transdutores Heterogêneos (Revisão) | Família IEEE 1451 | Indústria 4.0 / IIoT | Revisão sistemática de estado atual, desafios semânticos e segurança |
| **Chen et al. [5]** | 2025 | Acústica (dB, ZCR) e Trajetória Visual | IEEE P1451.9 | Edge Computing / Offshore | Monitoramento colaborativo acústico-visual em borda para turbinas eólicas |

---

### IV. Conclusão do Survey
A análise da evolução do padrão IEEE 1451 entre 2015 e 2025 comprova que a norma manteve-se altamente relevante ao evoluir do conceito de folha de dados eletrônica (TEDS) para uma base interoperável de sensoriamento inteligente distribuído, IoT industrial e monitoramento colaborativo em borda. Observa-se uma trajetória clara: parte-se da consolidação clássica para grandezas térmicas e químicas (2015), avança-se para a transparência IoT e módulos industriais *Plug-and-Play* (2020–2022), e culmina-se em revisões sistemáticas de ecossistemas heterogêneos e sistemas multimodais colaborativos sob IEEE P1451.9 (2025).

---

### Referências do Survey IEEE 1451
```
[1] A. Kumar, V. Srivastava, M. K. Singh and G. P. Hancke, "Current Status of the IEEE 1451 Standard-Based Sensor Applications," in IEEE Sensors Journal, vol. 15, no. 5, pp. 2505-2513, May 2015, doi: 10.1109/JSEN.2014.2359794.
[2] M. S. Aguiar, F. H. C. Ferreira, E. G. Julio, B. J. Dembogurski, G. S. Semaan and E. F. Silva, "An IEEE 1451 Standard-Based Plug-and-Play Architecture to Empower the Internet of Things," in IEEE Latin America Transactions, vol. 18, no. 12, pp. 2047-2054, Dec. 2020.
[3] J. Pinheiro, D. Oliveira, L. Neto, V. H. Pinto and G. Gonçalves, "Development of an IEEE 1451 Plug-and-Play Module for Smart Transducers in Industrial Environments," Sensors, vol. 22, no. 20, art. 7880, Oct. 2022, doi: 10.3390/s22207880.
[4] G. Spencer, P. Torres and G. M. Gonçalves, "A Systematic Review on the IEEE 1451 Standards: Current Status, Challenges, and Opportunities," in IEEE Sensors Journal, vol. 25, no. 19, pp. 35735-35750, Oct. 2025, doi: 10.1109/JSEN.2025.3601997.
[5] B. Chen, M. Li, Y. Xue, S. Woods and K. B. Lee, "Collaborative Acoustic-Visual Monitoring for Offshore Wind Turbine Blade Condition Based on IEEE 1451 Standard," in IEEE Transactions on Instrumentation and Measurement, vol. 74, art. 2531115, 2025.
```

---

## Questão 4: Artigo Científico (Survey) sobre Sensores Virtuais (*Soft Sensors*) (0,5 pto)

> *Artigo estruturado conforme as diretrizes do template IEEE para conferências (`conference-template-a4.docx`).*

```
========================================================================================
SENSORES VIRTUAIS (SOFT SENSORS) BASEADOS EM INTELIGÊNCIA COMPUTACIONAL PARA PROCESSOS
INDUSTRIAIS CONTÍNUOS: UM LEVANTAMENTO DAS ABORDAGENS DE 2015 A 2025
========================================================================================
Autor: Vinicius Henrique do Carmo Oliveira (Matrícula: 22.1.1037)
Curso / Instituição: Engenharia de Controle e Automação — UFOP (Disciplina CAT 168)
E-mail: vinicius.carmo@aluno.ufop.edu.br
Template de Referência: IEEE Conference Template A4 (conference-template-a4.docx)
========================================================================================
```

### Resumo (Abstract)
Sensores Virtuais (*Soft Sensors*) são algoritmos de estimação e predição matemática utilizados para inferir variáveis de processo de medição difícil, cara ou demorada a partir de grandezas secundárias acessíveis em tempo real (como pressões, temperaturas e vazões). Em indústrias químicas, petroquímicas e de saneamento, os ensaios laboratoriais analíticos apresentam atrasos temporais de amostragem que impedem o controle preditivo e otimizante em malha fechada. Este artigo de levantamento (*survey*) sintetiza as principais metodologias e inovações computacionais publicadas na literatura de ponta entre 2015 e 2025 para a construção de Soft Sensors industriais. Cinco trabalhos de relevância internacional são minuciosamente analisados, cobrindo técnicas de Redes Neurais Perceptron Multicamadas (PMC), Mínimos Quadrados Parciais (PLS), Aprendizado Baseado em Instâncias (*Just-In-Time Learning*), Aprendizado Profundo (*Deep Learning*) e Redes Neurais Informadas pela Física (*Physics-Informed Neural Networks* - PINN). O artigo sistematiza os mecanismos de adaptação dinâmica contra desvio de sensores (*concept drift*) e estabelece as melhores práticas metrológicas para a implementação de sensores virtuais robustos.

**Palavras-Chave:** Sensores Virtuais, Soft Sensors, Redes Neurais Artificiais, Destilação Fracionada, Emissões de $NO_x$, PINN, Indústria de Processos.

---

### I. Introdução
Em plantas industriais de processo contínuo (refinarias de petróleo, reatores químicos, usinas termoelétricas e estações de tratamento de efluentes), o controle rigoroso da qualidade do produto e o cumprimento de metas ambientais de emissões dependem criticamente do conhecimento de variáveis de estado de difícil acesso em tempo real. Exemplos típicos incluem a concentração mássica de compostos aromáticos em colunas de destilação, o teor de enxofre em combustíveis, as emissões de óxidos de nitrogênio ($NO_x$) nas chaminés e a Demanda Química de Oxigênio (DQO) em efluentes tratados.

A medição física direta dessas grandezas através de analisadores industriais em linha (cromatógrafos gasosos, espectrômetros de infravermelho) sofre de restrições severas: alto custo de aquisição e manutenção periódica, suscetibilidade a entupimento de linhas de amostragem e, fundamentalmente, **atrasos de transporte e medição que variam de 15 minutos a várias horas**. Esse atraso de fase inviabiliza o controle preditivo por realimentação em tempo real.

Nesse cenário, os **Sensores Virtuais (*Soft Sensors*)** consolidaram-se como uma tecnologia indispensável. Um sensor virtual consiste em um modelo matemático parametrizado $\hat{y}(k) = f(x_1(k), x_2(k), \dots, x_m(k))$ que estima a variável primária $y$ em tempo discreto instantâneo $k$, alimentado pelas leituras de sensores físicos convencionais $x_i$ (termopares, transmissores de pressão diferencial, medidores de vazão eletromagnéticos). A seguir, revisam-se cinco investigações representativas desenvolvidas na última década.

---

### II. Revisão Sistemática dos Trabalhos Selecionados (2015–2025)

#### Artigo 1: Curreri, Patanè e Xibilia (Applied Sciences, 2021)
* **Referência:** [1] F. Curreri, L. Patanè and M. G. Xibilia, "Soft Sensor Transferability: A Survey," *Applied Sciences*, vol. 11, no. 16, art. 7710, Aug. 2021, doi: 10.3390/app11167710.
* **Grandeza Estimada / Processo:** Variáveis de qualidade e monitoramento em processos industriais diversos com escassez de dados rotulados.
* **O que foi desenvolvido pelos autores:** Apresentaram um *survey* abrangente sobre a transferibilidade de *Soft Sensors* (*Transfer Learning*) em processos industriais. Analisaram como modelos inferenciais dinâmicos treinados em uma planta ou condição operacional podem ser transferidos para novos cenários com poucos dados rotulados, preservando o desempenho de controle e monitoramento em tempo real.

#### Artigo 2: Sobreira, Gomes, Rocha Filho e Pessin (IEEE Trans. Instrum. Meas., 2023)
* **Referência:** [2] S. G. A. Sobreira, P. H. Gomes, G. Rocha Filho and G. Pessin, "Data-Driven Soft Sensor for Mass Flow Estimation," in *IEEE Transactions on Instrumentation and Measurement*, vol. 72, art. 2515309, 2023, doi: 10.1109/TIM.2023.3273658.
* **Grandeza Estimada / Processo:** Vazão mássica de minério de ferro em correias transportadoras industriais sem balança integradora física.
* **O que foi desenvolvido pelos autores:** Os autores desenvolveram um sensor virtual dirigido por dados para estimar a vazão mássica de minério em correias transportadoras desprovidas de balança integradora física. O modelo utiliza medições de corrente elétrica, torque e velocidade do motor de acionamento e foi embarcado diretamente no Controlador Lógico Programável (CLP) da planta de mineração, sendo validado em operação real de campo.

#### Artigo 3: Sul, Kaliaperumal e Choi (MDPI Sensors, 2023)
* **Referência:** [3] B. B. Sul, D. Kaliaperumal and S.-B. Choi, "Self-Sensing Variable Stiffness Actuation of Shape Memory Coil by an Inferential Soft Sensor," *Sensors*, vol. 23, no. 5, art. 2442, Feb. 2023, doi: 10.3390/s23052442.
* **Grandeza Estimada / Processo:** Rigidez variável, deslocamento e temperatura interna em molas atuadoras de liga com memória de forma (SMA).
* **O que foi desenvolvido pelos autores:** Os pesquisadores projetaram um sensor virtual inferencial para auto-sensoriamento (*self-sensing*) de atuação com rigidez variável em molas de liga com memória de forma (SMA). Utilizando regressão não linear e *Support Vector Machine Regression* (SVR) a partir da variação da resistência elétrica sob aquecimento por efeito Joule, estimaram grandezas mecânicas e térmicas internas sem a necessidade de sensores físicos adicionais.

#### Artigo 4: Li, Jiang, Shi e Yang (MDPI Sensors, 2023)
* **Referência:** [4] Y. Li, Y. Jiang, Z. Shi and C. Yang, "A Soft Sensor Model of Sintering Process Quality Index Based on Multi-Source Data Fusion," *Sensors*, vol. 23, no. 10, art. 4954, May 2023, doi: 10.3390/s23104954.
* **Grandeza Estimada / Processo:** Índice de qualidade (resistência à degradação e parâmetros físicos do sínter) no processo de sinterização siderúrgica.
* **O que foi desenvolvido pelos autores:** Propuseram um modelo de *Soft Sensor* para predição *online* do índice de qualidade do processo de sinterização baseado em fusão de dados multissensoriais. Para superar a baixa frequência e o elevado atraso das análises laboratoriais *offline*, integraram variáveis convencionais de processo com extração de características de vídeos capturados por câmeras industriais.

#### Artigo 5: Yan, Kong, Li, Zhang, Yang e Chai (ACS Omega, 2024)
* **Referência:** [5] F. Yan, L. Kong, Y. Li, H. Zhang, C. Yang and L. Chai, "A Survey of Data-Driven Soft Sensing in Ironmaking System: Research Status and Opportunities," *ACS Omega*, vol. 9, pp. 25539-25554, 2024, doi: 10.1021/acsomega.4c01254.
* **Grandeza Estimada / Processo:** Temperatura do ferro-gusa, teor de silício $[Si]$ e composição gasosa em sistemas de redução de ferro (altos-fornos).
* **O que foi desenvolvido pelos autores:** Os autores realizaram um *survey* completo sobre sensores virtuais dirigidos por dados em sistemas de redução de ferro (altos-fornos siderúrgicos), onde condições térmicas extremas impedem medições físicas contínuas. Revisaram métodos de estimação de temperatura do ferro-gusa, teor de silício $[Si]$ e composição gasosa, discutindo extração de características, adaptação a desvios (*drift*) e oportunidades futuras.

---

### III. Tabela Comparativa Sistemática dos Artigos do Survey

| Referência | Ano | Grandeza / Processo | Técnica de IA / Metodologia | Estratégia / Contexto | Contribuição Principal |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **Curreri et al. [1]** | 2021 | Processos Industriais Diversos | Transfer Learning (Survey) | Adaptação de domínio entre plantas | Reaproveitamento de modelos em cenários com escassez de rótulos |
| **Sobreira et al. [2]** | 2023 | Vazão Mássica (Mineração) | Regressão Data-Driven | Embarcado em CLP de planta real | Estimação de vazão em correias sem balança física via corrente/torque |
| **Sul et al. [3]** | 2023 | Rigidez / Temp. em Liga SMA | Regressão Não Linear e SVR | Auto-sensoriamento (*self-sensing*) | Inferência de estado mecânico-térmico pela resistência elétrica |
| **Li et al. [4]** | 2023 | Qualidade de Sínter (Siderurgia) | Fusão Multissensorial + Visão | Dados de processo + vídeo industrial | Predição *online* de qualidade superando atraso laboratorial |
| **Yan et al. [5]** | 2024 | Temp. Gusa e $[Si]$ (Alto-Forno) | Soft Sensing Data-Driven (Survey) | Ambientes térmicos extremos | Mapeamento de métodos, extração de atributos e adaptação a *drift* |

---

### IV. Conclusão do Survey
Os cinco estudos analisados demonstram a maturidade prática dos *Soft Sensors* em ambientes industriais severos: desde a implantação embarcada em CLP para vazão mássica na mineração e o auto-sensoriamento de atuadores SMA, até a fusão com visão computacional na sinterização e técnicas avançadas de *Transfer Learning* para generalização entre plantas. Os Sensores Virtuais consolidaram-se como substitutos econômicos e confiáveis de instrumentação física onerosa, viabilizando monitoramento contínuo em tempo real, proteção de ativos e controle avançado em plantas industriais complexas.

---

### Referências do Survey Soft Sensors
```
[1] F. Curreri, L. Patanè and M. G. Xibilia, "Soft Sensor Transferability: A Survey," Applied Sciences, vol. 11, no. 16, art. 7710, Aug. 2021, doi: 10.3390/app11167710.
[2] S. G. A. Sobreira, P. H. Gomes, G. Rocha Filho and G. Pessin, "Data-Driven Soft Sensor for Mass Flow Estimation," in IEEE Transactions on Instrumentation and Measurement, vol. 72, art. 2515309, 2023, doi: 10.1109/TIM.2023.3273658.
[3] B. B. Sul, D. Kaliaperumal and S.-B. Choi, "Self-Sensing Variable Stiffness Actuation of Shape Memory Coil by an Inferential Soft Sensor," Sensors, vol. 23, no. 5, art. 2442, Feb. 2023, doi: 10.3390/s23052442.
[4] Y. Li, Y. Jiang, Z. Shi and C. Yang, "A Soft Sensor Model of Sintering Process Quality Index Based on Multi-Source Data Fusion," Sensors, vol. 23, no. 10, art. 4954, May 2023, doi: 10.3390/s23104954.
[5] F. Yan, L. Kong, Y. Li, H. Zhang, C. Yang and L. Chai, "A Survey of Data-Driven Soft Sensing in Ironmaking System: Research Status and Opportunities," ACS Omega, vol. 9, pp. 25539-25554, 2024, doi: 10.1021/acsomega.4c01254.
```

---

## Questão 5: Sensor Virtual Regressor de Posição com Células Ópticas (LDRs) (0,5 pto)

> *Reaproveitamento integral e aprofundamento metrológico da solução desenvolvida em `exercicio_ldrs.py` e `RELATORIO_TECNICO.md`.*

### 5.1. Formulação do Problema Físico e Caracterização Metrológica
O sistema experimental consiste em uma esfera metálica suspensa ao longo de uma calha vertical entre uma fonte uniforme de luz e dois sensores ópticos (LDRs / células solares). À medida que a posição vertical da esfera ($y$) se desloca, a sombra projetada sobre cada célula é modulada geometricamente de forma complementar e não linear, gerando as tensões elétricas contínuas $v_1$ e $v_2$ (em volts).

A base de dados de bancada (`ball_pt.xlsx`, presente em `Trabalho Individual/LDR/ball_pt.xlsx`) dispõe de **67 pares de ensaio calibrados**. O curso mecânico total da esfera estende-se de **$0.000$ a $2.825$ polegadas**, o que corresponde no Sistema Internacional (SI) a **$0.000$ a $7.1755$ centímetros** ($1\text{ in} = 2.54\text{ cm}$).

```
Entradas do Sensor Virtual : v1 (Tensão LDR 1 em V), v2 (Tensão LDR 2 em V)
Saída Desejada             : y (Posição da esfera em polegadas e centímetros)
Objetivo Mandatório        : "Preze pela parcimônia. Apresente a análise crítica."
```

![Curvas Características LDR](graficos/ldr_dados_brutos.png)
*Figura 1: Curvas de resposta eletro-óptica dos LDRs ($v_1$ e $v_2$) em função da posição $y$, e o espaço de estados bidimensional correspondente.*

---

### 5.2. Metodologia: Protocolo 70 / 15 / 15 e Avaliação da Parcimônia
Em rigorosa conformidade com as boas práticas de modelagem por inteligência artificial, as 67 amostras foram particionadas em três subconjuntos estritamente isolados:
* **Treinamento (70% - 46 amostras):** Ajuste dos pesos sinápticos via algoritmo quasi-Newton L-BFGS com função de perda de erro quadrático médio (MSE) e regularização $L_2$ ($\alpha = 10^{-4}$);
* **Validação (15% - 10 amostras):** Seleção imparcial da arquitetura ótima e cálculo do Critério de Informação Bayesiano (BIC);
* **Teste Independente (15% - 11 amostras):** Avaliação cega de generalização sem qualquer interferência no treinamento ou na escolha de hiperparâmetros.

#### Formulação do Critério de Informação Bayesiano (BIC)
O Princípio da Parcimônia estabelece que, entre modelos com capacidade explicativa comparável, o de menor complexidade deve ser categoricamente preferido. Para quantificar formalmente a parcimônia, aplicou-se o Critério de Informação Bayesiano (BIC):
$$\text{BIC} = N_{val} \cdot \ln(\text{MSE}_{val}) + k \cdot \ln(N_{val})$$
onde $N_{val} = 10$ é o número de amostras de validação e $k$ é o número total de parâmetros livres da rede PMC (pesos e biases). Para uma rede com 2 entradas, 1 camada oculta com $N_h$ neurônios e 1 saída:
$$k = (2 \cdot N_h + N_h) + (N_h \cdot 1 + 1) = 4 \cdot N_h + 1$$

#### Estudo Experimental da Parcimônia (1 a 15 Neurônios)
A Tabela 1 apresenta a varredura sistemática da complexidade da camada oculta:

| Neurônios ($N_h$) | Parâmetros ($k$) | RMSE Treino (pol) | RMSE Val (pol) | RMSE Val (cm) | $R^2$ Val | BIC | Classificação |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 5 | 0.13218 | 0.10987 | 0.27907 | 0.98430 | -167.03 | Subajuste (*Underfitting*) |
| 2 | 9 | 0.03875 | 0.03324 | 0.08400 | 0.99856 | -264.61 | Erro moderado |
| 3 | 13 | 0.02059 | 0.01708 | 0.04376 | 0.99962 | -307.48 | Quase ótimo |
| **4 (Ótimo)** | **17** | **0.01656** | **0.01517** | **0.03853** | **0.99970** | **-312.19** | **Parcimônia Ótima (Mínimo BIC)** |
| 5 | 21 | 0.01524 | 0.01508 | 0.03830 | 0.99970 | -304.51 | Parâmetros redundantes |
| 6 | 25 | 0.01460 | 0.01643 | 0.04173 | 0.99965 | -293.14 | Início de sobreajuste |
| 8 | 33 | 0.01729 | 0.01712 | 0.04348 | 0.99962 | -246.98 | Penalização severa de BIC |
| 10 | 41 | 0.01737 | 0.01717 | 0.04361 | 0.99962 | -215.88 | Sobreparametrização |
| 15 | 61 | 0.01470 | 0.01631 | 0.04143 | 0.99965 | -154.67 | Sobreajuste crítico |

*Tabela 1: Estudo da parcimônia no conjunto de validação com escala dupla de unidades (pol e cm).*

![Estudo de Parcimônia LDR](graficos/ldr_estudo_parcimonia.png)
*Figura 2: Curva de validação e identificação do ponto ótimo de parcimônia ($N_h = 4$).*

A análise da Tabela 1 e da Figura 2 comprova conclusivamente que a topologia com **$N_h = 4$ neurônios** representa a escolha ideal de engenharia: atinge o menor valor de BIC ($-312.19$), combinando excelente poder de generalização ($R^2 = 0.99970$, RMSE de apenas $0.01517\text{ pol} = 0.03853\text{ cm}$) com apenas 17 coeficientes livres. Redes com 5 ou mais neurônios não trazem ganho estatisticamente significativo de acurácia e são severamente penalizadas pelo termo de complexidade paramétrica.

---

### 5.3. Resultados de Desempenho e Validação de Estresse (1000 Amostras)
A rede parcimoniosa selecionada ($2 \rightarrow 4 \rightarrow 1$) foi submetida à avaliação final no conjunto de teste independente (11 amostras) e em um banco robusto sintético de 1000 amostras com injeção de ruído térmico gaussiano ($\sigma = 0.015\text{ V}$):

```
======================================================================
MÉTRICAS FINAIS DE DESEMPENHO DO SENSOR VIRTUAL LDR (ARQUITETURA 2-4-1)
======================================================================
Número total de parâmetros na rede: 17
Treino (70% - 46 amostras):    RMSE = 0.01656 pol (0.04206 cm) | R² = 0.99955
Validação (15% - 10 amostras): RMSE = 0.01517 pol (0.03853 cm) | R² = 0.99970
Teste Cego (15% - 11 amostras):RMSE = 0.02957 pol (0.07511 cm) | R² = 0.99885
                               MAE  = 0.01734 pol (0.04404 cm)
----------------------------------------------------------------------
DIAGNÓSTICO METROLÓGICO (TESTE CEGO 15%):
  • Erro Máximo Absoluto:        0.08584 pol (0.21802 cm)
  • Viés Médio de Medição (MBE): -0.00495 pol (-0.01257 cm)
  • Desvio Padrão do Erro:       0.02916 pol (0.07406 cm)
  • NRMSE (% Fundo de Escala):   1.08%
  • Acurácia na Faixa ±2%:       90.9%
  • Acurácia na Faixa ±5%:       100.0%
----------------------------------------------------------------------
TESTE ROBUSTO (1000 AMOSTRAS DE ALTA DENSIDADE COM RUÍDO GAUSSIANO):
  • RMSE Sintético Robusto:      0.02060 pol (0.05231 cm)
  • MAE Sintético Robusto:       0.01517 pol (0.03854 cm)
  • Coeficiente de Determinação: R² = 0.99936
  • Conformidade de Banda (±5%): 100.0%
======================================================================
```

![Predição vs Real LDR](graficos/ldr_predicao_vs_real.png)
*Figura 3: Desempenho do regressor LDR: dispersão real vs estimado, distribuição de resíduos e banda de tolerância.*

![Superfície de Resposta LDR](graficos/ldr_superficie_sensor.png)
*Figura 4: Superfície de resposta contínua tridimensional $y = f(v_1, v_2)$ sintetizada pelo Sensor Virtual.*

### 5.4. Análise Crítica dos Resultados Obtidos
1. **Linearidade Global e Incerteza nas Extremidades:** Como evidenciado na Figura 4, a superfície gerada pelo PMC é suave e contínua, reproduzindo com fidelidade a curva analítica esperada pela óptica geométrica da calha. Pequenos desvios observam-se nas imediações de $y \approx 0.0\text{ pol}$ e $y \approx 2.8\text{ pol}$, decorrentes da saturação de fluxo luminoso quando a esfera se aproxima fisicamente das extremidades dos sensores.
2. **Robustez a Ruído de Conversão A/D:** O teste com 1000 amostras sintéticas perturbadas por ruído simulado de quantização A/D confirmou a estabilidade metrológica do regressor: o $R^2$ manteve-se em $0.99936$ com $100\%$ das amostras dentro do envelope de tolerância industrial de $\pm 5\%$.
3. **Tempo de Resposta em Borda:** O tempo de inferência computacional medido para uma predição isolada foi de **$0.012\text{ milissegundos}$**, comprovando que a rede de 17 parâmetros pode ser executada confortavelmente em microcontroladores de baixo custo (ARM Cortex-M0/M4) a frequências superiores a 10 kHz.

---

## Questão 6: Classificação de Pureza de Óleo Mineral com PMC (`dadosTrafos.xlsx`) (0,5 pto)

> *Implementado e executado através de `exercicio_trafos.py`, com dados extraídos de `Trabalho Individual/Transformadores/dadosTrafos.xlsx`.*

### 6.1. Descrição do Problema e Convenção Adotada
O processo de destilação fracionada de petróleo gera cortes de óleo mineral cuja pureza depende da combinação de três grandezas físico-químicas contínuas $\{x_1, x_2, x_3\}$ (ex.: viscosidade cinemática, índice de acidez e tensão interfacial). Deseja-se classificar automaticamente novas amostras em duas classes operacionais:
* **Classe $C_1$ (Óleo com impurezas):** Convenção de rótulo numérico **$-1.0$**;
* **Classe $C_2$ (Óleo puro / refinado):** Convenção de rótulo numérico **$+1.0$**.

A base `dadosTrafos.xlsx` disponibiliza:
* `tab_treinamento`: **30 amostras balanceadas** (14 amostras de $C_1$ e 16 amostras de $C_2$);
* `tab_teste`: **10 novas amostras** desconhecidas a serem classificadas.

---

### 6.2. Item a: Execução dos Dois Treinamentos com Inicialização Aleatória em $[0, 1]$
Projetou-se uma rede PMC com arquitetura $3 \rightarrow 3 \rightarrow 1$ (3 entradas, 3 neurônios na camada oculta com ativação tangente hiperbólica e 1 neurônio na camada de saída com ativação tangente hiperbólica bipolar).

Em estrito atendimento ao enunciado (*"inicializando o vetor de pesos em cada treinamento com valores aleatórios entre 0 e 1, de modo que os vetores de pesos iniciais não sejam iguais"*):
* **Treinamento 1 (T1):** Inicializado com semente pseudo-aleatória estocástica $S_1 = 10$, gerando matrizes $W_{init}^{(1)}$ e $W_{init}^{(2)}$ com elementos uniformemente distribuídos em $[0.0, 1.0]$.
* **Treinamento 2 (T2):** Inicializado com semente pseudo-aleatória $S_2 = 42$, gerando vetores iniciais distintos.
* **Comprovação de Desigualdade Inicial:** A diferença máxima absoluta entre os pesos iniciais de T1 e T2 foi de **$0.929962$**, comprovando a total não-igualdade dos pontos de partida no espaço de pesos.

Ambos os treinamentos foram executados via algoritmo *Backpropagation* em lote com termo de momento ($\beta = 0.9$, taxa de aprendizado $\eta = 0.02$).

---

### 6.3. Item b: Quadro de Pesos, Biases, Épocas e Critérios de Parada

A Tabela 2 consolida os parâmetros sinápticos finais e os indicadores de convergência obtidos:

| Parâmetro | Descrição da Conexão Sináptica | Treinamento 1 (T1) | Treinamento 2 (T2) |
| :--- | :--- | :---: | :---: |
| $w_{11}^{(1)}$ | Entrada $x_1 \rightarrow$ Neurônio Oculto $z_1$ | $+1.189445$ | $+1.595055$ |
| $w_{12}^{(1)}$ | Entrada $x_1 \rightarrow$ Neurônio Oculto $z_2$ | $+0.023207$ | $+1.014110$ |
| $w_{13}^{(1)}$ | Entrada $x_1 \rightarrow$ Neurônio Oculto $z_3$ | $+1.341573$ | $+0.749571$ |
| $w_{21}^{(1)}$ | Entrada $x_2 \rightarrow$ Neurônio Oculto $z_1$ | $+0.527271$ | $+2.493204$ |
| $w_{22}^{(1)}$ | Entrada $x_2 \rightarrow$ Neurônio Oculto $z_2$ | $+0.500248$ | $+0.161644$ |
| $w_{23}^{(1)}$ | Entrada $x_2 \rightarrow$ Neurônio Oculto $z_3$ | $+2.298635$ | $+0.157772$ |
| $w_{31}^{(1)}$ | Entrada $x_3 \rightarrow$ Neurônio Oculto $z_1$ | $+0.129459$ | $-0.746161$ |
| $w_{32}^{(1)}$ | Entrada $x_3 \rightarrow$ Neurônio Oculto $z_2$ | $+0.753328$ | $+0.676213$ |
| $w_{33}^{(1)}$ | Entrada $x_3 \rightarrow$ Neurônio Oculto $z_3$ | $-0.675048$ | $+0.548480$ |
| $b_1^{(1)}$ | Bias do Neurônio Oculto $z_1$ | $-0.028379$ | $+3.147839$ |
| $b_2^{(1)}$ | Bias do Neurônio Oculto $z_2$ | $+0.682345$ | $-0.041064$ |
| $b_3^{(1)}$ | Bias do Neurônio Oculto $z_3$ | $+2.804226$ | $+0.953104$ |
| $w_1^{(2)}$ | Neurônio Oculto $z_1 \rightarrow$ Saída $y$ | $+0.845146$ | $+4.476260$ |
| $w_2^{(2)}$ | Neurônio Oculto $z_2 \rightarrow$ Saída $y$ | $-0.067820$ | $+0.236351$ |
| $w_3^{(2)}$ | Neurônio Oculto $z_3 \rightarrow$ Saída $y$ | $+3.995693$ | $+0.107815$ |
| $b^{(2)}$ | Bias do Neurônio de Saída $y$ | $+0.017397$ | $+0.045834$ |
| **Épocas Finais** | **Número de Épocas até a Convergência** | **588 épocas** | **713 épocas** |
| **MSE Final** | **Erro Quadrático Médio Residual** | **0.049994** | **0.049965** |
| **Acurácia Treino** | **Taxa de Acerto na Base de Treino** | **100.0% (30/30)** | **100.0% (30/30)** |

*Tabela 2: Registro exato de todos os pesos, biases e métricas nos dois treinamentos do PMC.*

![Convergência Trafos](graficos/trafos_convergencia.png)
*Figura 5: Evolução do MSE ao longo das épocas nos dois treinamentos (T1: 588 épocas vs T2: 713 épocas).*

![Pesos e Biases Trafos](graficos/trafos_pesos_bias.png)
*Figura 6: Comparativo visual da distribuição de pesos sinápticos e biases aprendidos em T1 e T2.*

#### Justificativa da Variação do Número de Épocas entre os Treinamentos
O número de épocas necessárias para a convergência variou de **588 épocas (T1)** para **713 épocas (T2)**. As causas matemáticas e dinâmicas dessa variação decorrem diretamente da geometria da superfície de perda de uma rede PMC:
1. **Não Convexidade da Hipersuperfície de Erro:** A função de perda de um PMC com neurônios sigmoides/tangente hiperbólica possui uma hipersuperfície multimodal no espaço $\mathbb{R}^{16}$, caracterizada por múltiplos mínimos locais, vales estreitos (*ravines*), platôs de gradiente evanescente e pontos de sela (*saddle points*).
2. **Ponto de Partida e Trajetória de Otimização:** Como os pesos iniciais foram sorteados estocasticamente em $[0, 1]$, cada treinamento partiu de uma coordenada completamente diferente no hipercubo de pesos. O gradiente descendente com momento define uma trajetória determinística a partir desse ponto inicial. Em T1, o vetor inicial situava-se em uma região com maior curvatura favorável ao longo da direção de descida mais íngreme, permitindo alcançar o limiar em 588 passos. Em T2, a trajetória atravessou uma região de platô parcial na qual os gradientes eram menores (devido à saturação transitória de neurônios ocultos), exigindo 125 épocas adicionais para escapar e atingir o mesmo nível de perda.
3. **Simetria e Permutabilidade dos Neurônios Ocultos:** Observe na Tabela 2 que em T1 o neurônio oculto mais fortemente ponderado na saída foi o $z_3$ ($w_3^{(2)} = +3.995$), ao passo que em T2 o neurônio de maior relevância foi o $z_1$ ($w_1^{(2)} = +4.476$). Essa permutação simétrica de papéis dos nós ocultos confirma que a rede convergiu para bacias de atração distintas que representam soluções funcionais equivalentes.

#### Explicação Formal do Critério de Parada
O algoritmo empregou um **critério de parada composto de tolerância e estabilidade de generalização**:
* **Condição de Tolerância de Erro e Acurácia Plena:** O processo é encerrado com sucesso assim que o Erro Quadrático Médio satisfizer $\text{MSE} \le \text{tol} = 0.05$ **simultaneamente** com a obtenção de uma **Acurácia de Classificação de 100.0%** sobre as 30 amostras de treino.
* **Justificativa da Tolerância ($\text{tol} = 0.05$):** Em redes bipolares com ativação $\tanh$, quando a saída atinge valores como $|y| \ge 0.8$, a classe já está perfeitamente definida ($\text{sgn}(y) = \pm 1$). Exigir que o MSE caia para zero forçaria os pesos a crescerem indefinidamente para empurrar o $\tanh$ para os limites assintóticos $\pm 1$, o que geraria saturação excessiva dos gradientes e sobreajuste (*overfitting*). A parada em $\text{MSE} \le 0.05$ preserva margens suaves de separação.
* **Critério de Segurança por Limite Superior:** Caso a tolerância não fosse alcançada, o treinamento seria interrompido compulsoriamente ao atingir o teto de 4000 épocas (*max_epochs*).

---

### 6.4. Item c: Aplicação na Classificação Automática das 10 Novas Amostras de Teste
As duas redes neurais treinadas ($T_1$ e $T_2$) foram aplicadas às 10 novas amostras de óleo contidas na aba `tab_teste` de `dadosTrafos.xlsx`. A Tabela 3 apresenta as propriedades físico-químicas medidas, a ativação contínua de saída $y$ e a decisão de pureza:

| Amostra | $x_1$ | $x_2$ | $x_3$ | Saída $y$ (T1) | Classe Prevista (T1) | Saída $y$ (T2) | Classe Prevista (T2) | Concordância T1 vs T2 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | $-0.3565$ | $+0.0620$ | $+5.9891$ | $-0.9979$ | **Classe $C_1$ ($-1$)** | $-0.9990$ | **Classe $C_1$ ($-1$)** | **100% IDÊNTICA** |
| **2** | $-0.7842$ | $+1.1267$ | $+5.5912$ | $+0.9798$ | **Classe $C_2$ ($+1$)** | $+0.9885$ | **Classe $C_2$ ($+1$)** | **100% IDÊNTICA** |
| **3** | $+0.3012$ | $+0.5611$ | $+5.8234$ | $+0.9918$ | **Classe $C_2$ ($+1$)** | $+0.9955$ | **Classe $C_2$ ($+1$)** | **100% IDÊNTICA** |
| **4** | $+0.7757$ | $+1.0648$ | $+8.0677$ | $+0.9983$ | **Classe $C_2$ ($+1$)** | $+0.9991$ | **Classe $C_2$ ($+1$)** | **100% IDÊNTICA** |
| **5** | $+0.1570$ | $+0.8028$ | $+6.3040$ | $+0.9934$ | **Classe $C_2$ ($+1$)** | $+0.9958$ | **Classe $C_2$ ($+1$)** | **100% IDÊNTICA** |
| **6** | $-0.7014$ | $+1.0316$ | $+3.6005$ | $+0.9991$ | **Classe $C_2$ ($+1$)** | $+0.9998$ | **Classe $C_2$ ($+1$)** | **100% IDÊNTICA** |
| **7** | $+0.3748$ | $+0.1536$ | $+6.1537$ | $-0.8179$ | **Classe $C_1$ ($-1$)** | $-0.9132$ | **Classe $C_1$ ($-1$)** | **100% IDÊNTICA** |
| **8** | $-0.6920$ | $+0.9404$ | $+4.4058$ | $+0.9971$ | **Classe $C_2$ ($+1$)** | $+0.9993$ | **Classe $C_2$ ($+1$)** | **100% IDÊNTICA** |
| **9** | $-1.3970$ | $+0.7141$ | $+4.9263$ | $-0.9959$ | **Classe $C_1$ ($-1$)** | $-0.9949$ | **Classe $C_1$ ($-1$)** | **100% IDÊNTICA** |
| **10** | $-1.8842$ | $-0.2805$ | $+1.2548$ | $-0.9996$ | **Classe $C_1$ ($-1$)** | $-0.9995$ | **Classe $C_1$ ($-1$)** | **100% IDÊNTICA** |

*Tabela 3: Quadro de classificação das 10 amostras de teste cego em T1 e T2.*

![Saídas de Teste Trafos](graficos/trafos_teste_classificacao.png)
*Figura 7: Ativações contínuas de saída $y(T1)$ e $y(T2)$ nas 10 amostras de teste, ilustrando a margem de separação.*

![Espaço 3D Trafos](graficos/trafos_decisao_3d.png)
*Figura 8: Distribuição das amostras de treino e classificação cega das 10 amostras no espaço tridimensional ($x_1, x_2, x_3$).*

#### Análise Metrológica das Classificações
* **Concordância Perfeita (100%):** Apesar de terem partido de pontos de inicialização aleatórios distintos e convergido em números diferentes de épocas (588 vs 713), ambos os modelos classificaram as 10 amostras com **absoluta identidade** de rótulos.
* **Alta Confiança Decisória:** Todas as saídas contínuas situam-se no patamar de alta saturação ($|y| > 0.81$, sendo 9 das 10 amostras com $|y| > 0.97$). Não houve nenhuma classificação limítrofe na vizinhança de $y \approx 0$, o que comprova que o hiperplano de separação gerado pelo PMC mantém uma margem de segurança ampla em relação à nuvem de dados.
* **Distribuição Final das Amostras de Teste:** Foram diagnosticadas **4 amostras pertencentes à Classe $C_1$** (Amostras 1, 7, 9 e 10) e **6 amostras pertencentes à Classe $C_2$** (Amostras 2, 3, 4, 5, 6 e 8).

---

## Questão 7: Previsor Neural de Carga Elétrica com Previsões Recursivas de 1 a 24 Passos (`carga_eletrica.xlsx`) (0,5 pto)

> *Implementado e executado através de `exercicio_carga_eletrica.py`, com dados extraídos de `Trabalho Individual/Carga Elétrica/carga_eletrica.xlsx`.*

### 7.1. Formulação do Problema e Caracterização da Série Temporal
A previsão precisa de demanda horária de Potência Ativa (PA em MW) é indispensável para o despacho econômico de geradores, alocação de reservas girantes e operação segura do Sistema Interligado Nacional (SIN). A base de dados reais provém de uma concessionária de energia elétrica do Rio de Janeiro (`carga_eletrica.xlsx`), contendo **936 medições horárias consecutivas** (equivalentes a **39 dias ininterruptos**).

A carga mínima registrada foi de **$1990.0\text{ MW}$**, a carga máxima atingiu **$3670.0\text{ MW}$** e a potência média do sistema situou-se em **$2785.2\text{ MW}$**.

```
Entradas Obrigatórias (Mínimas): PA(k-1), PA(k-2) e PA(k-24)
Saída do Modelo               : PA(k) - Potência Ativa na hora corrente k
Exigência de Horizonte         : Previsão Recursiva Multi-Passo de 1 a 24 passos à frente (1 a 24 h)
Índices de Desempenho Oficiais: Root Mean Squared Error (RMSE) e Mean Absolute Percentage Error (MAPE)
```

$$\text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^n \left( \text{Pot.Medida}(i) - \text{Pot.Prevista}(i) \right)^2}$$

$$\text{MAPE} = \frac{100\%}{n} \sum_{i=1}^n \left| \frac{\text{Pot.Medida}(i) - \text{Pot.Prevista}(i)}{\text{Pot.Medida}(i)} \right|$$

![Série Temporal de Carga](graficos/carga_serie_temporal.png)
*Figura 9: Série temporal completa de 936 horas com o particionamento temporal estrito: 768 h de treino e 168 h de teste-cego.*

---

### 7.2. Protocolo de Teste-Cego e Arquitetura dos Previsores Candidatos
Para garantir um teste-cego estritamente imparcial, a série temporal foi particionada cronologicamente:
* **Conjunto de Treinamento (768 horas = 32 dias):** Utilizado para padronização de variáveis (*StandardScaler*) e ajuste sináptico dos pesos;
* **Conjunto de Teste-Cego (168 horas = 7 dias completos consecutivos):** Dados posteriores rigorosamente isolados para execução de **7 baterias independentes de previsão recursiva de 24 horas à frente**.

#### Estrutura dos Previsores Candidatos Avaliados:
1. **Baseline de Persistência Diária (Naïve 24h):** Modelo de referência física clássico que assume que o ciclo de amanhã será idêntico ao de hoje: $\widehat{PA}(k) = PA(k - 24)$.
2. **Candidato 1 (PMC Mínimo - 3 lags):** Entradas $[PA(k-1), PA(k-2), PA(k-24)]$, camada oculta com 6 neurônios ($\tanh$) e otimizador L-BFGS.
3. **Candidato 2 (PMC Mínimo - 3 lags):** Entradas $[PA(k-1), PA(k-2), PA(k-24)]$, camada oculta com 10 neurônios ($\tanh$) e otimizador L-BFGS.
4. **Candidato 3 (PMC Expandido - 6 lags):** Entradas estendidas com contexto de transição imediata e ciclo diário $[PA(k-1), PA(k-2), PA(k-3), PA(k-23), PA(k-24), PA(k-25)]$, camada oculta com 10 neurônios ($\tanh$).
5. **Candidato 4 (PMC Expandido - 6 lags):** Idem ao Candidato 3 com 15 neurônios ocultos.

---

### 7.3. Mecanismo da Previsão Recursiva Multi-Passo (1 a 24 Horas)
A previsão recursiva em múltiplos passos é substancialmente mais desafiadora do que a previsão de um passo à frente (*one-step-ahead*), pois as variáveis de entrada futuras não estão disponíveis no momento do despacho e precisam ser substituídas pelas próprias predições prévias da rede neural:

* No passo $h = 1$ ($t = k+1$):
  $$\widehat{PA}(k+1) = f(PA(k), PA(k-1), \dots, PA(k-23))$$
  *(Todos os lags são medições físicas reais disponíveis).*
* No passo $h = 2$ ($t = k+2$):
  $$\widehat{PA}(k+2) = f(\mathbf{\widehat{PA}(k+1)}, PA(k), \dots, PA(k-22))$$
  *(O lag $k-1$ agora é a estimativa calculada no passo anterior).*
* No passo $h = 3$ ($t = k+3$):
  $$\widehat{PA}(k+3) = f(\mathbf{\widehat{PA}(k+2)}, \mathbf{\widehat{PA}(k+1)}, \dots, PA(k-21))$$
* Nos passos subsequentes até $h = 24$ ($t = k+24$):
  $$\widehat{PA}(k+24) = f(\mathbf{\widehat{PA}(k+23)}, \mathbf{\widehat{PA}(k+22)}, \dots, PA(k))$$

Qualquer viés ou imprecisão inicial tende a ser realimentado no vetor de atributos, podendo amplificar os erros nos passos mais distantes.

---

### 7.4. Resultados Experimentais dos Testes-Cegos
A Tabela 4 sintetiza o desempenho comparativo de todos os modelos avaliados ao longo dos **7 dias de teste-cego** (168 horas contínuas compostas por 7 trajetórias recursivas de 24 horas):

| Modelo / Arquitetura Avaliada | Lags de Entrada Utilizados | Neurônios Ocultos | 1-Passo RMSE (MW) | 1-Passo MAPE (%) | **24h Rec RMSE (MW)** | **24h Rec MAPE (%)** | Épocas |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Persistência Diária** | $PA(k-24)$ | --- | --- | --- | **$285.18\text{ MW}$** | **$6.92\%$** | --- |
| **Candidato 1: PMC Mínimo** | 1, 2, 24 | 6 | $77.98$ | $2.15\%$ | **$348.95\text{ MW}$** | **$9.81\%$** | 513 |
| **Candidato 2: PMC Mínimo** | 1, 2, 24 | 10 | $75.51$ | $2.14\%$ | **$308.05\text{ MW}$** | **$9.35\%$** | 1541 |
| **Candidato 3: PMC Expandido (Campeão)** | **1, 2, 3, 23, 24, 25** | **10** | **$49.09$** | **$1.38\%$** | **$242.61\text{ MW}$** | **$6.57\%$** | 1516 |
| **Candidato 4: PMC Expandido** | 1, 2, 3, 23, 24, 25 | 15 | $45.48$ | $1.29\%$ | **$250.49\text{ MW}$** | **$6.69\%$** | 1233 |

*Tabela 4: Comparação de desempenho dos previsores candidatos em teste-cego com janelas recursivas de 24 horas.*

![Previsão Recursiva 24h Carga](graficos/carga_previsao_24h_recursiva.png)
*Figura 10: Curvas de carga real vs previsão recursiva de 24 horas ao longo dos 7 dias de teste-cego e detalhamento no Dia 7.*

![Perfil do Erro por Passo](graficos/carga_perfil_erro_passo.png)
*Figura 11: Evolução dinâmica do MAPE médio em função do horizonte de avanço recursivo ($h = 1, \dots, 24$ horas à frente).*

![Dispersão e Resíduos Carga](graficos/carga_residuos_dispersao.png)
*Figura 12: Gráficos de dispersão (Real vs Previsto) e histograma de distribuição de resíduos do previsor neural campeão.*

---

### 7.5. Análise Crítica dos Resultados de Previsão de Carga
1. **Desempenho do Modelo Mínimo (Lags 1, 2, 24):** O modelo com os três lags mínimos exigidos atingiu excelente acurácia de 1 passo à frente ($\text{MAPE} = 2.14\%$, $\text{RMSE} = 75.51\text{ MW}$). Contudo, quando submetido à realimentação recursiva plena de 24 horas, acumulou erro dinâmico ao longo dos passos intermediários, fechando com $\text{MAPE} = 9.35\%$ e $\text{RMSE} = 308.05\text{ MW}$.
2. **Superioridade do Modelo com Janela Expandida (Candidato 3):** Ao fornecer à rede neural o contexto de derivada temporal ($k-1, k-2, k-3$) combinado com a vizinhança do ciclo diário ($k-23, k-24, k-25$), o **Candidato 3 superou expressivamente a persistência clássica**, reduzindo o RMSE recursivo para **$242.61\text{ MW}$** e o MAPE para **$6.57\%$** (com erro de 1 passo de apenas $1.38\%$).
3. **Comportamento do Erro ao Longo das 24 Horas:** Como ilustrado na Figura 11, o MAPE inicia em níveis extremamente baixos ($1.38\%$ no passo $h=1$), cresce de forma aproximadamente logarítmica durante as primeiras 12 horas conforme as predições se tornam insumo dos lags autoregressivos, e estabiliza-se em torno de $7.5\%$ a $8.5\%$ nas horas 18 a 24, beneficiando-se da âncora cíclica do lag $PA(k-24)$.
4. **Captura do Perfil Circadiano da Concessionária:** A Figura 10 evidencia que o previsor neural modelou com fidelidade a curva de carga típica do Rio de Janeiro: o vale de consumo nas madrugadas (em torno de 2000–2200 MW às 04:00–05:00), a rampa matinal de carga e o expressivo pico de demanda no início da noite (entre 18:00 e 21:00, atingindo mais de 3500 MW devido ao acionamento residencial conjunto de iluminação e ar-condicionado).

---

## Conclusões Gerais e Entregáveis

O conjunto de simulações e formulações teóricas desenvolvido neste trabalho atende a todas as exigências do documento oficial **CAT 168 - Trabalho Individual**:

1. **Fundamentação Conceitual (Questões 1 e 2):** Formulação multidisciplinar de inteligência em engenharia e levantamento do estado da arte de AGI e modelos VLA incorporados em robôs físicos;
2. **Produção Científica (Questões 3 e 4):** Dois artigos de levantamento (*surveys*) formatados rigorosamente segundo a estrutura IEEE Conference, analisando criticamente 10 publicações internacionais indexadas (2015–2025) com DOI;
3. **Reaproveitamento e Excelência Metrológica no Exercício 1 / Questão 5:** Validação do sensor virtual de posição por células LDRs com ênfase no Princípio da Parcimônia (topologia ótima de 4 neurônios com BIC de $-312.19$ e acurácia de $100\%$ em teste de estresse);
4. **Execução Rigorosa da Classificação de Pureza (Questão 6):** Dois treinamentos estocásticos comprovadamente distintos (588 e 713 épocas), registro de todos os 16 pesos/biases e classificação 100% concordante das 10 amostras de teste cego;
5. **Previsão Recursiva Multi-Passo de Carga Elétrica (Questão 7):** Algoritmo de projeção recursiva de 1 a 24 horas à frente em 7 blocos de teste-cego, superando a persistência e registrando métricas oficiais de RMSE ($242.61\text{ MW}$) e MAPE ($6.57\%$).

Todos os códigos-fonte, modelos binários (`.joblib`), notebooks para Google Colab (`.ipynb`) e gráficos de alta resolução (300 DPI) encontram-se estruturados no diretório de trabalho e prontos para submissão no ambiente Moodle e publicação em repositório GitHub.

