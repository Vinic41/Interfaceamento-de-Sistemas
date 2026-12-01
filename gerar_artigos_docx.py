"""
================================================================================
GERADOR DOS ARTIGOS SURVEY EM FORMATO WORD (.DOCX) - PADRÃO IEEE
================================================================================
Gera os arquivos:
  - Trabalho Individual/artigo_survey_ieee1451.docx   (Questão 3)
  - Trabalho Individual/artigo_survey_soft_sensors.docx (Questão 4)
a partir do template oficial 'conference-template-a4.docx', utilizando as
referências reais fornecidas na pasta 'artigos/'.

COMO ALTERAR OU CORRIGIR TEXTOS:
  1. Edite diretamente as variáveis 'titulo_q3/q4', 'autores_q3/q4', 'abstract_q3/q4',
     'keywords_q3/q4', 'sections_q3/q4' ou 'referencias_q3/q4' abaixo.
  2. Execute novamente: python3 gerar_artigos_docx.py
  3. Os arquivos .docx preservam o layout de 2 colunas e margens do template.
================================================================================
"""

import zipfile
import os
import re


def gerar_docx_ieee(template_path, output_path, title, authors, abstract, keywords, sections, references):
    """
    Lê o XML interno do template Word (.docx), preserva o layout IEEE A4:
      - Seção 1 (1 coluna): Título (estilo 'papertitle') e Autores (estilo 'Author')
      - Seção 2 (2 colunas): Abstract, Keywords, Seções (estilo 'Heading' + 'BodyText') e Referências ('references')
    """
    with zipfile.ZipFile(template_path, 'r') as zin:
        xml_content = zin.read('word/document.xml').decode('utf-8')

        # Extrair todos os <w:sectPr> do template original:
        #   sect_prs[0] = cabeçalho em 1 coluna
        #   sect_prs[3] = corpo IEEE em 2 colunas (continuous)
        sect_prs = re.findall(r'<w:sectPr.*?</w:sectPr>', xml_content, re.DOTALL)
        sect_1col = sect_prs[0] if len(sect_prs) >= 1 else '<w:sectPr><w:pgSz w:w="11900" w:h="16840"/><w:cols w:space="720"/></w:sectPr>'
        sect_2col = sect_prs[3] if len(sect_prs) >= 4 else sect_prs[-1]

        body_parts = []

        def esc(text):
            return text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

        def p(text, style='BodyText', bold=False, italic=False, center=False, justify=False, sz=None, space_before=None, space_after=None, first_line=None, hanging=None):
            """Cria um parágrafo OpenXML com estilo IEEE e formatação explícita em Times New Roman."""
            s_xml = f'<w:pStyle w:val="{style}"/>' if style else ''
            jc_val = 'center' if center else ('both' if justify else None)
            jc_xml = f'<w:jc w:val="{jc_val}"/>' if jc_val else ''

            sp_attrs = []
            if space_before is not None:
                sp_attrs.append(f'w:before="{space_before}"')
            if space_after is not None:
                sp_attrs.append(f'w:after="{space_after}"')
            sp_xml = f'<w:spacing {" ".join(sp_attrs)}/>' if sp_attrs else ''

            ind_attrs = []
            if first_line is not None:
                ind_attrs.append(f'w:firstLine="{first_line}"')
            if hanging is not None:
                ind_attrs.append(f'w:hanging="{hanging}"')
            ind_xml = f'<w:ind {" ".join(ind_attrs)}/>' if ind_attrs else ''

            b_xml = '<w:b/><w:bCs/>' if bold else ''
            i_xml = '<w:i/><w:iCs/>' if italic else ''
            sz_xml = f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>' if sz else ''
            font_xml = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'

            return (
                f'<w:p><w:pPr>{s_xml}{sp_xml}{ind_xml}{jc_xml}</w:pPr>'
                f'<w:r><w:rPr>{font_xml}{b_xml}{i_xml}{sz_xml}</w:rPr>'
                f'<w:t xml:space="preserve">{esc(text)}</w:t></w:r></w:p>'
            )

        def p_prefix_bold(prefix, text, style='Abstract', italic_prefix=True, sz=18):
            """Cria parágrafo com prefixo em negrito/itálico (ex.: Abstract—, Keywords—)."""
            font_xml = '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
            sz_xml = f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
            pi = '<w:i/><w:iCs/>' if italic_prefix else ''
            return (
                f'<w:p><w:pPr><w:pStyle w:val="{style}"/><w:jc w:val="both"/><w:ind w:firstLine="272"/><w:spacing w:after="140"/></w:pPr>'
                f'<w:r><w:rPr>{font_xml}<w:b/><w:bCs/>{pi}{sz_xml}</w:rPr><w:t xml:space="preserve">{esc(prefix)}</w:t></w:r>'
                f'<w:r><w:rPr>{font_xml}<w:b/><w:bCs/>{sz_xml}</w:rPr><w:t xml:space="preserve">{esc(text)}</w:t></w:r></w:p>'
            )

        # --- SEÇÃO 1 (1 COLUNA): Título e Autor ---
        body_parts.append(p(title, style='papertitle', center=True, sz=48, space_after=120))
        body_parts.append(p(authors, style='Author', italic=True, center=True, sz=22, space_before=120, space_after=180))
        # Quebra de seção contínua para iniciar o corpo em 2 colunas
        body_parts.append(f'<w:p><w:pPr>{sect_1col}</w:pPr></w:p>')

        # --- SEÇÃO 2 (2 COLUNAS): Abstract, Keywords, Seções e Referências ---
        body_parts.append(p_prefix_bold('Abstract—', abstract, style='Abstract', italic_prefix=True, sz=18))
        body_parts.append(p_prefix_bold('Keywords—', keywords, style='Keywords', italic_prefix=True, sz=18))

        for sec_title, paras in sections:
            body_parts.append(p(sec_title.upper(), style='Heading', bold=False, center=True, sz=20, space_before=200, space_after=80))
            for para in paras:
                body_parts.append(p(para, style='BodyText', justify=True, sz=20, space_after=100, first_line=288))

        body_parts.append(p('REFERÊNCIAS', style='Heading', bold=False, center=True, sz=20, space_before=200, space_after=80))
        for ref in references:
            body_parts.append(p(ref, style='references', justify=True, sz=16, space_after=60, hanging=360))

        new_body = ''.join(body_parts) + sect_2col

        start_body = xml_content.find('<w:body>') + len('<w:body>')
        end_body = xml_content.rfind('</w:body>')
        new_xml = xml_content[:start_body] + new_body + xml_content[end_body:]

        with zipfile.ZipFile(output_path, 'w', compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename == 'word/document.xml':
                    zout.writestr(item, new_xml.encode('utf-8'))
                else:
                    zout.writestr(item, zin.read(item.filename))

    print(f"Artigo gerado com sucesso: {output_path}")


template = os.path.join('Trabalho Individual', 'conference-template-a4.docx')

# ==============================================================================
# QUESTÃO 3: ARTIGO SURVEY IEEE 1451 (5 ARTIGOS REAIS DE 2015–2025 DA PASTA artigos/)
# ==============================================================================
titulo_q3 = "Estado da Arte e Aplicações de Transdutores Inteligentes Baseados na Família de Normas IEEE 1451 (2015–2025): Um Survey"
autores_q3 = "Vinicius Henrique do Carmo Oliveira (Mat. 22.1.1037) — Eng. de Controle e Automação, UFOP | vinicius.carmo@aluno.ufop.edu.br"
abstract_q3 = (
    "A padronização das interfaces entre transdutores físicos e redes de automação industrial é um pilar "
    "da Indústria 4.0 e da Internet das Coisas Industrial (IIoT). A família de normas IEEE 1451 estabeleceu "
    "a arquitetura canônica composta por TIM (Transducer Interface Module), NCAP (Network Capable Application Processor) "
    "e TEDS (Transducer Electronic Data Sheet) para dotar sensores de autoidentificação e interoperabilidade plug-and-play. "
    "Este artigo apresenta um levantamento (survey) de cinco publicações científicas de referência publicadas entre 2015 e 2025, "
    "cobrindo aplicações em grandezas como temperatura, umidade, gases, vibração/acústica e grandezas industriais de processo, "
    "destacando os avanços desde interfaces cabeadas e sem fio até arquiteturas IoT e o padrão colaborativo IEEE P1451.9."
)
keywords_q3 = "IEEE 1451, Smart Transducers, TEDS, Plug-and-Play, IIoT, Monitoramento Acústico-Visual."

sections_q3 = [
    ("I. INTRODUÇÃO", [
        "Sensores analógicos tradicionais demandam condicionamento dedicado, calibração manual em campo e documentação estática, elevando custos de comissionamento em plantas industriais e redes distribuídas.",
        "Para superar a heterogeneidade entre fabricantes, a família de normas IEEE 1451 particiona o transdutor inteligente em dois blocos lógicos: o TIM (Transducer Interface Module), responsável pela aquisição de sinal e armazenamento da folha de dados eletrônica (TEDS), e o NCAP (Network Capable Application Processor), que realiza a ponte de comunicação com a rede.",
        "Entre 2015 e 2025, a literatura consolidou o padrão desde levantamentos de estado da arte e arquiteturas IoT plug-and-play até módulos industriais dedicados e sistemas colaborativos multimodais de borda."
    ]),
    ("II. ANÁLISE DOS 5 ARTIGOS SELECIONADOS (2015–2025)", [
        "1) Kumar et al. (IEEE Sensors Journal, 2015) [1]: Realizaram um levantamento abrangente sobre o status das aplicações baseadas na família IEEE 1451, analisando implementações para grandezas como temperatura, umidade, pressão e concentração de gases (arranjos de sensores com atuadores de bomba e válvula). Os autores detalharam a arquitetura TIM/NCAP/TEDS nas variantes IEEE 1451.2, 1451.4 (modo misto plug-and-play) e 1451.5 (sem fio), evidenciando a redução no tempo de integração e calibração.",
        "2) Aguiar et al. (IEEE Latin America Transactions, 2020) [2]: Propuseram uma arquitetura IoT Plug-and-Play (PnP) baseada na norma IEEE 1451 abrangendo desde a camada superior de software até os sensores e atuadores físicos em campo (temperatura e grandezas de ambientes inteligentes). Desenvolveram uma ferramenta intuitiva para criação de TEDS que torna a identificação de sensores transparente nos domínios de hardware e software.",
        "3) Pinheiro et al. (Sensors, 2022) [3]: Desenvolveram um módulo físico e de software Plug-and-Play aderente à norma IEEE 1451 voltado especificamente para ambientes industriais (IIoT). O módulo implementado permite descoberta automática de transdutores industriais, leitura padronizada de TEDS e integração direta em sistemas distribuídos de manufatura.",
        "4) Spencer, Torres e Gonçalves (IEEE Sensors Journal, 2025) [4]: Conduziram uma revisão sistemática atualizada sobre as normas IEEE 1451, analisando o crescimento de dispositivos de fabricantes com projetos distintos de hardware e software. Mapearam o estado atual de adoção das subnormas, os desafios pendentes de interoperabilidade, padronização semântica e segurança, e as oportunidades de aplicação na Indústria 4.0.",
        "5) Chen et al. (IEEE Trans. Instrum. Meas., 2025) [5]: Projetaram um sistema colaborativo acústico-visual baseado no projeto de norma IEEE P1451.9 para monitoramento da integridade estrutural de pás de turbinas eólicas offshore. Utilizando processamento em borda (edge computing) nos próprios sensores inteligentes, o módulo acústico extrai nível em dB janelado e taxa de cruzamento por zero (ZCR) do ruído passivo das pás para acionar câmeras inteligentes e calcular a trajetória da ponta da pá."
    ]),
    ("III. DISCUSSÃO COMPARATIVA", [
        "Observa-se uma trajetória evolutiva clara nos cinco trabalhos: parte-se da consolidação clássica do TEDS para grandezas térmicas e químicas (2015), avança-se para a transparência IoT e módulos industriais PnP (2020–2022), e culmina-se em revisões sistemáticas de ecossistemas heterogêneos e sistemas multimodais colaborativos com processamento de borda sob IEEE P1451.9 (2025)."
    ]),
    ("IV. CONCLUSÃO", [
        "A família de normas IEEE 1451 mantém-se altamente relevante no horizonte 2015–2025 ao evoluir do conceito de folha de dados eletrônica para uma base interoperável de sensoriamento inteligente distribuído, IoT industrial e monitoramento colaborativo em borda."
    ])
]

referencias_q3 = [
    "[1] A. Kumar, V. Srivastava, M. K. Singh and G. P. Hancke, 'Current Status of the IEEE 1451 Standard-Based Sensor Applications,' in IEEE Sensors Journal, vol. 15, no. 5, pp. 2505-2513, May 2015, doi: 10.1109/JSEN.2014.2359794.",
    "[2] M. S. Aguiar, F. H. C. Ferreira, E. G. Julio, B. J. Dembogurski, G. S. Semaan and E. F. Silva, 'An IEEE 1451 Standard-Based Plug-and-Play Architecture to Empower the Internet of Things,' in IEEE Latin America Transactions, vol. 18, no. 12, pp. 2047-2054, Dec. 2020.",
    "[3] J. Pinheiro, D. Oliveira, L. Neto, V. H. Pinto and G. Gonçalves, 'Development of an IEEE 1451 Plug-and-Play Module for Smart Transducers in Industrial Environments,' Sensors, vol. 22, no. 20, art. 7880, Oct. 2022, doi: 10.3390/s22207880.",
    "[4] G. Spencer, P. Torres and G. M. Gonçalves, 'A Systematic Review on the IEEE 1451 Standards: Current Status, Challenges, and Opportunities,' in IEEE Sensors Journal, vol. 25, no. 19, pp. 35735-35750, Oct. 2025, doi: 10.1109/JSEN.2025.3601997.",
    "[5] B. Chen, M. Li, Y. Xue, S. Woods and K. B. Lee, 'Collaborative Acoustic-Visual Monitoring for Offshore Wind Turbine Blade Condition Based on IEEE 1451 Standard,' in IEEE Transactions on Instrumentation and Measurement, vol. 74, art. 2531115, 2025."
]

gerar_docx_ieee(
    template,
    os.path.join('Trabalho Individual', 'artigo_survey_ieee1451.docx'),
    titulo_q3, autores_q3, abstract_q3, keywords_q3, sections_q3, referencias_q3
)

# ==============================================================================
# QUESTÃO 4: ARTIGO SURVEY SOFT SENSORS (5 ARTIGOS REAIS DE 2015–2025 DA PASTA artigos/)
# ==============================================================================
titulo_q4 = "Sensores Virtuais (Soft Sensors) Baseados em Inteligência Computacional para Grandezas Industriais (2015–2025): Um Survey"
autores_q4 = "Vinicius Henrique do Carmo Oliveira (Mat. 22.1.1037) — Eng. de Controle e Automação, UFOP | vinicius.carmo@aluno.ufop.edu.br"
abstract_q4 = (
    "Sensores Virtuais (Soft Sensors) são modelos inferenciais dinâmicos empregados na indústria para estimar "
    "variáveis de processo de medição difícil, onerosa ou com elevado atraso laboratorial a partir de grandezas "
    "secundárias facilmente acessíveis em tempo real. Este artigo apresenta um levantamento (survey) de cinco "
    "trabalhos científicos publicados entre 2021 e 2024 que abordam transferibilidade de modelos (transfer learning), "
    "estimação de vazão mássica em mineração, auto-sensoriamento de rigidez e temperatura em ligas com memória de forma, "
    "fusão multissensorial na sinterização e sensoriamento virtual em altos-fornos siderúrgicos."
)
keywords_q4 = "Soft Sensors, Sensores Virtuais, Transfer Learning, Vazão Mássica, Fusão de Dados, Siderurgia."

sections_q4 = [
    ("I. INTRODUÇÃO", [
        "Em processos industriais contínuos — como mineração, siderurgia, sinterização e atuadores inteligentes — diversas grandezas críticas (vazão mássica em pontos sem balança, índices de qualidade de sínter, temperatura e teor de silício em alto-forno, rigidez mecânica interna) não dispõem de medição física direta em linha devido ao alto custo, ambiente hostil ou atraso de ensaios offline.",
        "Os Soft Sensors resolvem esse gargalo ao construir modelos computacionais (redes neurais, máquinas de vetores de suporte, aprendizado por transferência e fusão multimodal) que inferem a grandeza alvo em tempo real a partir de variáveis auxiliares como corrente elétrica, torque, velocidade, resistência e imagens de processo."
    ]),
    ("II. ANÁLISE DOS 5 ARTIGOS SELECIONADOS (2015–2025)", [
        "1) Curreri, Patanè e Xibilia (Applied Sciences, 2021) [1]: Apresentaram um survey abrangente sobre a transferibilidade de Soft Sensors (Transfer Learning) em processos industriais. Analisaram como modelos inferenciais dinâmicos treinados em uma planta ou condição operacional podem ser transferidos para novos cenários com escassez de dados rotulados, preservando o desempenho de controle e monitoramento em tempo real.",
        "2) Sobreira et al. (IEEE Trans. Instrum. Meas., 2023) [2]: Desenvolveram um sensor virtual dirigido por dados para estimar a vazão mássica de minério de ferro em correias transportadoras desprovidas de balança integradora física. O modelo utiliza medições de corrente, torque e velocidade do motor de acionamento e foi embarcado diretamente no Controlador Lógico Programável (CLP) da planta de mineração, validando a operação em campo.",
        "3) Sul, Kaliaperumal e Choi (Sensors, 2023) [3]: Projetaram um sensor virtual inferencial para auto-sensoriamento (self-sensing) de atuação com rigidez variável em molas de liga com memória de forma (SMA). Utilizando regressão não linear e Support Vector Machine Regression (SVR) a partir da variação da resistência elétrica sob efeito Joule, estimaram grandezas mecânicas e térmicas internas sem sensores físicos adicionais.",
        "4) Li et al. (Sensors, 2023) [4]: Propuseram um modelo de Soft Sensor para predição online do índice de qualidade do processo de sinterização baseado em fusão de dados multissensoriais. Para superar a baixa frequência e o atraso das análises laboratoriais offline, integraram variáveis convencionais de processo com extração de características de vídeos capturados por câmeras industriais.",
        "5) Yan et al. (ACS Omega, 2024) [5]: Realizaram um survey completo sobre sensores virtuais dirigidos por dados em sistemas de redução de ferro (altos-fornos siderúrgicos), onde condições térmicas extremas impedem medições contínuas. Revisaram métodos de estimação de temperatura do ferro-gusa, teor de silício [Si] e composição gasosa, discutindo extração de características, adaptação a desvios (drift) e oportunidades futuras."
    ]),
    ("III. DISCUSSÃO COMPARATIVA", [
        "Os cinco estudos demonstram a maturidade prática dos Soft Sensors em ambientes industriais severos: desde a implantação embarcada em CLP para vazão mássica na mineração e a fusão com visão computacional na sinterização, até técnicas avançadas de Transfer Learning para generalização entre plantas."
    ]),
    ("IV. CONCLUSÃO", [
        "Os Sensores Virtuais consolidaram-se como substitutos econômicos e confiáveis de instrumentação física onerosa, viabilizando monitoramento contínuo em tempo real, proteção de ativos e controle avançado em plantas industriais complexas."
    ])
]

referencias_q4 = [
    "[1] F. Curreri, L. Patanè and M. G. Xibilia, 'Soft Sensor Transferability: A Survey,' Applied Sciences, vol. 11, no. 16, art. 7710, Aug. 2021, doi: 10.3390/app11167710.",
    "[2] S. G. A. Sobreira, P. H. Gomes, G. Rocha Filho and G. Pessin, 'Data-Driven Soft Sensor for Mass Flow Estimation,' in IEEE Transactions on Instrumentation and Measurement, vol. 72, art. 2515309, 2023, doi: 10.1109/TIM.2023.3273658.",
    "[3] B. B. Sul, D. Kaliaperumal and S.-B. Choi, 'Self-Sensing Variable Stiffness Actuation of Shape Memory Coil by an Inferential Soft Sensor,' Sensors, vol. 23, no. 5, art. 2442, Feb. 2023, doi: 10.3390/s23052442.",
    "[4] Y. Li, Y. Jiang, Z. Shi and C. Yang, 'A Soft Sensor Model of Sintering Process Quality Index Based on Multi-Source Data Fusion,' Sensors, vol. 23, no. 10, art. 4954, May 2023, doi: 10.3390/s23104954.",
    "[5] F. Yan, L. Kong, Y. Li, H. Zhang, C. Yang and L. Chai, 'A Survey of Data-Driven Soft Sensing in Ironmaking System: Research Status and Opportunities,' ACS Omega, vol. 9, pp. 25539-25554, 2024, doi: 10.1021/acsomega.4c01254."
]

gerar_docx_ieee(
    template,
    os.path.join('Trabalho Individual', 'artigo_survey_soft_sensors.docx'),
    titulo_q4, autores_q4, abstract_q4, keywords_q4, sections_q4, referencias_q4
)
