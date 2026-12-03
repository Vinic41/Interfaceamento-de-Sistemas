"""
================================================================================
GERADOR DE PDFs FORMATADOS DO TRABALHO INDIVIDUAL (CAT 168)
================================================================================
Gera os arquivos em PDF (e delega os relatórios formais UFOP ao módulo
gerar_relatorios_ufop.py para manter fonte única da verdade):
  1. Trabalho Individual/artigo_survey_ieee1451.pdf   (Padrão IEEE A4, 2 colunas)
  2. Trabalho Individual/artigo_survey_soft_sensors.pdf (Padrão IEEE A4, 2 colunas)
  3. RELATORIO_TRABALHO_INDIVIDUAL.docx / .pdf        (Padrão formal UFOP/ABNT)
  4. RELATORIO_TECNICO.pdf                              (Padrão formal UFOP/ABNT)

COMO USAR:
  python3 gerar_pdfs_trabalho.py
================================================================================
"""

import html
import os

# Reaproveitar os dados oficiais dos artigos e o gerador formal UFOP
import gerar_artigos_docx as gdoc
from gerar_relatorios_ufop import _html_para_pdf as html_para_pdf, gerar_todos_relatorios_ufop


def construir_html_ieee(title: str, authors: str, abstract: str, keywords: str, sections, references) -> str:
    """Gera HTML/CSS fiel ao padrão IEEE Conference A4 (cabeçalho 1 coluna, corpo 2 colunas)."""
    sec_html = []
    for sec_title, paras in sections:
        sec_html.append(f"<h2>{html.escape(sec_title)}</h2>")
        for p in paras:
            sec_html.append(f"<p class='body'>{html.escape(p)}</p>")

    ref_html = []
    for r in references:
        ref_html.append(f"<p class='ref'>{html.escape(r)}</p>")

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  @page {{
    size: A4;
    margin: 19mm 16mm 24mm 16mm;
  }}
  body {{
    font-family: "Times New Roman", Times, Georgia, serif;
    color: #111;
    margin: 0;
    padding: 0;
    line-height: 1.25;
  }}
  .header {{
    text-align: center;
    margin-bottom: 14pt;
  }}
  h1.title {{
    font-size: 20pt;
    font-weight: normal;
    line-height: 1.18;
    margin: 0 0 8pt 0;
  }}
  .authors {{
    font-size: 10.5pt;
    font-style: italic;
    margin: 0;
  }}
  .two-col {{
    column-count: 2;
    column-gap: 6.5mm;
    text-align: justify;
    font-size: 10pt;
  }}
  .abstract, .keywords {{
    font-size: 9pt;
    font-weight: bold;
    line-height: 1.25;
    margin: 0 0 7pt 0;
    text-indent: 1em;
  }}
  .keywords {{
    margin-bottom: 10pt;
  }}
  .label {{
    font-style: italic;
  }}
  h2 {{
    font-size: 10pt;
    font-weight: normal;
    text-transform: uppercase;
    text-align: center;
    letter-spacing: 0.3pt;
    margin: 10pt 0 5pt 0;
    break-after: avoid;
  }}
  p.body {{
    margin: 0 0 5pt 0;
    text-indent: 1.2em;
    font-size: 10pt;
    line-height: 1.22;
    hyphens: auto;
  }}
  p.ref {{
    font-size: 8.5pt;
    line-height: 1.22;
    margin: 0 0 4pt 0;
    padding-left: 1.5em;
    text-indent: -1.5em;
    text-align: justify;
  }}
</style>
</head>
<body>
  <div class="header">
    <h1 class="title">{html.escape(title)}</h1>
    <p class="authors">{html.escape(authors)}</p>
  </div>
  <div class="two-col">
    <p class="abstract"><span class="label">Abstract—</span>{html.escape(abstract)}</p>
    <p class="keywords"><span class="label">Keywords—</span>{html.escape(keywords)}</p>
    {''.join(sec_html)}
    <h2>REFERÊNCIAS</h2>
    {''.join(ref_html)}
  </div>
</body>
</html>"""


if __name__ == "__main__":
    # 1. PDF do Survey IEEE 1451 (Q3)
    html_q3 = construir_html_ieee(
        gdoc.titulo_q3, gdoc.autores_q3, gdoc.abstract_q3,
        gdoc.keywords_q3, gdoc.sections_q3, gdoc.referencias_q3
    )
    html_para_pdf(html_q3, os.path.join("Trabalho Individual", "artigo_survey_ieee1451.pdf"))

    # 2. PDF do Survey Soft Sensors (Q4)
    html_q4 = construir_html_ieee(
        gdoc.titulo_q4, gdoc.autores_q4, gdoc.abstract_q4,
        gdoc.keywords_q4, gdoc.sections_q4, gdoc.referencias_q4
    )
    html_para_pdf(html_q4, os.path.join("Trabalho Individual", "artigo_survey_soft_sensors.pdf"))

    # 3. Relatórios Formais Padrão UFOP (RELATORIO_TRABALHO_INDIVIDUAL .docx/.pdf e RELATORIO_TECNICO.pdf)
    gerar_todos_relatorios_ufop(os.getcwd())
