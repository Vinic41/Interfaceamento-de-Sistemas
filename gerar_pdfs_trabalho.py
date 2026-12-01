"""
================================================================================
GERADOR DE PDFs FORMATADOS DO TRABALHO INDIVIDUAL (CAT 168)
================================================================================
Gera os seguintes arquivos PDF via Google Chrome Headless:
  1. Trabalho Individual/artigo_survey_ieee1451.pdf   (Padrão IEEE A4, 2 colunas)
  2. Trabalho Individual/artigo_survey_soft_sensors.pdf (Padrão IEEE A4, 2 colunas)
  3. RELATORIO_TRABALHO_INDIVIDUAL.pdf                (Relatório completo Q1–Q7)

COMO USAR:
  python3 gerar_pdfs_trabalho.py
================================================================================
"""

import html
import os
import re
import subprocess
import tempfile

# Reaproveitar os dados oficiais dos artigos já definidos em gerar_artigos_docx.py
import gerar_artigos_docx as gdoc


CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def html_para_pdf(html_str: str, pdf_path: str) -> None:
    """Renderiza uma string HTML em PDF A4 usando Google Chrome Headless."""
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
            raise RuntimeError(f"Falha ao gerar PDF {pdf_path}: {res.stderr}")
        print(f"PDF gerado com sucesso: {pdf_path} ({os.path.getsize(pdf_path):,} bytes)")
    finally:
        if os.path.exists(tmp_html):
            os.remove(tmp_html)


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


def latex_para_html(expr: str) -> str:
    """Converte expressões LaTeX comuns em HTML limpo com Unicode, <sub> e <sup>."""
    s = expr
    repls = [
        (r"\left(", "("), (r"\right)", ")"),
        (r"\left|", "|"), (r"\right|", "|"),
        (r"\rightarrow", "→"), (r"\approx", "≈"), (r"\pm", "±"),
        (r"\le", "≤"), (r"\ge", "≥"), (r"\cdot", "·"), (r"\dots", "…"),
        (r"\%", "%"), (r"\mathbb{R}", "ℝ"), (r"\pi", "π"),
        (r"\sigma", "σ"), (r"\alpha", "α"), (r"\beta", "β"), (r"\eta", "η"),
        (r"\ln", "ln"), (r"\tanh", "tanh"), (r"\{", "{"), (r"\}", "}"),
    ]
    for k, v in repls:
        s = s.replace(k, v)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"<strong>\1</strong>", s)
    s = re.sub(r"\\widehat\{([^}]*)\}", r"\1&#770;", s)
    s = re.sub(r"\\hat\{([^}]*)\}", r"\1&#770;", s)
    s = re.sub(r"\\sum_\{([^}]*)\}\^\{([^}]*)\}", r"∑<sub>\1</sub><sup>\2</sup>", s)
    s = re.sub(r"\\sum_\{([^}]*)\}\^([A-Za-z0-9]+)", r"∑<sub>\1</sub><sup>\2</sup>", s)
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"(\1) / (\2)", s)
    s = re.sub(r"\\sqrt\{([^}]*)\}", r"√[\1]", s)
    s = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"_([A-Za-z0-9]+)", r"<sub>\1</sub>", s)
    s = re.sub(r"\^([A-Za-z0-9]+)", r"<sup>\1</sup>", s)
    return s


def formatar_inline_md(text: str, base_dir: str = ".") -> str:
    """Converte imagens, negrito, itálico, código inline, links e fórmulas LaTeX para HTML."""
    escaped = html.escape(text)
    # Imagens Markdown ![alt](src)
    def repl_img(m):
        alt, src = m.group(1), m.group(2)
        abs_src = os.path.abspath(os.path.join(base_dir, src))
        return f"<figure class='inline-fig'><img src='file://{abs_src}' alt='{alt}'></figure>"
    escaped = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", repl_img, escaped)
    # Código inline
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    # Links [texto](url)
    escaped = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"<a href='\2'>\1</a>", escaped)
    # Fórmulas inline $...$
    escaped = re.sub(r"\$([^$]+)\$", lambda m: f"<span class='math'>{latex_para_html(m.group(1))}</span>", escaped)
    # Expressões LaTeX soltas fora de $...$ (ex.: \widehat{PA}, \text{...}, _{...})
    if "\\" in escaped or "_{" in escaped or "^{" in escaped:
        escaped = latex_para_html(escaped)
    # Negrito **texto** (non-greedy para suportar itálico/código interno)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    # Itálico *texto*
    escaped = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<em>\1</em>", escaped)
    return escaped


def markdown_para_html_relatorio(md_text: str, base_dir: str) -> str:
    """Converte RELATORIO_TRABALHO_INDIVIDUAL.md para HTML acadêmico A4 bem formatado."""
    lines = md_text.splitlines()
    out = []
    i = 0
    in_code = False
    code_buf = []
    in_ul = False
    in_ol = False

    def fmt(txt: str) -> str:
        return formatar_inline_md(txt, base_dir)

    def close_lists():
        nonlocal in_ul, in_ol
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if in_ol:
            out.append("</ol>")
            in_ol = False

    while i < len(lines):
        line = lines[i]

        # Blocos de código ```
        if line.strip().startswith("```"):
            close_lists()
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                out.append("<pre><code>" + html.escape("\n".join(code_buf)) + "</code></pre>")
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        stripped = line.strip()

        # Linha vazia
        if not stripped:
            close_lists()
            i += 1
            continue

        # Regra horizontal
        if stripped == "---":
            close_lists()
            out.append("<hr>")
            i += 1
            continue

        # Títulos
        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            close_lists()
            lvl = len(m_h.group(1))
            out.append(f"<h{lvl}>{fmt(m_h.group(2))}</h{lvl}>")
            i += 1
            continue

        # Display math $$...$$
        if stripped.startswith("$$") and stripped.endswith("$$") and len(stripped) > 4:
            close_lists()
            expr = stripped[2:-2].strip()
            out.append(f"<div class='math-block'>{latex_para_html(html.escape(expr))}</div>")
            i += 1
            continue

        # Imagem isolada ![alt](src) opcionalmente seguida por legenda na mesma linha
        if stripped.startswith("!["):
            close_lists()
            out.append(fmt(stripped))
            i += 1
            continue

        if stripped.startswith(">"):
            close_lists()
            quote_lines = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append("<blockquote>" + "<br>".join(fmt(q) for q in quote_lines) + "</blockquote>")
            continue

        # Tabelas Markdown
        if stripped.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            close_lists()
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2  # pular cabeçalho e separador
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            t_html = ["<table><thead><tr>"]
            for h_cell in headers:
                t_html.append(f"<th>{fmt(h_cell)}</th>")
            t_html.append("</tr></thead><tbody>")
            for row in rows:
                t_html.append("<tr>")
                for cell in row:
                    t_html.append(f"<td>{fmt(cell)}</td>")
                t_html.append("</tr>")
            t_html.append("</tbody></table>")
            out.append("".join(t_html))
            continue

        # Lista não ordenada
        m_ul = re.match(r"^[\*\-]\s+(.*)$", stripped)
        if m_ul:
            if in_ol:
                out.append("</ol>")
                in_ol = False
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{fmt(m_ul.group(1))}</li>")
            i += 1
            continue

        # Lista ordenada
        m_ol = re.match(r"^\d+\.\s+(.*)$", stripped)
        if m_ol:
            if in_ul:
                out.append("</ul>")
                in_ul = False
            if not in_ol:
                out.append("<ol>")
                in_ol = True
            out.append(f"<li>{fmt(m_ol.group(1))}</li>")
            i += 1
            continue

        # Parágrafo comum
        close_lists()
        para_lines = [stripped]
        i += 1
        while i < len(lines):
            nxt = lines[i].strip()
            if not nxt or nxt.startswith("#") or nxt.startswith("|") or nxt.startswith("```") or nxt.startswith(">") or nxt.startswith("![") or nxt == "---" or re.match(r"^[\*\-]\s+", nxt) or re.match(r"^\d+\.\s+", nxt):
                break
            para_lines.append(nxt)
            i += 1
        out.append(f"<p>{fmt(' '.join(para_lines))}</p>")

    close_lists()

    return f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<title>CAT 168 — Relatório do Trabalho Individual</title>
<style>
  @page {{
    size: A4;
    margin: 20mm 18mm 20mm 18mm;
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 10pt;
    line-height: 1.48;
    color: #1a202c;
    margin: 0;
  }}
  h1 {{
    font-size: 18pt;
    color: #0f2942;
    border-bottom: 2px solid #1e4e79;
    padding-bottom: 6pt;
    margin: 0 0 10pt 0;
  }}
  h2 {{
    font-size: 13.5pt;
    color: #1e4e79;
    margin: 16pt 0 6pt 0;
    border-bottom: 1px solid #cbd5e0;
    padding-bottom: 3pt;
    break-after: avoid;
  }}
  h3 {{
    font-size: 11pt;
    color: #2c5282;
    margin: 11pt 0 4pt 0;
    break-after: avoid;
  }}
  h4 {{
    font-size: 10pt;
    color: #2d3748;
    margin: 8pt 0 3pt 0;
    break-after: avoid;
  }}
  p {{
    margin: 0 0 6pt 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 0 0 7pt 0;
    padding-left: 18pt;
  }}
  li {{
    margin-bottom: 3pt;
    text-align: justify;
  }}
  hr {{
    border: none;
    border-top: 1px solid #e2e8f0;
    margin: 12pt 0;
  }}
  blockquote {{
    border-left: 3px solid #2b6cb0;
    background: #f7fafc;
    padding: 6pt 10pt;
    margin: 6pt 0;
    color: #2d3748;
  }}
  pre {{
    background: #f7fafc;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    padding: 7pt 9pt;
    font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 8.2pt;
    line-height: 1.35;
    white-space: pre-wrap;
    word-break: break-word;
    break-inside: avoid;
  }}
  code {{
    font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    font-size: 8.8pt;
    background: #edf2f7;
    padding: 1pt 3pt;
    border-radius: 3px;
  }}
  pre code {{
    background: transparent;
    padding: 0;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8pt 0 10pt 0;
    font-size: 8.5pt;
    break-inside: avoid;
  }}
  th, td {{
    border: 1px solid #cbd5e0;
    padding: 4pt 6pt;
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: #1e4e79;
    color: #ffffff;
    font-weight: 600;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  .math {{
    font-family: "Times New Roman", Georgia, serif;
    font-style: italic;
  }}
  .math-block {{
    font-family: "Times New Roman", Georgia, serif;
    font-style: italic;
    text-align: center;
    background: #f8fafc;
    padding: 6pt;
    margin: 6pt 0;
    border-radius: 4px;
  }}
  a {{
    color: #2b6cb0;
    text-decoration: none;
  }}
  .fig-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10pt;
  }}
  figure.inline-fig {{
    margin: 8pt auto;
    padding: 4pt;
    border: 1px solid #e2e8f0;
    border-radius: 4px;
    break-inside: avoid;
    text-align: center;
    max-width: 92%;
  }}
  figure img {{
    max-width: 100%;
    max-height: 290pt;
    height: auto;
  }}
</style>
</head>
<body>
  {''.join(out)}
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

    # 3. PDF do Relatório Completo (Q1–Q7)
    with open("RELATORIO_TRABALHO_INDIVIDUAL.md", "r", encoding="utf-8") as f:
        md_relatorio = f.read()
    html_rel = markdown_para_html_relatorio(md_relatorio, os.getcwd())
    html_para_pdf(html_rel, "RELATORIO_TRABALHO_INDIVIDUAL.pdf")
