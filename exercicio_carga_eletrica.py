"""
================================================================================
EXERCÍCIO 7 (TRABALHO INDIVIDUAL): PREVISOR NEURAL DE CARGA ELÉTRICA
================================================================================
Disciplina : Interfaceamento / Redes Neurais Artificiais (CAT 168)
Problema   : Previsão de demanda horária de Potência Ativa (PA em MW)
Concessão  : Distribuidora de Energia Elétrica do Rio de Janeiro
Entradas   : Lags temporais autorregressivos: PA(k-1), PA(k-2), PA(k-24) (+ variantes)
Horizonte  : Previsão recursiva multi-passo de 1 a 24 passos à frente (1 a 24 h)
Métricas   : Root Mean Squared Error (RMSE) e Mean Absolute Percentage Error (MAPE)
Protocolo  : Testes-cegos (Blind Test) temporais com modelos candidatos

COMO ALTERAR / CORRIGIR PARÂMETROS RAPIDAMENTE:
  Edite as constantes na seção "CONFIGURAÇÕES GERAIS" logo abaixo (ex.: número de
  dias no teste-cego, passos recursivos, lista de modelos candidatos, lags).
================================================================================
"""

import os
import sys
import time
try:
    import resource
except ImportError:
    resource = None

import joblib
import numpy as np
import openpyxl
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_percentage_error

# ==============================================================================
# CONFIGURAÇÕES GERAIS (EDITE AQUI PARA TESTAR NOVOS CENÁRIOS)
# ==============================================================================
DIAS_TESTE_CEGO = 7       # Quantidade de dias finais isolados para teste-cego (7 * 24 = 168 h)
PASSOS_RECURSIVOS = 24    # Horizonte de previsão recursiva à frente (1 a 24 horas)
MAX_ITER_LBFGS = 2500     # Máximo de iterações do otimizador L-BFGS
SEMENTE_ALEATORIA = 42    # Semente fixa para reprodutibilidade dos experimentos

# Lista de modelos candidatos: (Nome descritivo, lista de lags, neurônios ocultos)
CANDIDATOS_CONFIG = [
    ("Candidato 1: PMC Mínimo (Lags 1, 2, 24 | 6 neurônios)", [1, 2, 24], 6),
    ("Candidato 2: PMC Mínimo (Lags 1, 2, 24 | 10 neurônios)", [1, 2, 24], 10),
    ("Candidato 3: PMC Expandido (Lags 1, 2, 3, 23, 24, 25 | 10 neurônios)", [1, 2, 3, 23, 24, 25], 10),
    ("Candidato 4: PMC Expandido (Lags 1, 2, 3, 23, 24, 25 | 15 neurônios)", [1, 2, 3, 23, 24, 25], 15),
]

# Configuração estética padronizada para os gráficos científicos
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

# Garantir existência dos diretórios de saída
os.makedirs('graficos', exist_ok=True)
os.makedirs('modelos', exist_ok=True)


# ==============================================================================
# 1. UTILITÁRIOS DE TELEMETRIA
# ==============================================================================

def obter_rss_mb() -> float:
    """Retorna o uso de memória residente (RSS) do processo atual em Megabytes."""
    if resource is not None and sys.platform != 'win32':
        rusage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rusage / (1024.0 * 1024.0) if sys.platform == 'darwin' else rusage / 1024.0
    return 0.0


# ==============================================================================
# 2. CARREGAMENTO DA SÉRIE TEMPORAL DE CARGA ELÉTRICA
# ==============================================================================

def carregar_dados_carga(caminho: str = None) -> np.ndarray:
    """
    Carrega a série temporal horária de Potência Ativa (PA em MW) de carga_eletrica.xlsx.
    Procura automaticamente na pasta 'Trabalho Individual/Carga Elétrica' (com e sem acento)
    ou na raiz do projeto.
    """
    candidatos = [
        caminho,
        os.path.join('Trabalho Individual', 'Carga Elétrica', 'carga_eletrica.xlsx'),  # NFD (macOS)
        os.path.join('Trabalho Individual', 'Carga Elétrica', 'carga_eletrica.xlsx'),  # NFC
        'carga_eletrica.xlsx'
    ]
    caminho_valido = next((c for c in candidatos if c and os.path.isfile(c)), None)
    if not caminho_valido:
        raise FileNotFoundError(f"Arquivo carga_eletrica.xlsx não encontrado em: {candidatos}")

    wb = openpyxl.load_workbook(caminho_valido, data_only=True)
    sheet = wb['carga_eletrica']
    valores = [sheet.cell(r, 1).value for r in range(2, sheet.max_row + 1)]
    serie = np.array([float(v) for v in valores if v is not None], dtype=float)
    return serie


# ==============================================================================
# 3. ENGENHARIA DE ATRIBUTOS E PREVISÃO RECURSIVA MULTI-PASSO
# ==============================================================================

def criar_matriz_lags(serie: np.ndarray, lags: list):
    """
    Constrói a matriz de atributos autoregressivos X e o vetor alvo y.
    Para cada instante k >= max(lags):
      X[i] = [PA(k - lag) for lag in lags]
      y[i] = PA(k)
    """
    max_lag = max(lags)
    X, y = [], []
    for k in range(max_lag, len(serie)):
        X.append([serie[k - lag] for lag in lags])
        y.append(serie[k])
    return np.array(X), np.array(y), max_lag


def previsao_recursiva_24_passos(modelo, scaler_X, scaler_y, historico_inicial: list,
                                 lags: list, passos: int = PASSOS_RECURSIVOS):
    """
    Executa a previsão autoregressiva recursiva de 1 a 'passos' (24) horas à frente.
    - No passo h=1: utiliza exclusivamente medições reais conhecidas do histórico.
    - Nos passos h=2..24: realimenta recursivamente as próprias previsões do modelo
      no final de 'hist' para compor os lags futuros desconhecidos (ex: k-1, k-2).
    """
    hist = list(historico_inicial)
    previsoes = []

    for _ in range(passos):
        # Monta o vetor de entrada usando os últimos índices correspondentes aos lags
        vetor_entrada = np.array([[hist[-lag] for lag in lags]])
        vetor_s = scaler_X.transform(vetor_entrada)
        pred_norm = modelo.predict(vetor_s)
        pred_mw = scaler_y.inverse_transform(pred_norm.reshape(-1, 1))[0, 0]

        previsoes.append(pred_mw)
        hist.append(pred_mw)  # Realimentação recursiva dinâmica

    return np.array(previsoes)


# ==============================================================================
# 4. AVALIAÇÃO DE PREVISORES CANDIDATOS EM TESTE-CEGO
# ==============================================================================

def treinar_e_avaliar_candidato(nome: str, lags: list, hidden_size: int,
                                serie_treino: np.ndarray, serie_completa: np.ndarray,
                                n_dias_teste: int = DIAS_TESTE_CEGO,
                                max_iter: int = MAX_ITER_LBFGS):
    """
    Treina o modelo PMC apenas com 'serie_treino' (sem vazamento temporal) e realiza
    o teste-cego recursivo em 'n_dias_teste' janelas consecutivas de 24 horas.
    """
    X_tr, y_tr, _ = criar_matriz_lags(serie_treino, lags)

    # Normalização ajustada EXCLUSIVAMENTE nos dados de treinamento
    scaler_X = StandardScaler().fit(X_tr)
    scaler_y = StandardScaler().fit(y_tr.reshape(-1, 1))

    X_tr_s = scaler_X.transform(X_tr)
    y_tr_s = scaler_y.transform(y_tr.reshape(-1, 1)).ravel()

    modelo = MLPRegressor(
        hidden_layer_sizes=(hidden_size,),
        activation='tanh',
        solver='lbfgs',
        max_iter=max_iter,
        random_state=SEMENTE_ALEATORIA
    )

    t0 = time.perf_counter()
    modelo.fit(X_tr_s, y_tr_s)
    t_treino = time.perf_counter() - t0

    # --- Avaliação em Teste-Cego (Janelas diárias recursivas de 1 a 24 h) ---
    reais_acumulados = []
    prev_acumuladas = []
    erros_por_passo = [[] for _ in range(PASSOS_RECURSIVOS)]

    idx_inicio_teste = len(serie_treino)
    for dia in range(n_dias_teste):
        t_inicio = idx_inicio_teste + dia * PASSOS_RECURSIVOS
        reais_24 = serie_completa[t_inicio: t_inicio + PASSOS_RECURSIVOS]

        # Histórico disponível estritamente antes do início da janela de previsão
        hist_disp = list(serie_completa[:t_inicio])
        prev_24 = previsao_recursiva_24_passos(
            modelo, scaler_X, scaler_y, hist_disp, lags, passos=PASSOS_RECURSIVOS
        )

        reais_acumulados.extend(reais_24)
        prev_acumuladas.extend(prev_24)

        for p in range(PASSOS_RECURSIVOS):
            erros_por_passo[p].append(abs(reais_24[p] - prev_24[p]) / reais_24[p])

    reais_arr = np.array(reais_acumulados)
    prev_arr = np.array(prev_acumuladas)

    rmse_total = root_mean_squared_error(reais_arr, prev_arr)
    mape_total = mean_absolute_percentage_error(reais_arr, prev_arr) * 100.0

    # --- Avaliação auxiliar 1-passo à frente (sem realimentação de erro) ---
    X_te, y_te, _ = criar_matriz_lags(serie_completa[idx_inicio_teste - max(lags):], lags)
    X_te_s = scaler_X.transform(X_te)
    pred_1step_s = modelo.predict(X_te_s)
    pred_1step = scaler_y.inverse_transform(pred_1step_s.reshape(-1, 1)).ravel()
    rmse_1step = root_mean_squared_error(y_te, pred_1step)
    mape_1step = mean_absolute_percentage_error(y_te, pred_1step) * 100.0

    mape_por_passo = [np.mean(erros_por_passo[p]) * 100.0 for p in range(PASSOS_RECURSIVOS)]

    return {
        'nome': nome,
        'lags': lags,
        'hidden_size': hidden_size,
        'modelo': modelo,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'rmse_1step': rmse_1step,
        'mape_1step': mape_1step,
        'rmse_rec24': rmse_total,
        'mape_rec24': mape_total,
        'mape_por_passo': mape_por_passo,
        'reais_teste': reais_arr,
        'prev_teste': prev_arr,
        'tempo_treino_s': t_treino,
        'iteracoes': modelo.n_iter_
    }


# ==============================================================================
# 5. GERAÇÃO DE FIGURAS CIENTÍFICAS
# ==============================================================================

def plotar_serie_temporal(serie: np.ndarray, split_idx: int):
    """Exibe a série temporal completa com a marcação do particionamento treino / teste-cego."""
    plt.figure(figsize=(14, 4.5))
    tempo = np.arange(len(serie))
    plt.plot(tempo[:split_idx], serie[:split_idx], color='#1f77b4', lw=1.2,
             label=f'Treinamento ({split_idx} h = {split_idx // 24} dias)')
    plt.plot(tempo[split_idx:], serie[split_idx:], color='#d62728', lw=1.5,
             label=f'Teste-Cego Independente ({len(serie) - split_idx} h = {DIAS_TESTE_CEGO} dias)')
    plt.axvline(split_idx, color='black', linestyle='--', lw=1.2, label='Fronteira Temporal (Particionamento Estrito)')
    plt.title('Série Temporal de Carga Elétrica (Potência Ativa - PA em MW) - Concessionária RJ', fontsize=12, fontweight='bold')
    plt.xlabel('Hora de Medição (h)', fontsize=11)
    plt.ylabel('Potência Ativa (MW)', fontsize=11)
    plt.legend(frameon=True, loc='upper right')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    caminho = os.path.join('graficos', 'carga_serie_temporal.png')
    plt.savefig(caminho, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho}")


def plotar_previsao_24h_recursiva(reais_arr: np.ndarray, prev_arr: np.ndarray, nome_modelo: str):
    """Exibe a curva de carga medida vs prevista recursivamente nas 24h e ao longo da semana de teste."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [2, 1.2]})

    # Painel 1: Semana completa de teste
    horas_teste = np.arange(1, len(reais_arr) + 1)
    axes[0].plot(horas_teste, reais_arr, 'o-', color='#1f77b4', markersize=3, lw=1.5,
                 label=r'Potência Medida Real ($PA_{real}$)')
    axes[0].plot(horas_teste, prev_arr, 's--', color='#d62728', markersize=3, lw=1.5,
                 label=f'Previsão Recursiva 1-24h ({nome_modelo})')

    for dia in range(1, DIAS_TESTE_CEGO):
        axes[0].axvline(dia * 24, color='gray', linestyle=':', alpha=0.7)
        axes[0].text(dia * 24 - 12, max(reais_arr) * 0.98, f'Dia {dia}',
                     horizontalalignment='center', fontsize=9, fontweight='bold', color='#555555')
    axes[0].text(DIAS_TESTE_CEGO * 24 - 12, max(reais_arr) * 0.98, f'Dia {DIAS_TESTE_CEGO}',
                 horizontalalignment='center', fontsize=9, fontweight='bold', color='#555555')

    axes[0].set_title(f'Teste-Cego: Previsão Recursiva de 1 a 24 Passos à Frente ao Longo de {DIAS_TESTE_CEGO} Dias',
                      fontsize=12, fontweight='bold')
    axes[0].set_ylabel('Potência Ativa (MW)', fontsize=11)
    axes[0].legend(frameon=True, loc='upper right')
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Painel 2: Zoom no Último Dia de Teste (24 horas)
    horas_24 = np.arange(1, PASSOS_RECURSIVOS + 1)
    reais_ultimo = reais_arr[-PASSOS_RECURSIVOS:]
    prev_ultimo = prev_arr[-PASSOS_RECURSIVOS:]

    axes[1].plot(horas_24, reais_ultimo, 'o-', color='#1f77b4', lw=2, markersize=5, label=f'Real (Dia {DIAS_TESTE_CEGO})')
    axes[1].plot(horas_24, prev_ultimo, 's--', color='#d62728', lw=2, markersize=5, label='Previsão Recursiva 1-24h')
    axes[1].fill_between(horas_24, reais_ultimo, prev_ultimo, color='gray', alpha=0.2, label='Erro Absoluto Residual')
    axes[1].set_title('Detalhamento da Previsão Recursiva no Último Ciclo Diário (24 Horas à Frente)',
                      fontsize=11, fontweight='bold')
    # String raw (r'...') evita SyntaxWarning com '\dots'
    axes[1].set_xlabel(r'Passo de Previsão à Frente ($h = 1, \dots, 24$ horas)', fontsize=11)
    axes[1].set_ylabel('Potência Ativa (MW)', fontsize=11)
    axes[1].set_xticks(horas_24)
    axes[1].legend(frameon=True, loc='lower right')
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    caminho = os.path.join('graficos', 'carga_previsao_24h_recursiva.png')
    plt.savefig(caminho, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho}")


def plotar_perfil_erro_passo(resultados: list):
    """Exibe a evolução do MAPE médio à medida que o horizonte recursivo se afasta (h=1..24)."""
    plt.figure(figsize=(10, 5))
    passos = np.arange(1, PASSOS_RECURSIVOS + 1)

    cores = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    estilos = ['-', '--', '-.', ':']

    for i, res in enumerate(resultados):
        plt.plot(passos, res['mape_por_passo'], color=cores[i % len(cores)],
                 linestyle=estilos[i % len(estilos)], lw=2, marker='o', markersize=4,
                 label=f"{res['nome']} (Média={res['mape_rec24']:.2f}%)")

    plt.title('Evolução do Erro Percentual Médio (MAPE) em Função do Horizonte Recursivo ($h=1..24$)',
              fontsize=12, fontweight='bold')
    plt.xlabel('Horizonte de Previsão à Frente ($h$ horas)', fontsize=11)
    plt.ylabel('MAPE Recursivo Médio (%)', fontsize=11)
    plt.xticks(passos)
    plt.legend(frameon=True, loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    caminho = os.path.join('graficos', 'carga_perfil_erro_passo.png')
    plt.savefig(caminho, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho}")


def plotar_residuos(reais: np.ndarray, previstos: np.ndarray):
    """Análise de dispersão (Real vs Previsto) e distribuição dos resíduos."""
    residuos = reais - previstos
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Painel 1: Dispersão Real vs Previsto
    axes[0].scatter(reais, previstos, color='#1f77b4', alpha=0.7, edgecolor='k', s=40)
    min_v = min(reais.min(), previstos.min()) * 0.98
    max_v = max(reais.max(), previstos.max()) * 1.02
    # String raw (r'...') evita SyntaxWarning com '\hat'
    axes[0].plot([min_v, max_v], [min_v, max_v], 'r--', lw=1.5, label=r'Ajuste Perfeito ($y = \hat{y}$)')
    axes[0].set_title('Dispersão: Potência Real vs Previsão Recursiva', fontsize=11, fontweight='bold')
    axes[0].set_xlabel('Potência Medida Real (MW)', fontsize=10)
    axes[0].set_ylabel('Potência Prevista Recursiva (MW)', fontsize=10)
    axes[0].set_xlim(min_v, max_v)
    axes[0].set_ylim(min_v, max_v)
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Painel 2: Histograma de Resíduos
    axes[1].hist(residuos, bins=25, color='#2ca02c', edgecolor='black', alpha=0.75, density=True)
    axes[1].axvline(0, color='red', linestyle='--', lw=1.5, label='Média Zero Ideal')
    axes[1].axvline(np.mean(residuos), color='blue', linestyle=':', lw=1.5,
                    label=f'Viés Médio = {np.mean(residuos):.1f} MW')
    axes[1].set_title(r'Distribuição de Resíduos $(PA_{real} - PA_{prev})$', fontsize=11, fontweight='bold')
    axes[1].set_xlabel('Erro Residual (MW)', fontsize=10)
    axes[1].set_ylabel('Densidade de Probabilidade', fontsize=10)
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    caminho = os.path.join('graficos', 'carga_residuos_dispersao.png')
    plt.savefig(caminho, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho}")


# ==============================================================================
# 6. EXECUÇÃO PRINCIPAL DO EXERCÍCIO 7
# ==============================================================================

def executar_exercicio_carga():
    print("=" * 80)
    print("CAT 168 - EXERCÍCIO 7: PREVISOR NEURAL DE CARGA ELÉTRICA (1 A 24 PASSOS)")
    print("=" * 80)

    # 1. Carregar série temporal
    serie = carregar_dados_carga()
    print("Série temporal carregada:")
    print(f"  • Total de medições horárias: {len(serie)} h ({len(serie) // 24} dias completos)")
    print(f"  • Faixa de carga observada:   {serie.min():.1f} MW a {serie.max():.1f} MW (Média: {serie.mean():.1f} MW)")

    # 2. Particionamento Temporal Estrito
    n_teste = DIAS_TESTE_CEGO * PASSOS_RECURSIVOS
    idx_split = len(serie) - n_teste
    serie_treino = serie[:idx_split]
    serie_teste = serie[idx_split:]

    print("Particionamento Temporal:")
    print(f"  • Conjunto de Treinamento:    {len(serie_treino)} h ({100 * len(serie_treino) / len(serie):.1f}% da base)")
    print(f"  • Conjunto de Teste-Cego:     {len(serie_teste)} h ({100 * len(serie_teste) / len(serie):.1f}% da base - {DIAS_TESTE_CEGO} dias)")
    print("-" * 80)

    # 3. Baseline de Persistência 24 Horas: PA_previsto(k) = PA(k-24)
    persist_preds = []
    for dia in range(DIAS_TESTE_CEGO):
        t_inicio = idx_split + dia * PASSOS_RECURSIVOS
        persist_preds.extend(serie[t_inicio - 24: t_inicio])
    persist_arr = np.array(persist_preds)
    base_rmse = root_mean_squared_error(serie_teste, persist_arr)
    base_mape = mean_absolute_percentage_error(serie_teste, persist_arr) * 100.0

    # 4. Avaliar Previsores Neurais Candidatos
    print(f"\nTreinando e avaliando modelos candidatos em teste-cego ({DIAS_TESTE_CEGO} ciclos diários recursivos)...")
    resultados = []
    for nome, lags, hidden in CANDIDATOS_CONFIG:
        print(f"  • Treinando {nome}...")
        res = treinar_e_avaliar_candidato(nome, lags, hidden, serie_treino, serie)
        resultados.append(res)
        print(f"    -> 1 Passo:  RMSE = {res['rmse_1step']:.2f} MW | MAPE = {res['mape_1step']:.2f}%")
        print(f"    -> 24h Rec:  RMSE = {res['rmse_rec24']:.2f} MW | MAPE = {res['mape_rec24']:.2f}% (Épocas={res['iteracoes']})")

    # 5. Tabela Comparativa de Desempenho
    print("\n" + "=" * 98)
    print(f"TABELA COMPARATIVA DE DESEMPENHO EM TESTE-CEGO ({DIAS_TESTE_CEGO} DIAS x 24 HORAS RECURSIVAS)")
    print("=" * 98)
    print(f"{'Modelo / Arquitetura':<58} | {'1-Passo RMSE':<12} | {'1-Passo MAPE':<12} | {'24h Rec RMSE':<12} | {'24h Rec MAPE':<12}")
    print("-" * 116)
    print(f"{'Baseline Persistência Diária (PA(k-24))':<58} | {'---':<12} | {'---':<12} | {base_rmse:<12.2f} | {base_mape:<11.2f}%")
    for r in resultados:
        print(f"{r['nome']:<58} | {r['rmse_1step']:<12.2f} | {r['mape_1step']:<11.2f}% | {r['rmse_rec24']:<12.2f} | {r['mape_rec24']:<11.2f}%")
    print("=" * 116)

    # 6. Seleção do Melhor Modelo pelo menor RMSE recursivo de 24h
    melhor = min(resultados, key=lambda x: x['rmse_rec24'])
    print(f"\n[Melhor Modelo Selecionado] {melhor['nome']}")
    print(f"  • RMSE Recursivo 24h: {melhor['rmse_rec24']:.2f} MW")
    print(f"  • MAPE Recursivo 24h: {melhor['mape_rec24']:.2f}%")

    # 7. Salvar Modelo Campeão
    pacote_modelo = {
        'modelo': melhor['modelo'],
        'scaler_X': melhor['scaler_X'],
        'scaler_y': melhor['scaler_y'],
        'lags': melhor['lags'],
        'hidden_size': melhor['hidden_size'],
        'rmse_rec24': melhor['rmse_rec24'],
        'mape_rec24': melhor['mape_rec24']
    }
    caminho_modelo = os.path.join('modelos', 'carga_previsor_mlp.joblib')
    joblib.dump(pacote_modelo, caminho_modelo)
    print(f"\n[Modelo salvo] {caminho_modelo}")

    # 8. Gerar Figuras Científicas
    print("\nGerando figuras científicas...")
    plotar_serie_temporal(serie, idx_split)
    plotar_previsao_24h_recursiva(melhor['reais_teste'], melhor['prev_teste'], melhor['nome'])
    plotar_perfil_erro_passo(resultados)
    plotar_residuos(melhor['reais_teste'], melhor['prev_teste'])

    print("=" * 80)
    print("EXERCÍCIO 7 EXECUTADO COM SUCESSO TOTAL.")
    print("=" * 80)


if __name__ == '__main__':
    executar_exercicio_carga()
