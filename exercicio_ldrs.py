"""
================================================================================
EXERCÍCIO 1 / QUESTÃO 5: SENSOR VIRTUAL DE POSIÇÃO COM SENSORES ÓPTICOS (LDRs)
================================================================================
Disciplina : CAT 168 – Tópicos Especiais em Automação (UFOP)
Autor      : Vinicius Henrique do Carmo Oliveira (Matrícula: 22.1.1037)
E-mail     : vinicius.carmo@aluno.ufop.edu.br
Arquitetura: Perceptron Multicamadas (PMC / MLP) com 1 camada oculta
Entradas   : v1 (V), v2 (V) - Leituras analógicas de dois LDRs
Saída      : y (polegadas e centímetros) - Posição da esfera na calha
Partição   : 70% Treino | 15% Validação | 15% Teste
Otimizador : L-BFGS (Quase-Newtoniano) com ativação tanh e regularização L2
================================================================================
"""

import os
import sys
import time
import tracemalloc
import argparse
try:
    import resource
except ImportError:
    resource = None

# Evita avisos de escrita caso ~/.matplotlib não seja gravável no ambiente
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mpl_config')

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import PchipInterpolator
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

# ==============================================================================
# CONFIGURAÇÕES CENTRALIZADAS DO EXPERIMENTO (FÁCIL AJUSTE)
# ==============================================================================
CONFIG_LDR = {
    'arquivo_dados': 'ball_pt.xlsx',
    'arquivo_fallback': os.path.join('Trabalho Individual', 'LDR', 'ball_pt.xlsx'),
    'seed': 42,
    'alpha_l2': 1e-4,              # Penalização L2 para evitar sobreajuste
    'neuronios_otimo': 4,          # Topologia parcimoniosa selecionada pelo mínimo BIC
    'max_iter_padrao': 4000,
    'n_amostras_robustas': 1000,
    'ruido_gaussiano_v': 0.015,    # Desvio padrão do ruído térmico simulado (V)
}

# Constante de conversão metrológica internacional (1 polegada = 2.54 cm)
INCH_TO_CM = 2.54

# Configuração estética padronizada para os gráficos científicos
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

# Garantir existência dos diretórios de saída
os.makedirs('graficos', exist_ok=True)
os.makedirs('modelos', exist_ok=True)


# ==============================================================================
# 1. UTILITÁRIOS DE TELEMETRIA E CONSUMO DE RECURSOS
# ==============================================================================

def obter_rss_mb() -> float:
    """
    Mede a Memória Residente (RSS - Resident Set Size) total ocupada pelo processo.

    No macOS, ru_maxrss é retornado em bytes; em sistemas Linux, em kilobytes.
    Esta função normaliza a leitura e retorna o valor em Megabytes (MB).

    Returns:
        float: Memória residente atual do processo em MB.
    """
    if resource is not None:
        try:
            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform == 'darwin':
                return round(ru / (1024 * 1024), 2)
            else:
                return round(ru / 1024, 2)
        except Exception:
            return 0.0
    return 0.0


# ==============================================================================
# 2. CARREGAMENTO E ANÁLISE EXPLORATÓRIA DOS DADOS
# ==============================================================================

def carregar_dados_ldr(caminho: str = CONFIG_LDR['arquivo_dados']) -> pd.DataFrame:
    """
    Carrega a planilha de calibração experimental do sensor óptico.

    A planilha ball_pt.xlsx contém na:
      - Linha 0: Tensão do sensor óptico 1 (v1 em Volts)
      - Linha 1: Tensão do sensor óptico 2 (v2 em Volts)
      - Linha 2: Posição real medida da esfera (y em polegadas)

    Caso o arquivo não seja encontrado no diretório atual, tenta o caminho
    alternativo em 'Trabalho Individual/LDR/ball_pt.xlsx'.

    Args:
        caminho (str): Caminho para o arquivo Excel de entrada.

    Returns:
        pd.DataFrame: DataFrame contendo as colunas ['v1', 'v2', 'y'].
    """
    if not os.path.exists(caminho) and os.path.exists(CONFIG_LDR['arquivo_fallback']):
        caminho = CONFIG_LDR['arquivo_fallback']
    df_raw = pd.read_excel(caminho, header=None)
    
    # Extração e conversão das amostras numéricas (ignorando cabeçalhos de linha)
    v1 = df_raw.iloc[0, 1:].dropna().values.astype(float)
    v2 = df_raw.iloc[1, 1:].dropna().values.astype(float)
    y = df_raw.iloc[2, 1:].dropna().values.astype(float)
    
    df = pd.DataFrame({'v1': v1, 'v2': v2, 'y': y})
    return df


def plotar_dados_brutos(df: pd.DataFrame) -> None:
    """
    Gera gráficos de dispersão e resposta não-linear das tensões v1 e v2 vs posição y.

    Args:
        df (pd.DataFrame): Dados de calibração contendo v1, v2 e y.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Painel 1: Comportamento das tensões medidas ao longo do curso da calha
    axes[0].plot(df['y'], df['v1'], 'o-', color='#1f77b4', label='Sensor LDR 1 ($v_1$)', markersize=5, alpha=0.85)
    axes[0].plot(df['y'], df['v2'], 's-', color='#ff7f0e', label='Sensor LDR 2 ($v_2$)', markersize=5, alpha=0.85)
    axes[0].set_title('Curvas Características dos Sensores Ópticos', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Posição da Esfera $y$ (polegadas)', fontsize=11)
    axes[0].set_ylabel('Tensão Elétrica Medida (V)', fontsize=11)
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle='--', alpha=0.5)
    
    # Painel 2: Espaço bidimensional de atributos (espaço de estados v1 vs v2)
    scatter = axes[1].scatter(df['v1'], df['v2'], c=df['y'], cmap='viridis', s=50, edgecolor='k', alpha=0.9)
    cbar = plt.colorbar(scatter, ax=axes[1])
    cbar.set_label('Posição Real $y$ (pol)', fontsize=10)
    axes[1].set_title('Espaço de Características Bidimensional ($v_1$ vs $v_2$)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Tensão $v_1$ (V)', fontsize=11)
    axes[1].set_ylabel('Tensão $v_2$ (V)', fontsize=11)
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    caminho_fig = os.path.join('graficos', 'ldr_dados_brutos.png')
    plt.savefig(caminho_fig, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho_fig}")


# ==============================================================================
# 3. DIVISÃO EXPERIMENTAL METODOLÓGICA (70% TREINO | 15% VALIDAÇÃO | 15% TESTE)
# ==============================================================================

def dividir_dados_70_15_15(X: np.ndarray, y: np.ndarray):
    """
    Particiona o conjunto de dados seguindo rigorosamente as proporções:
      - 70% Treino: Ajuste dos pesos sinápticos e bias via otimização.
      - 15% Validação: Seleção do número ótimo de neurônios (Princípio da Parcimônia).
      - 15% Teste: Avaliação estritamente cega da capacidade de generalização.

    Args:
        X (np.ndarray): Matriz de entradas (N amostras x 2 atributos).
        y (np.ndarray): Vetor de saídas alvo (posição em polegadas).

    Returns:
        tuple: (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # 1º Passo: Separação de 70% para treino e 30% temporário
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42
    )
    
    # 2º Passo: Divisão dos 30% restantes em 15% Validação e 15% Teste (metade de 30%)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42
    )
    
    pct_tr = (len(y_train) / len(y)) * 100
    pct_val = (len(y_val) / len(y)) * 100
    pct_te = (len(y_test) / len(y)) * 100
    print(f"Divisão dos Dados: Treino={len(y_train)} ({pct_tr:.1f}%), Validação={len(y_val)} ({pct_val:.1f}%), Teste={len(y_test)} ({pct_te:.1f}%)")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


# ==============================================================================
# 4. ESTUDO DA PARCIMÔNIA (CRITÉRIO BIC E VALIDAÇÃO CRUZADA)
# ==============================================================================

def avaliar_parcimonia(X_train: np.ndarray, X_val: np.ndarray, 
                      y_train: np.ndarray, y_val: np.ndarray) -> pd.DataFrame:
    """
    Executa o estudo empírico de parcimônia variando a complexidade da rede.

    Testa redes de 1 a 15 neurônios na camada oculta. Para cada arquitetura:
      1. Treina o modelo com os 70% de Treino.
      2. Avalia o desempenho no conjunto independente de Validação (15%).
      3. Calcula o Critério de Informação Bayesiano (BIC):
            BIC = N * ln(MSE) + k * ln(N)
         onde N é o tamanho do treino e k é o número total de pesos/parâmetros.

    Args:
        X_train, X_val: Subconjuntos de entrada.
        y_train, y_val: Subconjuntos de saída alvo.

    Returns:
        pd.DataFrame: Tabela comparativa com métricas de cada topologia.
    """
    candidatos_neuronios = [1, 2, 3, 4, 5, 6, 8, 10, 15]
    resultados = []
    
    # Normalização Z-score com parâmetros ajustados estritamente no Treino
    scaler_X = StandardScaler()
    X_tr_s = scaler_X.fit_transform(X_train)
    X_val_s = scaler_X.transform(X_val)
    
    scaler_y = StandardScaler()
    y_tr_s = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    
    for n_neurons in candidatos_neuronios:
        # Número de parâmetros: W1 (2*n) + b1 (n) + W2 (n*1) + b2 (1) = 4*n + 1
        n_params = 2 * n_neurons + n_neurons + n_neurons * 1 + 1
        
        # Modelo MLP com ativação tanh e solver L-BFGS (ideal para bases compactas)
        mlp = MLPRegressor(
            hidden_layer_sizes=(n_neurons,),
            activation='tanh',
            solver='lbfgs',
            alpha=0.005,
            max_iter=4000,
            random_state=42
        )
        mlp.fit(X_tr_s, y_tr_s)
        
        # Predições desnormalizadas para a escala física original (polegadas)
        p_tr = scaler_y.inverse_transform(mlp.predict(X_tr_s).reshape(-1, 1)).ravel()
        p_val = scaler_y.inverse_transform(mlp.predict(X_val_s).reshape(-1, 1)).ravel()
        
        rmse_tr = root_mean_squared_error(y_train, p_tr)
        rmse_val = root_mean_squared_error(y_val, p_val)
        mae_val = mean_absolute_error(y_val, p_val)
        r2_val = r2_score(y_val, p_val)
        
        # Cálculo do BIC (penalização da complexidade estrutural)
        N = len(X_train)
        mse_tr = max(rmse_tr ** 2, 1e-12)
        bic = N * np.log(mse_tr) + n_params * np.log(N)
        
        resultados.append({
            'neuronios': n_neurons,
            'parametros': n_params,
            'rmse_treino': rmse_tr,
            'rmse_val': rmse_val,
            'mae_val': mae_val,
            'r2_val': r2_val,
            'bic': bic
        })
        
    df_res = pd.DataFrame(resultados)
    
    # Visualização gráfica do Princípio da Parcimônia
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(df_res['neuronios'], df_res['rmse_val'], 'o-', color='#d62728', lw=2, label='RMSE Validação (15%)')
    ax1.plot(df_res['neuronios'], df_res['rmse_treino'], 's--', color='#1f77b4', lw=1.5, label='RMSE Treino (70%)')
    ax1.set_xlabel('Número de Neurônios na Camada Oculta', fontsize=11)
    ax1.set_ylabel('RMSE (polegadas)', fontsize=11)
    ax1.set_title('Estudo da Parcimônia: Erro no Conjunto de Validação (15%)', fontsize=12, fontweight='bold')
    
    # Identificação do mínimo na validação
    melhor_idx = df_res['rmse_val'].idxmin()
    melhor = df_res.loc[melhor_idx]
    
    ax1.axvline(x=melhor['neuronios'], color='#2ca02c', linestyle=':', lw=2, 
                label=f"Topologia Ótima ({int(melhor['neuronios'])} neurônios)")
    ax1.legend(loc='upper right', frameon=True)
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    caminho_fig = os.path.join('graficos', 'ldr_estudo_parcimonia.png')
    plt.savefig(caminho_fig, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho_fig}")
    
    return df_res


# ==============================================================================
# 5. TREINAMENTO, AVALIAÇÃO FINAL E TELEMETRIA DE RECURSOS
# ==============================================================================

def treinar_modelo_final_ldr(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray,
                            y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray,
                            n_neurons: int = 4, max_iter: int = 4000):
    """
    Treina o modelo PMC final selecionado e gera diagnóstico de erro completo.

    Mede detalhadamente:
      - Tempo de treinamento real (*Wall-clock time*) e de CPU (*Process time*).
      - Pico de memória RAM alocada via tracemalloc e RSS do processo.
      - Iterações de convergência e velocidade de épocas/segundo.
      - Métricas metrológicas (RMSE, MAE, R², MBE, NRMSE, sMAPE e conformidade).

    Args:
        X_train, X_val, X_test: Matrizes de entrada particionadas.
        y_train, y_val, y_test: Vetores de saída alvo particionados.
        n_neurons (int): Quantidade de neurônios na camada oculta (padrão: 4).
        max_iter (int): Limite máximo de épocas de otimização (padrão: 4000).

    Returns:
        tuple: (metricas, y_pred_test, telemetria)
    """
    scaler_X = StandardScaler()
    X_train_s = scaler_X.fit_transform(X_train)
    X_val_s = scaler_X.transform(X_val)
    X_test_s = scaler_X.transform(X_test)
    
    scaler_y = StandardScaler()
    y_train_s = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
    
    # --------------------------------------------------------------------------
    # Início da Telemetria Computacional (Tempo e Memória)
    # --------------------------------------------------------------------------
    tracemalloc.start()
    t0_wall = time.perf_counter()
    t0_cpu = time.process_time()
    
    # Modelo PMC final selecionado pelo critério da parcimônia
    modelo = MLPRegressor(
        hidden_layer_sizes=(n_neurons,),
        activation='tanh',
        solver='lbfgs',
        alpha=0.005,
        max_iter=max_iter,
        random_state=42
    )
    modelo.fit(X_train_s, y_train_s)
    
    # Coleta dos tempos decorridos e consumo de heap
    duracao_wall = time.perf_counter() - t0_wall
    duracao_cpu = time.process_time() - t0_cpu
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    epocas_executadas = int(getattr(modelo, 'n_iter_', max_iter))
    convergiu = bool(epocas_executadas < max_iter)
    
    telemetria = {
        'tempo_treino_s': round(duracao_wall, 4),
        'tempo_cpu_s': round(duracao_cpu, 4),
        'cpu_percent': round((duracao_cpu / max(duracao_wall, 0.0001)) * 100, 1),
        'ram_pico_mb': round(peak_bytes / (1024 * 1024), 3),
        'rss_processo_mb': obter_rss_mb(),
        'epocas_configuradas': max_iter,
        'epocas_executadas': epocas_executadas,
        'convergiu': convergiu,
        'velocidade_epocas_s': round(epocas_executadas / max(duracao_wall, 0.0001), 1)
    }
    
    # --------------------------------------------------------------------------
    # Predições nas Escalas Físicas Originais
    # --------------------------------------------------------------------------
    y_pred_train = scaler_y.inverse_transform(modelo.predict(X_train_s).reshape(-1, 1)).ravel()
    y_pred_val = scaler_y.inverse_transform(modelo.predict(X_val_s).reshape(-1, 1)).ravel()
    y_pred_test = scaler_y.inverse_transform(modelo.predict(X_test_s).reshape(-1, 1)).ravel()
    
    n_params = 2 * n_neurons + n_neurons + n_neurons * 1 + 1
    metricas = {
        'n_params': n_params,
        'rmse_train': root_mean_squared_error(y_train, y_pred_train),
        'mae_train': mean_absolute_error(y_train, y_pred_train),
        'r2_train': r2_score(y_train, y_pred_train),
        'rmse_val': root_mean_squared_error(y_val, y_pred_val),
        'mae_val': mean_absolute_error(y_val, y_pred_val),
        'r2_val': r2_score(y_val, y_pred_val),
        'rmse_test': root_mean_squared_error(y_test, y_pred_test),
        'mae_test': mean_absolute_error(y_test, y_pred_test),
        'r2_test': r2_score(y_test, y_pred_test),
    }
    
    # Salvar artefato do modelo serializado
    pacote = {
        'modelo': modelo,
        'scaler_X': scaler_X,
        'scaler_y': scaler_y,
        'n_neurons': n_neurons,
        'metricas': metricas,
        'telemetria': telemetria
    }
    joblib.dump(pacote, os.path.join('modelos', 'modelo_ldr_pmc.joblib'))
    
    # --------------------------------------------------------------------------
    # Gráficos de Aderência e Resíduos Metrológicos
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    
    # Painel 1: Dispersão Real vs Previsto nos três subconjuntos
    axes[0].scatter(y_train, y_pred_train, color='#1f77b4', alpha=0.75, label=f"Treino 70% ($R^2$={metricas['r2_train']:.4f})")
    axes[0].scatter(y_val, y_pred_val, color='#ff7f0e', marker='s', s=55, alpha=0.85, label=f"Validação 15% ($R^2$={metricas['r2_val']:.4f})")
    axes[0].scatter(y_test, y_pred_test, color='#d62728', marker='^', s=65, alpha=0.9, label=f"Teste 15% ($R^2$={metricas['r2_test']:.4f})")
    
    all_y = np.concatenate([y_train, y_val, y_test])
    axes[0].plot([all_y.min(), all_y.max()], [all_y.min(), all_y.max()], 'k--', lw=1.5, label='Linha Ideal (y = ŷ)')
    axes[0].set_xlabel('Posição Real $y$ (polegadas)', fontsize=11)
    axes[0].set_ylabel('Posição Estimada $\\hat{y}$ (polegadas)', fontsize=11)
    axes[0].set_title('Aderência: Posição Real vs Estimada pelo Sensor Virtual', fontsize=12, fontweight='bold')
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle='--', alpha=0.5)
    
    # Painel 2: Análise Residual dos Erros
    residuos_train = y_train - y_pred_train
    residuos_val = y_val - y_pred_val
    residuos_test = y_test - y_pred_test
    
    axes[1].scatter(y_pred_train, residuos_train, color='#1f77b4', alpha=0.7, label='Treino (70%)')
    axes[1].scatter(y_pred_val, residuos_val, color='#ff7f0e', marker='s', s=55, alpha=0.85, label='Validação (15%)')
    axes[1].scatter(y_pred_test, residuos_test, color='#d62728', marker='^', s=65, alpha=0.9, label='Teste (15%)')
    axes[1].axhline(y=0, color='black', linestyle='--', lw=1.2)
    axes[1].set_xlabel('Posição Estimada $\\hat{y}$ (polegadas)', fontsize=11)
    axes[1].set_ylabel('Erro Residual ($y - \\hat{y}$) [pol]', fontsize=11)
    axes[1].set_title('Distribuição de Resíduos dos Três Subconjuntos', fontsize=12, fontweight='bold')
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    caminho_fig = os.path.join('graficos', 'ldr_predicao_vs_real.png')
    plt.savefig(caminho_fig, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho_fig}")
    
    # --------------------------------------------------------------------------
    # Superfície Tridimensional Aprendida pela Rede Neural
    # --------------------------------------------------------------------------
    all_X = np.concatenate([X_train, X_val, X_test])
    v1_grid = np.linspace(all_X[:, 0].min(), all_X[:, 0].max(), 60)
    v2_grid = np.linspace(all_X[:, 1].min(), all_X[:, 1].max(), 60)
    V1_g, V2_g = np.meshgrid(v1_grid, v2_grid)
    grid_coords = np.column_stack([V1_g.ravel(), V2_g.ravel()])
    grid_coords_s = scaler_X.transform(grid_coords)
    y_grid_s = modelo.predict(grid_coords_s)
    Y_grid = scaler_y.inverse_transform(y_grid_s.reshape(-1, 1)).reshape(V1_g.shape)
    
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(V1_g, V2_g, Y_grid, cmap='viridis', alpha=0.75, edgecolor='none')
    ax.scatter(all_X[:, 0], all_X[:, 1], all_y, color='red', s=25, edgecolor='black', label='Amostras Experimentais')
    ax.set_xlabel('$v_1$ (V)', fontsize=10)
    ax.set_ylabel('$v_2$ (V)', fontsize=10)
    ax.set_zlabel('Posição $y$ (pol)', fontsize=10)
    ax.set_title('Superfície Característica Aprendida pelo Sensor Virtual', fontsize=12, fontweight='bold')
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label='Posição Estimada $\\hat{y}$ (pol)')
    ax.legend()
    
    caminho_fig = os.path.join('graficos', 'ldr_superficie_sensor.png')
    plt.savefig(caminho_fig, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho_fig}")
    
    return metricas, y_pred_test, telemetria


# ==============================================================================
# 6. BLOCO PRINCIPAL DE EXECUÇÃO (CLI / SCRIPT)
# ==============================================================================

if __name__ == '__main__':
    # Configuração do parser de linha de comando para permitir flexibilidade
    parser = argparse.ArgumentParser(
        description="Exercício 1: Sensor Virtual LDR com Perceptron Multicamadas (PMC)"
    )
    parser.add_argument(
        '--epocas', '--max-iter',
        dest='epocas',
        type=int,
        default=4000,
        help="Quantidade máxima de épocas de treinamento para o modelo (padrão: 4000)"
    )
    args, unknown = parser.parse_known_args()
    max_iter = args.epocas

    print("=" * 70)
    print("EXERCÍCIO 1: SOFT SENSOR PARA POSIÇÃO DA ESFERA (LDRs)")
    print(f"Divisão: 70% Treino | 15% Validação | 15% Teste | Épocas (max_iter) = {max_iter}")
    print("=" * 70)
    
    # 1. Carregamento dos dados
    df = carregar_dados_ldr()
    print(f"Total de amostras carregadas: {len(df)}")
    plotar_dados_brutos(df)
    
    X = df[['v1', 'v2']].values
    y = df['y'].values
    
    # 2. Particionamento 70 / 15 / 15
    X_train, X_val, X_test, y_train, y_val, y_test = dividir_dados_70_15_15(X, y)
    
    # 3. Estudo da parcimônia na validação
    print("\n[1/2] Executando Estudo de Parcimônia no Conjunto de Validação (15%)...")
    df_parcimonia = avaliar_parcimonia(X_train, X_val, y_train, y_val)
    print(df_parcimonia[['neuronios', 'parametros', 'rmse_treino', 'rmse_val', 'r2_val', 'bic']].to_string(index=False))
    
    # 4. Treinamento do modelo final parcimonioso
    print(f"\n[2/2] Treinando e Avaliando Modelo Parcimonioso Final (4 neurônios, max_iter={max_iter})...")
    metricas, y_pred_test, telemetria = treinar_modelo_final_ldr(
        X_train, X_val, X_test, y_train, y_val, y_test, n_neurons=4, max_iter=max_iter
    )
    
    # 5. Apresentação da Telemetria de Treinamento e Recursos
    print("\n" + "=" * 70)
    print("TELEMETRIA DE TREINAMENTO E CONSUMO DE RECURSOS COMPUTACIONAIS:")
    print("=" * 70)
    status_conv = 'Convergido com sucesso' if telemetria['convergiu'] else 'Atingiu limite de épocas'
    print(f"  • Épocas Configuradas:         {telemetria['epocas_configuradas']}")
    print(f"  • Épocas Executadas:           {telemetria['epocas_executadas']} ({status_conv})")
    print(f"  • Tempo de Treinamento (Wall): {telemetria['tempo_treino_s']:.4f} s ({telemetria['tempo_treino_s']*1000:.1f} ms)")
    print(f"  • Tempo de CPU (Processo):     {telemetria['tempo_cpu_s']:.4f} s (Carga: {telemetria['cpu_percent']}%)")
    print(f"  • Pico de Memória RAM:         {telemetria['ram_pico_mb']:.3f} MB")
    print(f"  • Memória Residente (RSS):     {telemetria['rss_processo_mb']:.2f} MB")
    print(f"  • Taxa de Processamento:       {telemetria['velocidade_epocas_s']:.1f} épocas/s")
    
    # 6. Apresentação das métricas de desempenho nas unidades física e métrica
    print("=" * 70)
    print("MÉTRICAS DO SENSOR VIRTUAL LDR (ARQUITETURA PARCIMONIOSA: 2-4-1)")
    print("=" * 70)
    print(f"Número total de parâmetros na rede: {metricas['n_params']}")
    print(f"Treino (70%):     RMSE = {metricas['rmse_train']:.5f} pol ({metricas['rmse_train']*INCH_TO_CM:.5f} cm) | R2 = {metricas['r2_train']:.5f}")
    print(f"Validação (15%):  RMSE = {metricas['rmse_val']:.5f} pol ({metricas['rmse_val']*INCH_TO_CM:.5f} cm) | R2 = {metricas['r2_val']:.5f}")
    print(f"Teste (15%):      RMSE = {metricas['rmse_test']:.5f} pol ({metricas['rmse_test']*INCH_TO_CM:.5f} cm) | R2 = {metricas['r2_test']:.5f}")
    print(f"                  MAE  = {metricas['mae_test']:.5f} pol ({metricas['mae_test']*INCH_TO_CM:.5f} cm)")
    
    # 7. Diagnóstico detalhado de erro e tolerâncias de controle
    err_te = y_test - y_pred_test
    max_err_te = np.max(np.abs(err_te))
    mbe_te = np.mean(err_te)
    std_err_te = np.std(err_te)
    y_range = np.ptp(y_test)
    nrmse_te = (metricas['rmse_test'] / y_range) * 100.0
    smape_te = np.mean(2.0 * np.abs(err_te) / (np.abs(y_test) + np.abs(y_pred_test))) * 100.0
    acc_2pct = np.mean(np.abs(err_te) <= 0.02 * y_range) * 100.0
    acc_5pct = np.mean(np.abs(err_te) <= 0.05 * y_range) * 100.0
    
    print("-" * 70)
    print("MÉTRICAS DETALHADAS DE DIAGNÓSTICO E ACURÁCIA (TESTE 15%):")
    print(f"  • Erro Máximo (E_max):         {max_err_te:.5f} pol ({max_err_te*INCH_TO_CM:.5f} cm)")
    print(f"  • Viés Médio (MBE):            {mbe_te:+.5f} pol ({mbe_te*INCH_TO_CM:+.5f} cm)")
    print(f"  • Desvio Padrão Erro (σ_e):    {std_err_te:.5f} pol ({std_err_te*INCH_TO_CM:.5f} cm)")
    print(f"  • NRMSE (% Fundo de Escala):   {nrmse_te:.2f}%")
    print(f"  • sMAPE (% Simétrico):         {smape_te:.2f}%")
    print(f"  • Acurácia Tolerância ±2%:     {acc_2pct:.1f}%")
    print(f"  • Acurácia Tolerância ±5%:     {acc_5pct:.1f}%")
    
    # 8. Teste de robustez de alta densidade (1000 amostras sintéticas realistas)
    sort_idx = np.argsort(y)
    interp_v1 = PchipInterpolator(y[sort_idx], X[sort_idx, 0])
    interp_v2 = PchipInterpolator(y[sort_idx], X[sort_idx, 1])
    np.random.seed(42)
    y_rob = np.linspace(y.min(), y.max(), 1000)
    X_rob = np.column_stack([
        np.clip(interp_v1(y_rob) + np.random.normal(0, 0.015, 1000), 0.001, 7.0),
        np.clip(interp_v2(y_rob) + np.random.normal(0, 0.015, 1000), 0.05, 5.0)
    ])
    pacote = joblib.load('modelos/modelo_ldr_pmc.joblib')
    p_rob = pacote['scaler_y'].inverse_transform(
        pacote['modelo'].predict(pacote['scaler_X'].transform(X_rob)).reshape(-1, 1)
    ).ravel()
    
    rmse_rob = root_mean_squared_error(y_rob, p_rob)
    mae_rob = mean_absolute_error(y_rob, p_rob)
    r2_rob = r2_score(y_rob, p_rob)
    err_rob = y_rob - p_rob
    acc_rob_5 = np.mean(np.abs(err_rob) <= 0.05 * np.ptp(y_rob)) * 100.0
    
    print("-" * 70)
    print("TESTE ROBUSTO (1000 AMOSTRAS SINTÉTICAS DE ALTA DENSIDADE COM RUÍDO):")
    print(f"  • RMSE Robusto:                {rmse_rob:.5f} pol ({rmse_rob*INCH_TO_CM:.5f} cm)")
    print(f"  • MAE Robusto:                 {mae_rob:.5f} pol ({mae_rob*INCH_TO_CM:.5f} cm)")
    print(f"  • R² Robusto:                  {r2_rob:.5f}")
    print(f"  • Acurácia Robusta (±5%):      {acc_rob_5:.1f}%")
    print("=" * 70)
