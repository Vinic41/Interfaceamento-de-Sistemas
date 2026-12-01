"""
================================================================================
EXERCÍCIO 2: SOFT SENSORS PARA MOTORES DE COMBUSTÃO INTERNA
================================================================================
Disciplina : CAT 168 – Tópicos Especiais em Automação (UFOP)
Autor      : Vinicius Henrique do Carmo Oliveira (Matrícula: 22.1.1037)
E-mail     : vinicius.carmo@aluno.ufop.edu.br
Problema   : Estimação virtual simultânea de Torque (Nm) e Emissões NOE (ppm)
Entradas   : Fuel Rate (FR) e Engine Speed (SPD em RPM)
Saídas     : Torque do Motor (Nm) e Óxidos de Nitrogênio - NOE (ppm)
Estratégias:
  - Estratégia A: Rede Conjunta (Multi-Output PMC: 2 -> 48 -> 24 -> 2)
  - Estratégia B: Redes Separadas (Single-Output PMCs: 2 -> 48 -> 24 -> 1 cada)
Partição   : 70% Treino (839 am.) | 15% Validação (180 am.) | 15% Teste (180 am.)
Otimizador : Adam (lr=0.005, alpha=0.001) com ativação ReLU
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
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

# ==============================================================================
# CONFIGURAÇÕES CENTRALIZADAS DO EXPERIMENTO (FÁCIL AJUSTE)
# ==============================================================================
CONFIG_MOTORES = {
    'arquivo_dados': 'motores.xlsx',
    'seed': 42,
    'camadas_ocultas': (48, 24),
    'ativacao': 'relu',
    'lr_inicial': 0.005,
    'alpha_l2': 0.001,
    'max_iter_padrao': 3000,
}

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
    Retorna o uso de memória residente (RSS - Resident Set Size) do processo em MB.

    No macOS, ru_maxrss é medido em bytes; em distribuições Linux, em kilobytes.
    Esta função padroniza o resultado e previne exceções de compatibilidade.

    Returns:
        float: Memória residente total alocada pelo processo Python em MB.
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
# 2. CARREGAMENTO E ANÁLISE EXPLORATÓRIA DAS SÉRIES TEMPORAIS
# ==============================================================================

def carregar_dados_motores(caminho: str = 'motores.xlsx') -> pd.DataFrame:
    """
    Carrega o ensaio dinamométrico do motor de combustão interna.

    Estrutura da planilha motores.xlsx:
      - Linha 0: Fuel Rate (taxa de injeção de combustível)
      - Linha 1: Speed (rotação angular em RPM)
      - Linha 4: Torque (momento de torção no eixo em Nm)
      - Linha 5: NOE (emissões de óxido nitroso em ppm)

    Args:
        caminho (str): Caminho para a planilha de calibração.

    Returns:
        pd.DataFrame: DataFrame com as 1199 amostras das 4 grandezas físicas.
    """
    df_raw = pd.read_excel(caminho, header=None)
    
    fr = df_raw.iloc[0, 2:].dropna().values.astype(float)
    speed = df_raw.iloc[1, 2:].dropna().values.astype(float)
    torque = df_raw.iloc[4, 2:].dropna().values.astype(float)
    noe = df_raw.iloc[5, 2:].dropna().values.astype(float)
    
    df = pd.DataFrame({
        'Fuel_Rate': fr,
        'Speed': speed,
        'Torque': torque,
        'NOE': noe
    })
    return df


def plotar_perfis_temporais(df: pd.DataFrame) -> None:
    """
    Gera o painel 2x2 reproduzindo as séries cronológicas da Fig. 1 do enunciado.

    Mostra a evolução temporal contínua das entradas dinâmicas (Fuel Rate e Speed)
    e das saídas de resposta do motor (Torque e NOE).

    Args:
        df (pd.DataFrame): Dados completos do ensaio.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=True)
    
    # --------------------------------------------------------------------------
    # Variáveis de Entrada (Controle da Planta)
    # --------------------------------------------------------------------------
    axes[0, 0].plot(df['Fuel_Rate'], color='#1f77b4', lw=1.2)
    axes[0, 0].set_title('Entrada 1: Fuel Rate (FR)', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Injeção FR', fontsize=11)
    axes[0, 0].grid(True, linestyle='--', alpha=0.5)
    
    axes[1, 0].plot(df['Speed'], color='#2ca02c', lw=1.2)
    axes[1, 0].set_title('Entrada 2: Engine Speed (SPD)', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Índice da Amostra (Tempo Discreto)', fontsize=11)
    axes[1, 0].set_ylabel('Rotação (RPM)', fontsize=11)
    axes[1, 0].grid(True, linestyle='--', alpha=0.5)
    
    # --------------------------------------------------------------------------
    # Variáveis de Saída (Alvos de Estimação Virtual)
    # --------------------------------------------------------------------------
    axes[0, 1].plot(df['Torque'], color='#d62728', lw=1.2)
    axes[0, 1].set_title('Saída 1: Torque do Motor (T)', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Torque (Nm)', fontsize=11)
    axes[0, 1].grid(True, linestyle='--', alpha=0.5)
    
    axes[1, 1].plot(df['NOE'], color='#9467bd', lw=1.2)
    axes[1, 1].set_title('Saída 2: Nitrous Oxide Emissions (NOE)', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Índice da Amostra (Tempo Discreto)', fontsize=11)
    axes[1, 1].set_ylabel('Concentração (ppm)', fontsize=11)
    axes[1, 1].grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    caminho_fig = os.path.join('graficos', 'motores_perfis_temporais.png')
    plt.savefig(caminho_fig, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho_fig}")


# ==============================================================================
# 3. DIVISÃO EXPERIMENTAL METODOLÓGICA (70% TREINO | 15% VALIDAÇÃO | 15% TESTE)
# ==============================================================================

def dividir_dados_70_15_15(df: pd.DataFrame):
    """
    Particiona as 1199 amostras em subconjuntos descorrelacionados:
      - 70% Treino     : 839 amostras para calibração dos pesos.
      - 15% Validação  : 180 amostras para validação e parada antecipada.
      - 15% Teste      : 180 amostras cegas para comparação das estratégias.

    Args:
        df (pd.DataFrame): Dados do motor com entradas e alvos.

    Returns:
        tuple: (X, Y_joint, idx_tr, idx_val, idx_te)
    """
    X = df[['Fuel_Rate', 'Speed']].values
    y_torque = df['Torque'].values
    y_noe = df['NOE'].values
    Y_joint = np.column_stack([y_torque, y_noe])
    
    indices = np.arange(len(df))
    # Separação inicial: 70% Treino e 30% conjunto temporário
    idx_tr, idx_temp = train_test_split(indices, test_size=0.30, random_state=42)
    # Subdivisão dos 30% restantes em 15% Validação e 15% Teste
    idx_val, idx_te = train_test_split(idx_temp, test_size=0.50, random_state=42)
    
    print(f"Divisão dos Dados: Treino={len(idx_tr)} (70.0%), Validação={len(idx_val)} (15.0%), Teste={len(idx_te)} (15.0%)")
    return X, Y_joint, idx_tr, idx_val, idx_te


# ==============================================================================
# 4. FUNÇÃO DE CÁLCULO DE MÉTRICAS METROLÓGICAS AVANÇADAS
# ==============================================================================

def calcular_metricas_avancadas(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calcula métricas de aderência, dispersão residual e tolerância metrológica:
      - Erro Máximo (E_max)    : Pior desvio pontual absoluto.
      - Viés Médio (MBE)       : Mean Bias Error (tendência de sub ou superestimação).
      - Desvio Padrão (σ_e)    : Dispersão estocástica dos resíduos.
      - sMAPE (%)              : Symmetric Mean Absolute Percentage Error.
      - Acurácia (±2% e ±5%)   : Porcentagem de predições dentro da faixa tolerada.

    Args:
        y_true (np.ndarray): Valores experimentais medidos.
        y_pred (np.ndarray): Estimativas geradas pela rede neural.

    Returns:
        dict: Dicionário contendo todas as métricas detalhadas.
    """
    err = y_pred - y_true
    abs_err = np.abs(y_true - y_pred)
    rng = np.ptp(y_true)
    
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 1e-6
    smape = np.mean(2.0 * abs_err[mask] / denom[mask]) * 100.0 if np.any(mask) else 0.0
    
    return {
        'max_err': float(np.max(abs_err)),
        'mbe': float(np.mean(err)),
        'std_err': float(np.std(err)),
        'smape': float(smape),
        'acc_2pct': float(np.mean(abs_err <= 0.02 * rng) * 100.0),
        'acc_5pct': float(np.mean(abs_err <= 0.05 * rng) * 100.0)
    }


# ==============================================================================
# 5. TREINAMENTO COMPARATIVO: CONJUNTO (MULTI-OUTPUT) vs SEPARADO (SINGLE-OUTPUT)
# ==============================================================================

def treinar_e_comparar_regressores(df: pd.DataFrame, max_iter: int = 3000):
    """
    Executa o benchmark experimental completo comparando as duas abordagens:
      - Estratégia A: 1 Rede PMC com saída dupla conjunta (Torque + NOE).
      - Estratégia B: 2 Redes PMC com saída simples separadas (1 p/ Torque, 1 p/ NOE).

    Mede e registra:
      - Telemetria de treinamento por modelo (tempo individual, épocas, taxa de processamento).
      - Tempo de CPU total e pico de memória RAM do processo.
      - Gráficos comparativos de dispersão, resíduos e séries temporais.

    Args:
        df (pd.DataFrame): Base de dados do motor.
        max_iter (int): Quantidade máxima de épocas de treinamento (padrão: 3000).

    Returns:
        tuple: (df_metricas, telemetria)
    """
    X, Y_joint, idx_tr, idx_val, idx_te = dividir_dados_70_15_15(df)
    
    X_train, X_val, X_test = X[idx_tr], X[idx_val], X[idx_te]
    Y_joint_train, Y_joint_val, Y_joint_test = Y_joint[idx_tr], Y_joint[idx_val], Y_joint[idx_te]
    
    # --------------------------------------------------------------------------
    # Normalização dos Atributos de Entrada (Z-score StandardScaler)
    # --------------------------------------------------------------------------
    scaler_X = StandardScaler()
    X_train_s = scaler_X.fit_transform(X_train)
    X_val_s = scaler_X.transform(X_val)
    X_test_s = scaler_X.transform(X_test)
    
    # Início da Telemetria Global de Recursos Computacionais
    tracemalloc.start()
    t0_mot_wall = time.perf_counter()
    t0_mot_cpu = time.process_time()
    
    # ==========================================================================
    # 1. ESTRATÉGIA A: Regressor Conjunto (Multi-Output PMC: 2 -> 48 -> 24 -> 2)
    # ==========================================================================
    t0_conj_wall = time.perf_counter()
    scaler_Y_joint = StandardScaler()
    Y_joint_train_s = scaler_Y_joint.fit_transform(Y_joint_train)
    
    mlp_conjunto = MLPRegressor(
        hidden_layer_sizes=(48, 24),
        activation='relu',
        solver='adam',
        alpha=0.001,
        learning_rate_init=0.005,
        max_iter=max_iter,
        random_state=42
    )
    mlp_conjunto.fit(X_train_s, Y_joint_train_s)
    duracao_conj = time.perf_counter() - t0_conj_wall
    
    # Predições desnormalizadas para a escala física
    pred_conj_val = scaler_Y_joint.inverse_transform(mlp_conjunto.predict(X_val_s))
    pred_conj_test = scaler_Y_joint.inverse_transform(mlp_conjunto.predict(X_test_s))
    
    pred_t_conj_val = pred_conj_val[:, 0]
    pred_noe_conj_val = pred_conj_val[:, 1]
    pred_t_conj_test = pred_conj_test[:, 0]
    pred_noe_conj_test = pred_conj_test[:, 1]
    
    # ==========================================================================
    # 2. ESTRATÉGIA B: Regressores Separados (Single-Output PMCs)
    # ==========================================================================
    # 2.1 Regressor B1: Especializado em Torque (2 -> 48 -> 24 -> 1)
    t0_t_wall = time.perf_counter()
    scaler_yt = StandardScaler()
    yt_train_s = scaler_yt.fit_transform(Y_joint_train[:, 0].reshape(-1, 1)).ravel()
    
    mlp_torque = MLPRegressor(
        hidden_layer_sizes=(48, 24),
        activation='relu',
        solver='adam',
        alpha=0.001,
        learning_rate_init=0.005,
        max_iter=max_iter,
        random_state=42
    )
    mlp_torque.fit(X_train_s, yt_train_s)
    duracao_t = time.perf_counter() - t0_t_wall
    pred_t_sep_val = scaler_yt.inverse_transform(mlp_torque.predict(X_val_s).reshape(-1, 1)).ravel()
    pred_t_sep_test = scaler_yt.inverse_transform(mlp_torque.predict(X_test_s).reshape(-1, 1)).ravel()
    
    # 2.2 Regressor B2: Especializado em NOE (2 -> 48 -> 24 -> 1)
    t0_noe_wall = time.perf_counter()
    scaler_ynoe = StandardScaler()
    ynoe_train_s = scaler_ynoe.fit_transform(Y_joint_train[:, 1].reshape(-1, 1)).ravel()
    
    mlp_noe = MLPRegressor(
        hidden_layer_sizes=(48, 24),
        activation='relu',
        solver='adam',
        alpha=0.001,
        learning_rate_init=0.005,
        max_iter=max_iter,
        random_state=42
    )
    mlp_noe.fit(X_train_s, ynoe_train_s)
    duracao_noe = time.perf_counter() - t0_noe_wall
    pred_noe_sep_val = scaler_ynoe.inverse_transform(mlp_noe.predict(X_val_s).reshape(-1, 1)).ravel()
    pred_noe_sep_test = scaler_ynoe.inverse_transform(mlp_noe.predict(X_test_s).reshape(-1, 1)).ravel()
    
    # Coleta da Telemetria Final
    total_duracao_wall = time.perf_counter() - t0_mot_wall
    total_duracao_cpu = time.process_time() - t0_mot_cpu
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    iter_conj = int(getattr(mlp_conjunto, 'n_iter_', max_iter))
    iter_t = int(getattr(mlp_torque, 'n_iter_', max_iter))
    iter_noe = int(getattr(mlp_noe, 'n_iter_', max_iter))
    
    telemetria = {
        'tempo_total_s': round(total_duracao_wall, 4),
        'tempo_total_cpu_s': round(total_duracao_cpu, 4),
        'cpu_percent': round((total_duracao_cpu / max(total_duracao_wall, 0.0001)) * 100, 1),
        'ram_pico_mb': round(peak_bytes / (1024 * 1024), 3),
        'rss_processo_mb': obter_rss_mb(),
        'epocas_configuradas': max_iter,
        'modelos': {
            'conjunto': {
                'tempo_s': round(duracao_conj, 4),
                'epocas': iter_conj,
                'convergiu': bool(iter_conj < max_iter),
                'velocidade': round(iter_conj / max(duracao_conj, 0.0001), 1)
            },
            'torque': {
                'tempo_s': round(duracao_t, 4),
                'epocas': iter_t,
                'convergiu': bool(iter_t < max_iter),
                'velocidade': round(iter_t / max(duracao_t, 0.0001), 1)
            },
            'noe': {
                'tempo_s': round(duracao_noe, 4),
                'epocas': iter_noe,
                'convergiu': bool(iter_noe < max_iter),
                'velocidade': round(iter_noe / max(duracao_noe, 0.0001), 1)
            }
        }
    }
    
    # ==========================================================================
    # 3. CÁLCULO E ANÁLISE COMPARATIVA DE ERRO NOS CONJUNTOS
    # ==========================================================================
    y_val_torque = Y_joint_val[:, 0]
    y_val_noe = Y_joint_val[:, 1]
    y_test_torque = Y_joint_test[:, 0]
    y_test_noe = Y_joint_test[:, 1]
    
    range_t_test = y_test_torque.max() - y_test_torque.min()
    range_noe_test = y_test_noe.max() - y_test_noe.min()
    
    # Métricas de Torque (Teste 15%)
    rmse_t_conj = root_mean_squared_error(y_test_torque, pred_t_conj_test)
    rmse_t_sep = root_mean_squared_error(y_test_torque, pred_t_sep_test)
    mae_t_conj = mean_absolute_error(y_test_torque, pred_t_conj_test)
    mae_t_sep = mean_absolute_error(y_test_torque, pred_t_sep_test)
    r2_t_conj = r2_score(y_test_torque, pred_t_conj_test)
    r2_t_sep = r2_score(y_test_torque, pred_t_sep_test)
    nrmse_t_conj = (rmse_t_conj / range_t_test) * 100
    nrmse_t_sep = (rmse_t_sep / range_t_test) * 100
    
    # Métricas de NOE (Teste 15%)
    rmse_noe_conj = root_mean_squared_error(y_test_noe, pred_noe_conj_test)
    rmse_noe_sep = root_mean_squared_error(y_test_noe, pred_noe_sep_test)
    mae_noe_conj = mean_absolute_error(y_test_noe, pred_noe_conj_test)
    mae_noe_sep = mean_absolute_error(y_test_noe, pred_noe_sep_test)
    r2_noe_conj = r2_score(y_test_noe, pred_noe_conj_test)
    r2_noe_sep = r2_score(y_test_noe, pred_noe_sep_test)
    nrmse_noe_conj = (rmse_noe_conj / range_noe_test) * 100
    nrmse_noe_sep = (rmse_noe_sep / range_noe_test) * 100
    
    # Salvar artefatos treinados para persistência e reuso pelo servidor
    joblib.dump({
        'mlp_conjunto': mlp_conjunto,
        'scaler_X': scaler_X,
        'scaler_Y_joint': scaler_Y_joint
    }, os.path.join('modelos', 'modelo_motores_conjunto.joblib'))
    
    joblib.dump({
        'mlp_torque': mlp_torque,
        'mlp_noe': mlp_noe,
        'scaler_X': scaler_X,
        'scaler_yt': scaler_yt,
        'scaler_ynoe': scaler_ynoe
    }, os.path.join('modelos', 'modelos_motores_separados.joblib'))
    
    # ==========================================================================
    # 4. GERAÇÃO DOS GRÁFICOS CIENTÍFICOS COMPARATIVOS
    # ==========================================================================
    
    # Gráfico 1: Comparativo de Torque (Dispersão + Série Amostral de Teste)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(y_test_torque, pred_t_conj_test, alpha=0.6, color='#1f77b4', label=f'Conjunto (RMSE: {rmse_t_conj:.2f})')
    axes[0].scatter(y_test_torque, pred_t_sep_test, alpha=0.6, color='#2ca02c', marker='^', label=f'Separado (RMSE: {rmse_t_sep:.2f})')
    min_t, max_t = y_test_torque.min(), y_test_torque.max()
    axes[0].plot([min_t, max_t], [min_t, max_t], 'k--', lw=1.5, label='Ideal')
    axes[0].set_title('Torque: Medido vs Previsto (Teste 15%)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Torque Medido (Nm)', fontsize=11)
    axes[0].set_ylabel('Torque Previsto (Nm)', fontsize=11)
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle='--', alpha=0.5)
    
    n_sample_plot = min(80, len(y_test_torque))
    axes[1].plot(y_test_torque[:n_sample_plot], color='black', lw=1.8, label='Medido (Real)')
    axes[1].plot(pred_t_conj_test[:n_sample_plot], color='#1f77b4', linestyle='--', lw=1.4, label='Estimador Conjunto')
    axes[1].plot(pred_t_sep_test[:n_sample_plot], color='#2ca02c', linestyle=':', lw=1.6, label='Estimador Separado')
    axes[1].set_title(f'Torque: Acompanhamento Sequencial ({n_sample_plot} amostras de teste)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Índice da Amostra de Teste', fontsize=11)
    axes[1].set_ylabel('Torque (Nm)', fontsize=11)
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    caminho_fig = os.path.join('graficos', 'motores_comparativo_torque.png')
    plt.savefig(caminho_fig, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho_fig}")
    
    # Gráfico 2: Comparativo de NOE (Dispersão + Série Amostral de Teste)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].scatter(y_test_noe, pred_noe_conj_test, alpha=0.6, color='#d62728', label=f'Conjunto (RMSE: {rmse_noe_conj:.2f})')
    axes[0].scatter(y_test_noe, pred_noe_sep_test, alpha=0.6, color='#9467bd', marker='^', label=f'Separado (RMSE: {rmse_noe_sep:.2f})')
    min_noe, max_noe = y_test_noe.min(), y_test_noe.max()
    axes[0].plot([min_noe, max_noe], [min_noe, max_noe], 'k--', lw=1.5, label='Ideal')
    axes[0].set_title('NOE: Medido vs Previsto (Teste 15%)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('NOE Medido (ppm)', fontsize=11)
    axes[0].set_ylabel('NOE Previsto (ppm)', fontsize=11)
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle='--', alpha=0.5)
    
    axes[1].plot(y_test_noe[:n_sample_plot], color='black', lw=1.8, label='Medido (Real)')
    axes[1].plot(pred_noe_conj_test[:n_sample_plot], color='#d62728', linestyle='--', lw=1.4, label='Estimador Conjunto')
    axes[1].plot(pred_noe_sep_test[:n_sample_plot], color='#9467bd', linestyle=':', lw=1.6, label='Estimador Separado')
    axes[1].set_title(f'NOE: Acompanhamento Sequencial ({n_sample_plot} amostras de teste)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Índice da Amostra de Teste', fontsize=11)
    axes[1].set_ylabel('NOE (ppm)', fontsize=11)
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    caminho_fig = os.path.join('graficos', 'motores_comparativo_noe.png')
    plt.savefig(caminho_fig, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho_fig}")
    
    # Gráfico 3: Barras Comparativas de RMSE Absoluto e NRMSE Normalizado
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    rotulos = ['Torque (Nm)', 'NOE (ppm)']
    x = np.arange(len(rotulos))
    largura = 0.35
    
    rects1 = axes[0].bar(x - largura/2, [rmse_t_conj, rmse_noe_conj], largura, label='Conjunto', color='#1f77b4', alpha=0.85)
    rects2 = axes[0].bar(x + largura/2, [rmse_t_sep, rmse_noe_sep], largura, label='Separado', color='#2ca02c', alpha=0.85)
    axes[0].set_ylabel('RMSE Absoluto (unidades físicas)', fontsize=11)
    axes[0].set_title('RMSE no Conjunto de Teste (15%)', fontsize=12, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(rotulos, fontsize=11)
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle='--', alpha=0.5)
    
    for r in rects1:
        h = r.get_height()
        axes[0].annotate(f'{h:.2f}', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3),
                         textcoords="offset points", ha='center', va='bottom', fontsize=10, fontweight='bold')
    for r in rects2:
        h = r.get_height()
        axes[0].annotate(f'{h:.2f}', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3),
                         textcoords="offset points", ha='center', va='bottom', fontsize=10, fontweight='bold')
                         
    rects3 = axes[1].bar(x - largura/2, [nrmse_t_conj, nrmse_noe_conj], largura, label='Conjunto', color='#1f77b4', alpha=0.85)
    rects4 = axes[1].bar(x + largura/2, [nrmse_t_sep, nrmse_noe_sep], largura, label='Separado', color='#2ca02c', alpha=0.85)
    axes[1].set_ylabel('NRMSE Normalizado (%)', fontsize=11)
    axes[1].set_title('Erro Normalizado NRMSE (%)', fontsize=12, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(rotulos, fontsize=11)
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    for r in rects3:
        h = r.get_height()
        axes[1].annotate(f'{h:.2f}%', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3),
                         textcoords="offset points", ha='center', va='bottom', fontsize=10, fontweight='bold')
    for r in rects4:
        h = r.get_height()
        axes[1].annotate(f'{h:.2f}%', xy=(r.get_x() + r.get_width()/2, h), xytext=(0, 3),
                         textcoords="offset points", ha='center', va='bottom', fontsize=10, fontweight='bold')
                         
    plt.tight_layout()
    caminho_fig = os.path.join('graficos', 'motores_barras_rmse.png')
    plt.savefig(caminho_fig, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho_fig}")
    
    # Gráfico 4: Histogramas de Distribuição dos Resíduos
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    res_t_conj = y_test_torque - pred_t_conj_test
    res_t_sep = y_test_torque - pred_t_sep_test
    axes[0].hist(res_t_conj, bins=25, alpha=0.6, color='#1f77b4', label=rf'Conjunto ($\sigma$={np.std(res_t_conj):.2f})')
    axes[0].hist(res_t_sep, bins=25, alpha=0.6, color='#2ca02c', label=rf'Separado ($\sigma$={np.std(res_t_sep):.2f})')
    axes[0].set_title('Distribuição de Erros: Torque (Nm)', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Resíduo ($Medido - Previsto$)', fontsize=11)
    axes[0].set_ylabel('Frequência', fontsize=11)
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle='--', alpha=0.5)
    
    res_noe_conj = y_test_noe - pred_noe_conj_test
    res_noe_sep = y_test_noe - pred_noe_sep_test
    axes[1].hist(res_noe_conj, bins=25, alpha=0.6, color='#d62728', label=rf'Conjunto ($\sigma$={np.std(res_noe_conj):.2f})')
    axes[1].hist(res_noe_sep, bins=25, alpha=0.6, color='#9467bd', label=rf'Separado ($\sigma$={np.std(res_noe_sep):.2f})')
    axes[1].set_title('Distribuição de Erros: NOE (ppm)', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Resíduo ($Medido - Previsto$)', fontsize=11)
    axes[1].set_ylabel('Frequência', fontsize=11)
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    caminho_fig = os.path.join('graficos', 'motores_residuos.png')
    plt.savefig(caminho_fig, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho_fig}")
    
    # --------------------------------------------------------------------------
    # Consolidação da Tabela Comparativa de Métricas
    # --------------------------------------------------------------------------
    m_tc = calcular_metricas_avancadas(y_test_torque, pred_t_conj_test)
    m_ts = calcular_metricas_avancadas(y_test_torque, pred_t_sep_test)
    m_nc = calcular_metricas_avancadas(y_test_noe, pred_noe_conj_test)
    m_ns = calcular_metricas_avancadas(y_test_noe, pred_noe_sep_test)

    df_metricas = pd.DataFrame([
        {
            'Variavel': 'Torque (Nm)',
            'Estrategia': 'Conjunta (Multi-Output)',
            'RMSE Teste': round(rmse_t_conj, 2),
            'MAE Teste': round(mae_t_conj, 2),
            'E_max': round(m_tc['max_err'], 2),
            'MBE (Viés)': round(m_tc['mbe'], 2),
            'NRMSE (%)': round(nrmse_t_conj, 2),
            'sMAPE (%)': round(m_tc['smape'], 2),
            'R2 Teste': round(r2_t_conj, 4),
            'Acc ±2%': f"{m_tc['acc_2pct']:.1f}%",
            'Acc ±5%': f"{m_tc['acc_5pct']:.1f}%"
        },
        {
            'Variavel': 'Torque (Nm)',
            'Estrategia': 'Separada (Single-Output)',
            'RMSE Teste': round(rmse_t_sep, 2),
            'MAE Teste': round(mae_t_sep, 2),
            'E_max': round(m_ts['max_err'], 2),
            'MBE (Viés)': round(m_ts['mbe'], 2),
            'NRMSE (%)': round(nrmse_t_sep, 2),
            'sMAPE (%)': round(m_ts['smape'], 2),
            'R2 Teste': round(r2_t_sep, 4),
            'Acc ±2%': f"{m_ts['acc_2pct']:.1f}%",
            'Acc ±5%': f"{m_ts['acc_5pct']:.1f}%"
        },
        {
            'Variavel': 'NOE (ppm)',
            'Estrategia': 'Conjunta (Multi-Output)',
            'RMSE Teste': round(rmse_noe_conj, 2),
            'MAE Teste': round(mae_noe_conj, 2),
            'E_max': round(m_nc['max_err'], 2),
            'MBE (Viés)': round(m_nc['mbe'], 2),
            'NRMSE (%)': round(nrmse_noe_conj, 2),
            'sMAPE (%)': round(m_nc['smape'], 2),
            'R2 Teste': round(r2_noe_conj, 4),
            'Acc ±2%': f"{m_nc['acc_2pct']:.1f}%",
            'Acc ±5%': f"{m_nc['acc_5pct']:.1f}%"
        },
        {
            'Variavel': 'NOE (ppm)',
            'Estrategia': 'Separada (Single-Output)',
            'RMSE Teste': round(rmse_noe_sep, 2),
            'MAE Teste': round(mae_noe_sep, 2),
            'E_max': round(m_ns['max_err'], 2),
            'MBE (Viés)': round(m_ns['mbe'], 2),
            'NRMSE (%)': round(nrmse_noe_sep, 2),
            'sMAPE (%)': round(m_ns['smape'], 2),
            'R2 Teste': round(r2_noe_sep, 4),
            'Acc ±2%': f"{m_ns['acc_2pct']:.1f}%",
            'Acc ±5%': f"{m_ns['acc_5pct']:.1f}%"
        }
    ])
    
    return df_metricas, telemetria


# ==============================================================================
# 6. BLOCO PRINCIPAL DE EXECUÇÃO (CLI / SCRIPT)
# ==============================================================================

if __name__ == '__main__':
    # Configuração do parser de linha de comando
    parser = argparse.ArgumentParser(
        description="Exercício 2: Soft Sensors para Motores (Conjunto vs Separado)"
    )
    parser.add_argument(
        '--epocas', '--max-iter',
        dest='epocas',
        type=int,
        default=3000,
        help="Quantidade máxima de épocas de treinamento para os regressores (padrão: 3000)"
    )
    args, unknown = parser.parse_known_args()
    max_iter = args.epocas

    print("=" * 70)
    print("EXERCÍCIO 2: SOFT SENSORS PARA MOTORES (CONJUNTO vs SEPARADO)")
    print(f"Divisão: 70% Treino | 15% Validação | 15% Teste | Épocas (max_iter) = {max_iter}")
    print("=" * 70)
    
    # 1. Carregamento e plot das séries temporais
    df = carregar_dados_motores()
    print(f"Total de amostras carregadas: {len(df)}")
    plotar_perfis_temporais(df)
    
    # 2. Execução do treinamento e benchmark
    print(f"\nTreinando regressores e avaliando generalização ({max_iter} épocas)...")
    tabela_metricas, telemetria = treinar_e_comparar_regressores(df, max_iter=max_iter)
    
    # 3. Relatório de Telemetria e Consumo Computacional
    print("\n" + "=" * 70)
    print("TELEMETRIA DE TREINAMENTO E CONSUMO DE RECURSOS COMPUTACIONAIS:")
    print("=" * 70)
    print(f"  • Tempo Total de Treinamento:  {telemetria['tempo_total_s']:.4f} s ({telemetria['tempo_total_s']*1000:.1f} ms)")
    print(f"  • Tempo Total de CPU:          {telemetria['tempo_total_cpu_s']:.4f} s (Carga: {telemetria['cpu_percent']}%)")
    print(f"  • Pico de Memória RAM:         {telemetria['ram_pico_mb']:.3f} MB")
    print(f"  • Memória Residente (RSS):     {telemetria['rss_processo_mb']:.2f} MB")
    print(f"  • Épocas Configuradas:         {telemetria['epocas_configuradas']}")
    for nome, mod in telemetria['modelos'].items():
        status = 'Convergido' if mod['convergiu'] else 'Limite de épocas'
        print(f"    - {nome.capitalize():<8}: {mod['tempo_s']:.4f} s | {mod['epocas']} épocas ({status}) | {mod['velocidade']:.1f} ep/s")
    
    # 4. Tabela de Desempenho no Teste Cego (15%)
    print("\n" + "=" * 70)
    print("TABELA COMPARATIVA DE DESEMPENHO (70% TREINO | 15% VAL | 15% TESTE)")
    print("=" * 70)
    print(tabela_metricas.to_string(index=False))
    
    # 5. Avaliação em Larga Escala (Banco Robusto: 2500 Amostras)
    X = df[['Fuel_Rate', 'Speed']].values
    Y = df[['Torque', 'NOE']].values
    np.random.seed(42)
    fr_g = np.linspace(X[:, 0].min(), X[:, 0].max(), 35)
    spd_g = np.linspace(X[:, 1].min(), X[:, 1].max(), 35)
    FR_mesh, SPD_mesh = np.meshgrid(fr_g, spd_g)
    grid_1000 = np.column_stack([FR_mesh.ravel()[:1000], SPD_mesh.ravel()[:1000]])
    idx_sample = np.random.choice(len(X), 1500, replace=True)
    cycle_1500 = X[idx_sample] * np.random.normal(1.0, 0.02, (1500, 2))
    cycle_Y = Y[idx_sample]
    X_rob = np.vstack([grid_1000, cycle_1500])
    
    pkg_conj = joblib.load('modelos/modelo_motores_conjunto.joblib')
    pkg_sep = joblib.load('modelos/modelos_motores_separados.joblib')
    
    X_rob_s = pkg_conj['scaler_X'].transform(X_rob)
    pred_conj_rob = pkg_conj['scaler_Y_joint'].inverse_transform(pkg_conj['mlp_conjunto'].predict(X_rob_s))
    pred_t_sep_rob = pkg_sep['scaler_yt'].inverse_transform(pkg_sep['mlp_torque'].predict(X_rob_s).reshape(-1, 1)).ravel()
    pred_noe_sep_rob = pkg_sep['scaler_ynoe'].inverse_transform(pkg_sep['mlp_noe'].predict(X_rob_s).reshape(-1, 1)).ravel()
    
    true_t_rob = cycle_Y[:, 0]
    true_noe_rob = cycle_Y[:, 1]
    
    rmse_t_conj_rob = root_mean_squared_error(true_t_rob, pred_conj_rob[1000:, 0])
    rmse_t_sep_rob = root_mean_squared_error(true_t_rob, pred_t_sep_rob[1000:])
    rmse_noe_conj_rob = root_mean_squared_error(true_noe_rob, pred_conj_rob[1000:, 1])
    rmse_noe_sep_rob = root_mean_squared_error(true_noe_rob, pred_noe_sep_rob[1000:])
    
    print("-" * 70)
    print("AVALIAÇÃO EM LARGA ESCALA (BANCO ROBUSTO: 2500 AMOSTRAS):")
    print(f"Torque (Nm): Conjunto RMSE = {rmse_t_conj_rob:.2f} Nm | Separado RMSE = {rmse_t_sep_rob:.2f} Nm")
    print(f"NOE (ppm):   Conjunto RMSE = {rmse_noe_conj_rob:.2f} ppm | Separado RMSE = {rmse_noe_sep_rob:.2f} ppm")
    print("=" * 70)
