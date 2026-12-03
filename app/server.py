# -*- coding: utf-8 -*-
"""
==============================================================================
SERVIDOR BACKEND RESTful — SOFT SENSORS STUDIO (LDR & MOTORES)
==============================================================================
Servidor HTTP multi-thread desenvolvido em Python puro (sem dependências de
frameworks pesados como Flask/Django/FastAPI) para hospedar a interface gráfica
web e prover a API REST de treinamento, inferência e telemetria computacional.

Principais Funcionalidades:
1. Suporte Dual de Unidades para LDR:
   - Conversão nativa entre Polegadas (in) e Centímetros (cm) [1 in = 2.54 cm].
2. Telemetria e Monitoramento de Desempenho Computacional:
   - Tempo de relógio (Wall Time via time.perf_counter).
   - Tempo de processador dedicado (CPU Time via time.process_time).
   - Consumo de memória RAM alocada pelo modelo (tracemalloc).
   - Uso de memória residente do processo no SO (RSS via getrusage).
   - Épocas configuradas vs. executadas e velocidade de convergência.
3. Conjuntos de Teste Sintéticos Robustos (Larga Escala):
   - LDR: 1000 amostras com ruído gaussiano sobre curvas spline PCHIP físicas.
   - Motores: 2500 amostras combinando varredura em malha 2D e ciclos transitórios.
4. Roteamento de Endpoints REST e Servidor de Arquivos Estáticos:
   - Servidor estático para HTML5, CSS3 e bibliotecas JS (Plotly.js).
   - Handlers POST para retreino dinâmico com hiperparâmetros configuráveis.
==============================================================================
"""

import os
import sys
import json
import mimetypes
import time
import tracemalloc
from typing import Optional
from urllib.parse import unquote
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

# Diagnóstico de recursos nativo do sistema operacional
try:
    import resource
except ImportError:
    resource = None

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score


# ==============================================================================
# 1. CONSTANTES DE DIRETÓRIO E CONVERSÃO METROLÓGICA
# ==============================================================================

# Diretório base do backend (/app) e raiz do projeto
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)

# Fator padrão internacional de conversão metrológica: 1 polegada = 2.54 cm exatos
INCH_TO_CM = 2.54

# Limites de segurança para operação local do servidor HTTP/API
MAX_BODY_BYTES = 1_048_576  # 1 MiB
ALLOWED_ORIGINS = {'http://127.0.0.1:8000', 'http://localhost:8000'}
VALID_ACTIVATIONS = {'tanh', 'relu', 'logistic', 'identity'}
VALID_SOLVERS = {'lbfgs', 'adam', 'sgd'}


def resolver_arquivo_seguro(raiz: str, caminho_relativo: str) -> Optional[str]:
    """Resolve um caminho relativo dentro de `raiz`, bloqueando path traversal."""
    decodificado = unquote(caminho_relativo or '')
    if '\x00' in decodificado:
        return None
    limpo = decodificado.lstrip('/\\')
    if not limpo:
        return None
    raiz_real = os.path.realpath(raiz)
    alvo_real = os.path.realpath(os.path.join(raiz_real, limpo))
    try:
        dentro = alvo_real != raiz_real and os.path.commonpath([raiz_real, alvo_real]) == raiz_real
    except ValueError:
        return None
    return alvo_real if dentro else None


def _ler_int_faixa(data: dict, chave: str, padrao: int, minimo: int, maximo: int) -> int:
    """Extrai e valida um inteiro dentro do intervalo [minimo, maximo]."""
    bruto = data.get(chave, padrao)
    if isinstance(bruto, bool):
        raise ValueError(f"Parâmetro '{chave}' inválido.")
    try:
        valor = int(bruto)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parâmetro '{chave}' deve ser inteiro.") from exc
    if not (minimo <= valor <= maximo):
        raise ValueError(f"Parâmetro '{chave}' fora do intervalo [{minimo}, {maximo}].")
    return valor


def _ler_float_faixa(data: dict, chave: str, padrao: float, minimo: float, maximo: float) -> float:
    """Extrai e valida um número real finito dentro de [minimo, maximo]."""
    bruto = data.get(chave, padrao)
    if isinstance(bruto, bool):
        raise ValueError(f"Parâmetro '{chave}' inválido.")
    try:
        valor = float(bruto)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parâmetro '{chave}' deve ser numérico.") from exc
    if not (minimo <= valor <= maximo):
        raise ValueError(f"Parâmetro '{chave}' fora do intervalo válido.")
    return valor


def get_current_rss_mb():
    """
    Obtém a memória física residente (Resident Set Size - RSS) do processo em MB.

    Compatível com plataformas macOS (Darwin) que reportam bytes em ru_maxrss,
    e Linux/Unix que reportam quilobytes (KB).

    Returns:
        float: Uso de memória física do processo em Megabytes (MB).
    """
    if resource is not None:
        try:
            ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform == 'darwin':
                return round(ru / (1024.0 * 1024.0), 2)
            else:
                return round(ru / 1024.0, 2)
        except Exception:
            return 0.0
    return 0.0


# ==============================================================================
# 2. ESTADO GLOBAL EM MEMÓRIA (CACHE DE MODELOS E SCALERS)
# ==============================================================================

# Armazena os modelos treinados, transformadores de escala e últimos resultados
# para evitar reprocessamentos e permitir inferências rápidas via API.
STATE = {
    'ldr': {
        'model': None,
        'scaler_X': None,
        'scaler_y': None,
        'last_result': None,
        'interp_v1': None,
        'interp_v2': None
    },
    'motores': {
        'mlp_conjunto': None,
        'mlp_torque': None,
        'mlp_noe': None,
        'scaler_X': None,
        'scaler_Y_joint': None,
        'scaler_yt': None,
        'scaler_ynoe': None,
        'last_result': None
    }
}


# ==============================================================================
# 3. EXTRAÇÃO DE DADOS EXPERIMENTAIS BRUTOS (PLANILHAS EXCEL)
# ==============================================================================

def get_ldr_data():
    """
    Carrega e formata as medições experimentais do sensor óptico diferencial (LDR).

    Lê a planilha 'ball_pt.xlsx', extraindo:
    - Linha 0: Tensões do sensor V1 (Volts).
    - Linha 1: Tensões do sensor V2 (Volts).
    - Linha 2: Posição física real medida da esfera y (Polegadas).

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - X: Matriz 2D de entradas (N, 2) contendo [V1, V2].
            - y_in: Vetor 1D de saídas (N,) contendo a posição em polegadas.
    """
    path = os.path.join(PROJECT_DIR, 'ball_pt.xlsx')
    df_raw = pd.read_excel(path, header=None)
    
    # Extração e conversão dos vetores
    v1 = df_raw.iloc[0, 1:].dropna().values.astype(float)
    v2 = df_raw.iloc[1, 1:].dropna().values.astype(float)
    y_in = df_raw.iloc[2, 1:].dropna().values.astype(float)
    
    X = np.column_stack([v1, v2])
    return X, y_in


def get_motores_data():
    """
    Carrega e formata o banco de testes em dinamômetro do motor de combustão interna.

    Lê a planilha 'motores.xlsx', extraindo:
    - Linha 0: Taxa de Fluxo de Combustível (Fuel Rate - FR) [kg/h].
    - Linha 1: Rotação Angular do Motor (Speed) [rpm].
    - Linha 4: Torque Efetivo do Motor (Torque) [Nm].
    - Linha 5: Emissões de Óxidos de Nitrogênio (NOx / NOE) [ppm].

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - X: Matriz 2D de variáveis manipuladas (N, 2) contendo [FR, Speed].
            - Y: Matriz 2D de variáveis estimadas (N, 2) contendo [Torque, NOE].
    """
    path = os.path.join(PROJECT_DIR, 'motores.xlsx')
    df_raw = pd.read_excel(path, header=None)
    
    fr = df_raw.iloc[0, 2:].dropna().values.astype(float)
    speed = df_raw.iloc[1, 2:].dropna().values.astype(float)
    torque = df_raw.iloc[4, 2:].dropna().values.astype(float)
    noe = df_raw.iloc[5, 2:].dropna().values.astype(float)
    
    X = np.column_stack([fr, speed])
    Y = np.column_stack([torque, noe])
    return X, Y


# ==============================================================================
# 4. CÁLCULO DE MÉTRICAS METROLÓGICAS E DE ENGENHARIA
# ==============================================================================

def compute_comprehensive_metrics(y_true, y_pred, n_params=0):
    """
    Calcula um conjunto amplo de índices estatísticos e metrológicos de calibração.

    Índices Computados:
    - RMSE: Raiz do Erro Quadrático Médio (Root Mean Squared Error).
    - MAE: Erro Absoluto Médio (Mean Absolute Error).
    - Max Error: Pior resíduo pontual observado.
    - MBE: Viés Médio de Estimativa (Mean Bias Error).
    - Std Error: Desvio padrão dos resíduos.
    - R² e R² Ajustado: Coeficiente de determinação penalizado por parâmetros.
    - NRMSE (%): Erro percentual normalizado pelo fundo de escala (Span).
    - sMAPE (%): Erro Percentual Médio Absoluto Simétrico.
    - Acurácia a ±2% e ±5%: Percentual de amostras enquadradas na tolerância industrial.

    Args:
        y_true (np.ndarray): Vetor de valores observados/reais.
        y_pred (np.ndarray): Vetor de predições da rede neural.
        n_params (int, optional): Número total de pesos sinápticos e bias da rede.

    Returns:
        dict: Dicionário formatado com todos os índices arredondados.
    """
    errors = y_true - y_pred
    abs_errors = np.abs(errors)
    n = len(y_true)
    
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    max_error = float(np.max(abs_errors))
    mbe = float(np.mean(errors))
    std_error = float(np.std(errors))
    
    # Coeficiente de Determinação R²
    r2 = float(r2_score(y_true, y_pred))
    if n > n_params + 1 and n_params > 0:
        r2_adj = float(1.0 - (1.0 - r2) * (n - 1) / (n - n_params - 1))
    else:
        r2_adj = r2
        
    # Faixa dinâmica / Fundo de escala (Span)
    y_range = float(np.ptp(y_true)) if np.ptp(y_true) > 0 else 1.0
    nrmse = float((rmse / y_range) * 100.0)
    
    # sMAPE com proteção contra divisão por zero
    denom = np.abs(y_true) + np.abs(y_pred)
    mask = denom > 1e-6
    smape = float(np.mean(2.0 * abs_errors[mask] / denom[mask]) * 100.0) if np.any(mask) else 0.0
    
    # Tolerâncias de conformidade industrial
    acc_2pct = float(np.mean(abs_errors <= 0.02 * y_range) * 100.0)
    acc_5pct = float(np.mean(abs_errors <= 0.05 * y_range) * 100.0)
    
    return {
        'rmse': round(rmse, 4),
        'mae': round(mae, 4),
        'max_error': round(max_error, 4),
        'mbe': round(mbe, 4),
        'std_error': round(std_error, 4),
        'r2': round(r2, 4),
        'r2_adj': round(r2_adj, 4),
        'nrmse_pct': round(nrmse, 2),
        'smape_pct': round(smape, 2),
        'acc_2pct': round(acc_2pct, 1),
        'acc_5pct': round(acc_5pct, 1),
        'y_range': round(y_range, 2)
    }


# ==============================================================================
# 5. GERADORES DE CONJUNTOS DE TESTE ROBUSTOS (BIG DATA SINTÉTICO)
# ==============================================================================

def generate_robust_ldr_test(interp_v1, interp_v2, y_min=0.0, y_max=2.825, n_samples=1000):
    """
    Gera um conjunto denso de 1000 amostras sintéticas realistas para o sensor LDR.

    Utiliza interpolação cúbica com preservação de monotonicidade (PCHIP) sobre a
    física das curvas de resposta dos fotossensores, adicionando ruído gaussiano
    instrumental característico de conversores analógico-digitais (sigma = 15 mV).

    Args:
        interp_v1 (PchipInterpolator): Curva física de resposta do canal V1.
        interp_v2 (PchipInterpolator): Curva física de resposta do canal V2.
        y_min (float): Cota inferior de deslocamento (polegadas).
        y_max (float): Cota superior de deslocamento (polegadas).
        n_samples (int): Quantidade de amostras a gerar (padrão: 1000).

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - X_robust: Matriz (1000, 2) de tensões [V1, V2] sintetizadas.
            - y_dense: Vetor (1000,) com as posições contínuas de referência.
    """
    np.random.seed(42)
    y_dense = np.linspace(y_min, y_max, n_samples)
    
    # Ruído eletrônico de medição
    noise_v1 = np.random.normal(0.0, 0.015, n_samples)
    noise_v2 = np.random.normal(0.0, 0.015, n_samples)
    
    # Saturação instrumental plausível (limites de alimentação)
    v1_dense = np.clip(interp_v1(y_dense) + noise_v1, 0.001, 7.0)
    v2_dense = np.clip(interp_v2(y_dense) + noise_v2, 0.05, 5.0)
    
    X_robust = np.column_stack([v1_dense, v2_dense])
    return X_robust, y_dense


def generate_robust_motores_test(X_real, Y_real, n_samples=2500):
    """
    Gera um banco de testes dinâmico em larga escala (2500 amostras) para motores.

    Composição do Banco:
    - 1000 pontos em grade regular 2D cobrindo todo o envelope operacional.
    - 1500 pontos com perturbações estocásticas dinâmicas simulando condições
      transitórias de estrada e flutuações de carga no eixo do motor.

    Args:
        X_real (np.ndarray): Entradas reais observadas no dinamômetro.
        Y_real (np.ndarray): Respostas reais de torque e emissões.
        n_samples (int): Quantidade total de pontos de estresse (padrão: 2500).

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]:
            - X_robust: Matriz (2500, 2) com [FR, Speed] cobrindo todo o domínio.
            - idx_sample: Índices amostrados para o regime dinâmico transitório.
            - cycle_Y: Ground-truth das 1500 amostras dinâmicas para validação.
    """
    np.random.seed(42)
    
    # 1. Amostragem em Malha 2D (Varredura de regime estacionário)
    fr_grid = np.linspace(X_real[:, 0].min(), X_real[:, 0].max(), 35)
    spd_grid = np.linspace(X_real[:, 1].min(), X_real[:, 1].max(), 35)
    FR_g, SPD_g = np.meshgrid(fr_grid, spd_grid)
    grid_pts = np.column_stack([FR_g.ravel()[:1000], SPD_g.ravel()[:1000]])
    
    # 2. Amostragem com Perturbações Dinâmicas (Ciclo transitório)
    n_sample_cycle = n_samples - 1000
    idx_sample = np.random.choice(len(X_real), n_sample_cycle, replace=True)
    jitter_X = np.random.normal(1.0, 0.02, (n_sample_cycle, 2))
    cycle_pts = X_real[idx_sample] * jitter_X
    cycle_Y = Y_real[idx_sample]
    
    X_robust = np.vstack([grid_pts, cycle_pts])
    return X_robust, idx_sample, cycle_Y


# ==============================================================================
# 6. PIPELINE DE TREINAMENTO E INFERÊNCIA — SENSOR LDR
# ==============================================================================

def train_ldr(n_neurons=4, activation='tanh', solver='lbfgs', alpha=0.005,
              max_iter=4000, train_pct=0.70, val_pct=0.15, test_pct=0.15):
    """
    Executa o ciclo completo de treinamento, telemetria e validação para o sensor LDR.

    Fluxo Metodológico:
    1. Carregamento dos dados brutos e interpolação PCHIP para física de referência.
    2. Particionamento experimental 70% Treino, 15% Validação e 15% Teste Cego.
    3. Normalização Z-score via StandardScaler ajustado exclusivamente no treino.
    4. Estudo de parcimônia estrutural avaliando arquiteturas de 1 a 10 neurônios via BIC.
    5. Benchmarking de telemetria com time.perf_counter, process_time e tracemalloc.
    6. Avaliação dupla de unidades (Polegadas e Centímetros) no teste cego e teste robusto.
    7. Geração da malha da superfície 3D de calibração para renderização no Plotly.js.

    Args:
        n_neurons (int): Quantidade de neurônios na camada oculta.
        activation (str): Função de ativação ('tanh', 'relu', 'logistic').
        solver (str): Otimizador ('lbfgs', 'adam', 'sgd').
        alpha (float): Fator de regularização L2 (Weight Decay).
        max_iter (int): Número máximo de épocas de treinamento.
        train_pct (float): Proporção do conjunto de treino (padrão: 0.70).
        val_pct (float): Proporção do conjunto de validação (padrão: 0.15).
        test_pct (float): Proporção do conjunto de teste (padrão: 0.15).

    Returns:
        dict: Payload JSON completo contendo métricas, pontos, telemetria e superfície 3D.
    """
    X, y_in = get_ldr_data()
    
    # Interpolação física contínua das tensões em função da posição real
    sort_idx = np.argsort(y_in)
    interp_v1 = PchipInterpolator(y_in[sort_idx], X[sort_idx, 0])
    interp_v2 = PchipInterpolator(y_in[sort_idx], X[sort_idx, 1])
    STATE['ldr']['interp_v1'] = interp_v1
    STATE['ldr']['interp_v2'] = interp_v2
    
    # Particionamento estratificado em duas etapas: Treino (70%) vs Temp (30%)
    val_test_ratio = 1.0 - train_pct
    X_train, X_temp, y_train_in, y_temp_in = train_test_split(
        X, y_in, test_size=val_test_ratio, random_state=42
    )
    
    # Divisão equitativa do conjunto temporário: Validação (15%) e Teste (15%)
    test_ratio_of_temp = test_pct / (val_pct + test_pct)
    X_val, X_test, y_val_in, y_test_in = train_test_split(
        X_temp, y_temp_in, test_size=test_ratio_of_temp, random_state=42
    )
    
    # Normalização Z-score
    scaler_X = StandardScaler()
    X_tr_s = scaler_X.fit_transform(X_train)
    X_val_s = scaler_X.transform(X_val)
    X_te_s = scaler_X.transform(X_test)
    
    scaler_y = StandardScaler()
    y_tr_s = scaler_y.fit_transform(y_train_in.reshape(-1, 1)).ravel()
    
    # --------------------------------------------------------------------------
    # Estudo de Parcimônia e Complexidade Estrutural (Critério BIC)
    # --------------------------------------------------------------------------
    parcimonia = []
    max_iter_parc = min(max_iter, 3000)
    for neu in [1, 2, 3, 4, 5, 6, 8, 10]:
        mlp_p = MLPRegressor(
            hidden_layer_sizes=(neu,),
            activation=activation,
            solver=solver,
            alpha=alpha,
            max_iter=max_iter_parc,
            random_state=42
        )
        mlp_p.fit(X_tr_s, y_tr_s)
        
        # Predições despadronizadas
        p_tr_raw = scaler_y.inverse_transform(mlp_p.predict(X_tr_s).reshape(-1, 1)).ravel()
        p_val_raw = scaler_y.inverse_transform(mlp_p.predict(X_val_s).reshape(-1, 1)).ravel()
        
        # Quantidade de parâmetros da arquitetura 2 -> neu -> 1
        n_p = (2 * neu + neu) + (neu * 1 + 1)
        rmse_tr_in = float(root_mean_squared_error(y_train_in, p_tr_raw))
        rmse_val_in = float(root_mean_squared_error(y_val_in, p_val_raw))
        
        # Cálculo do Critério de Informação Bayesiano (BIC)
        bic_p = float(len(X_train) * np.log(max(rmse_tr_in**2, 1e-12)) + n_p * np.log(len(X_train)))
        
        parcimonia.append({
            'neurons': neu,
            'params': n_p,
            'rmse_train_in': round(rmse_tr_in, 5),
            'rmse_train_cm': round(rmse_tr_in * INCH_TO_CM, 5),
            'rmse_val_in': round(rmse_val_in, 5),
            'rmse_val_cm': round(rmse_val_in * INCH_TO_CM, 5),
            'bic': round(bic_p, 2)
        })
        
    # --------------------------------------------------------------------------
    # Treinamento do Modelo Selecionado com Telemetria Computacional
    # --------------------------------------------------------------------------
    tracemalloc.start()
    t0_wall = time.perf_counter()
    t0_cpu = time.process_time()
    
    model = MLPRegressor(
        hidden_layer_sizes=(n_neurons,),
        activation=activation,
        solver=solver,
        alpha=alpha,
        max_iter=max_iter,
        random_state=42
    )
    model.fit(X_tr_s, y_tr_s)
    
    duration_wall = time.perf_counter() - t0_wall
    duration_cpu = time.process_time() - t0_cpu
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    ram_peak_mb = round(peak_bytes / (1024.0 * 1024.0), 3)
    epochs_executed = int(getattr(model, 'n_iter_', max_iter))
    converged = bool(epochs_executed < max_iter)
    speed_eps = round(epochs_executed / max(duration_wall, 0.0001), 1)
    
    telemetry = {
        'training_time_s': round(duration_wall, 4),
        'training_time_ms': round(duration_wall * 1000.0, 1),
        'cpu_time_s': round(duration_cpu, 4),
        'cpu_percent': round((duration_cpu / max(duration_wall, 0.0001)) * 100.0, 1),
        'ram_peak_mb': ram_peak_mb,
        'process_rss_mb': get_current_rss_mb(),
        'epochs_configured': max_iter,
        'epochs_executed': epochs_executed,
        'converged': converged,
        'speed_epochs_per_sec': speed_eps
    }
    
    # --------------------------------------------------------------------------
    # Inferência e Métricas em Múltiplas Unidades
    # --------------------------------------------------------------------------
    pred_tr_in = scaler_y.inverse_transform(model.predict(X_tr_s).reshape(-1, 1)).ravel()
    pred_val_in = scaler_y.inverse_transform(model.predict(X_val_s).reshape(-1, 1)).ravel()
    pred_te_in = scaler_y.inverse_transform(model.predict(X_te_s).reshape(-1, 1)).ravel()
    
    # Teste de Estresse em Larga Escala (1000 amostras sintéticas)
    X_rob, y_rob_in = generate_robust_ldr_test(
        interp_v1, interp_v2, y_min=y_in.min(), y_max=y_in.max(), n_samples=1000
    )
    X_rob_s = scaler_X.transform(X_rob)
    pred_rob_in = scaler_y.inverse_transform(model.predict(X_rob_s).reshape(-1, 1)).ravel()
    
    rmse_rob_in = float(root_mean_squared_error(y_rob_in, pred_rob_in))
    mae_rob_in = float(mean_absolute_error(y_rob_in, pred_rob_in))
    r2_rob = float(r2_score(y_rob_in, pred_rob_in))
    
    n_params_ldr = (2 * n_neurons + n_neurons) + (n_neurons * 1 + 1)
    detailed_in = compute_comprehensive_metrics(y_test_in, pred_te_in, n_params=n_params_ldr)
    detailed_cm = compute_comprehensive_metrics(y_test_in * INCH_TO_CM, pred_te_in * INCH_TO_CM, n_params=n_params_ldr)
    detailed_rob_in = compute_comprehensive_metrics(y_rob_in, pred_rob_in, n_params=n_params_ldr)
    detailed_rob_cm = compute_comprehensive_metrics(y_rob_in * INCH_TO_CM, pred_rob_in * INCH_TO_CM, n_params=n_params_ldr)
    
    metrics = {
        'n_params': n_params_ldr,
        # Partição de Treino (70%)
        'rmse_train_in': round(float(root_mean_squared_error(y_train_in, pred_tr_in)), 5),
        'rmse_train_cm': round(float(root_mean_squared_error(y_train_in, pred_tr_in)) * INCH_TO_CM, 5),
        'r2_train': round(float(r2_score(y_train_in, pred_tr_in)), 5),
        # Partição de Validação (15%)
        'rmse_val_in': round(float(root_mean_squared_error(y_val_in, pred_val_in)), 5),
        'rmse_val_cm': round(float(root_mean_squared_error(y_val_in, pred_val_in)) * INCH_TO_CM, 5),
        'r2_val': round(float(r2_score(y_val_in, pred_val_in)), 5),
        # Partição de Teste Cego (15%)
        'rmse_test_in': round(float(root_mean_squared_error(y_test_in, pred_te_in)), 5),
        'rmse_test_cm': round(float(root_mean_squared_error(y_test_in, pred_te_in)) * INCH_TO_CM, 5),
        'mae_test_in': round(float(mean_absolute_error(y_test_in, pred_te_in)), 5),
        'mae_test_cm': round(float(mean_absolute_error(y_test_in, pred_te_in)) * INCH_TO_CM, 5),
        'r2_test': round(float(r2_score(y_test_in, pred_te_in)), 5),
        # Teste Robusto Sintético (1000 Amostras)
        'robust_samples': 1000,
        'rmse_robust_in': round(rmse_rob_in, 5),
        'rmse_robust_cm': round(rmse_rob_in * INCH_TO_CM, 5),
        'mae_robust_in': round(mae_rob_in, 5),
        'mae_robust_cm': round(mae_rob_in * INCH_TO_CM, 5),
        'r2_robust': round(r2_rob, 5),
        # Pacotes Metrológicos Avançados
        'detailed_in': detailed_in,
        'detailed_cm': detailed_cm,
        'detailed_rob_in': detailed_rob_in,
        'detailed_rob_cm': detailed_rob_cm,
        # Estatísticas de Amostras
        'n_train': len(y_train_in),
        'n_val': len(y_val_in),
        'n_test': len(y_test_in)
    }
    
    # --------------------------------------------------------------------------
    # Estruturação dos Dados de Dispersão e Superfície 3D
    # --------------------------------------------------------------------------
    def pack_points(X_sub, y_sub, pred_sub, tag):
        """Empacota os pontos para visualização no gráfico interativo de calibração."""
        return [{
            'v1': round(float(X_sub[i, 0]), 3),
            'v2': round(float(X_sub[i, 1]), 3),
            'y_true_in': round(float(y_sub[i]), 4),
            'y_true_cm': round(float(y_sub[i] * INCH_TO_CM), 4),
            'y_pred_in': round(float(pred_sub[i]), 4),
            'y_pred_cm': round(float(pred_sub[i] * INCH_TO_CM), 4),
            'error_in': round(float(y_sub[i] - pred_sub[i]), 4),
            'error_cm': round(float((y_sub[i] - pred_sub[i]) * INCH_TO_CM), 4),
            'split': tag
        } for i in range(len(y_sub))]
        
    points = (
        pack_points(X_train, y_train_in, pred_tr_in, 'Treino (70%)') +
        pack_points(X_val, y_val_in, pred_val_in, 'Validação (15%)') +
        pack_points(X_test, y_test_in, pred_te_in, 'Teste (15%)')
    )
              
    # Geração de grade para renderização da Superfície 3D (V1 x V2 -> Posição)
    v1_grid = np.linspace(X[:, 0].min(), X[:, 0].max(), 35)
    v2_grid = np.linspace(X[:, 1].min(), X[:, 1].max(), 35)
    V1_g, V2_g = np.meshgrid(v1_grid, v2_grid)
    grid_coords = np.column_stack([V1_g.ravel(), V2_g.ravel()])
    grid_coords_s = scaler_X.transform(grid_coords)
    y_surf_s = model.predict(grid_coords_s)
    Y_surf_in = scaler_y.inverse_transform(y_surf_s.reshape(-1, 1)).reshape(V1_g.shape)
    Y_surf_cm = Y_surf_in * INCH_TO_CM
    
    surface_data = {
        'v1': v1_grid.tolist(),
        'v2': v2_grid.tolist(),
        'z_in': Y_surf_in.tolist(),
        'z_cm': Y_surf_cm.tolist(),
        'scatter': [{
            'x': round(float(X[i, 0]), 3),
            'y': round(float(X[i, 1]), 3),
            'z_in': round(float(y_in[i]), 4),
            'z_cm': round(float(y_in[i] * INCH_TO_CM), 4)
        } for i in range(len(y_in))]
    }
    
    # Subamostra leve do conjunto de teste robusto para renderização ágil no navegador
    robust_plot_pts = [{
        'v1': round(float(X_rob[i, 0]), 3),
        'v2': round(float(X_rob[i, 1]), 3),
        'y_true_in': round(float(y_rob_in[i]), 3),
        'y_true_cm': round(float(y_rob_in[i] * INCH_TO_CM), 3),
        'y_pred_in': round(float(pred_rob_in[i]), 3),
        'y_pred_cm': round(float(pred_rob_in[i] * INCH_TO_CM), 3)
    } for i in range(0, len(y_rob_in), 12)]
    
    # Atualização do cache de estado global
    STATE['ldr']['model'] = model
    STATE['ldr']['scaler_X'] = scaler_X
    STATE['ldr']['scaler_y'] = scaler_y
    STATE['ldr']['last_result'] = {
        'metrics': metrics,
        'points': points,
        'parsimony': parcimonia,
        'surface': surface_data,
        'robust_plot': robust_plot_pts,
        'telemetry': telemetry
    }
    
    return STATE['ldr']['last_result']


# ==============================================================================
# 7. PIPELINE DE TREINAMENTO E INFERÊNCIA — MOTORES (MULTI VS SINGLE-OUTPUT)
# ==============================================================================

def train_motores(hidden_1=48, hidden_2=24, lr=0.005, max_iter=2500,
                  train_pct=0.70, val_pct=0.15, test_pct=0.15):
    """
    Treina e compara exaustivamente as Estratégias Conjunta e Separada para motores.

    Estratégias Analisadas:
    - Estratégia A: Rede Conjunta Multi-Output MLP(48, 24) com saída [Torque, NOE].
    - Estratégia B: Redes Especializadas Single-Output independentes para Torque e NOE.

    Recursos e Telemetria:
    - Medição de tempo e RAM individual para cada uma das 3 redes neurais.
    - Avaliação das predições em ordem cronológica de bancada, por magnitude e resíduos.
    - Verificação de robustez com 2500 amostras sintéticas dinâmicas.

    Args:
        hidden_1 (int): Neurônios na primeira camada oculta (padrão: 48).
        hidden_2 (int): Neurônios na segunda camada oculta (padrão: 24).
        lr (float): Taxa de aprendizado inicial do otimizador Adam (padrão: 0.005).
        max_iter (int): Limite máximo de épocas por modelo.
        train_pct (float): Proporção de treino (padrão: 0.70).
        val_pct (float): Proporção de validação (padrão: 0.15).
        test_pct (float): Proporção de teste (padrão: 0.15).

    Returns:
        dict: Dicionário completo com tabela comparativa, séries temporais e telemetria.
    """
    X, Y = get_motores_data()
    indices = np.arange(len(X))
    
    # Divisão experimental garantindo rastreabilidade cronológica através dos índices
    val_test_ratio = 1.0 - train_pct
    idx_tr, idx_temp = train_test_split(indices, test_size=val_test_ratio, random_state=42)
    test_ratio_of_temp = test_pct / (val_pct + test_pct)
    idx_val, idx_te = train_test_split(idx_temp, test_size=test_ratio_of_temp, random_state=42)
    
    X_train, X_val, X_test = X[idx_tr], X[idx_val], X[idx_te]
    Y_train, Y_val, Y_test = Y[idx_tr], Y[idx_val], Y[idx_te]
    
    # Padronização Z-score dos sinais de entrada (Taxa de Combustível e Rotação)
    scaler_X = StandardScaler()
    X_tr_s = scaler_X.fit_transform(X_train)
    X_val_s = scaler_X.transform(X_val)
    X_te_s = scaler_X.transform(X_test)
    
    # Início do Rastreamento Global de Recursos de Treinamento
    tracemalloc.start()
    t0_mot_wall = time.perf_counter()
    t0_mot_cpu = time.process_time()
    
    # --------------------------------------------------------------------------
    # 1. Estratégia A: Rede Conjunta Multi-Output [Torque + NOE]
    # --------------------------------------------------------------------------
    t0_conj_wall = time.perf_counter()
    scaler_Y_joint = StandardScaler()
    Y_tr_s = scaler_Y_joint.fit_transform(Y_train)
    
    mlp_conj = MLPRegressor(
        hidden_layer_sizes=(hidden_1, hidden_2),
        activation='relu',
        solver='adam',
        alpha=0.001,
        learning_rate_init=lr,
        max_iter=max_iter,
        random_state=42
    )
    mlp_conj.fit(X_tr_s, Y_tr_s)
    time_conj = time.perf_counter() - t0_conj_wall
    
    pred_conj_val = scaler_Y_joint.inverse_transform(mlp_conj.predict(X_val_s))
    pred_conj_te = scaler_Y_joint.inverse_transform(mlp_conj.predict(X_te_s))
    
    # --------------------------------------------------------------------------
    # 2. Estratégia B: Redes Separadas Single-Output Especializadas
    # --------------------------------------------------------------------------
    # 2.1 Especialista em Torque
    t0_t_wall = time.perf_counter()
    scaler_yt = StandardScaler()
    yt_tr_s = scaler_yt.fit_transform(Y_train[:, 0].reshape(-1, 1)).ravel()
    
    mlp_t = MLPRegressor(
        hidden_layer_sizes=(hidden_1, hidden_2),
        activation='relu',
        solver='adam',
        alpha=0.001,
        learning_rate_init=lr,
        max_iter=max_iter,
        random_state=42
    )
    mlp_t.fit(X_tr_s, yt_tr_s)
    time_t = time.perf_counter() - t0_t_wall
    
    pred_t_val = scaler_yt.inverse_transform(mlp_t.predict(X_val_s).reshape(-1, 1)).ravel()
    pred_t_te = scaler_yt.inverse_transform(mlp_t.predict(X_te_s).reshape(-1, 1)).ravel()
    
    # 2.2 Especialista em Emissões de NOE (NOx)
    t0_noe_wall = time.perf_counter()
    scaler_ynoe = StandardScaler()
    ynoe_tr_s = scaler_ynoe.fit_transform(Y_train[:, 1].reshape(-1, 1)).ravel()
    
    mlp_noe = MLPRegressor(
        hidden_layer_sizes=(hidden_1, hidden_2),
        activation='relu',
        solver='adam',
        alpha=0.001,
        learning_rate_init=lr,
        max_iter=max_iter,
        random_state=42
    )
    mlp_noe.fit(X_tr_s, ynoe_tr_s)
    time_noe = time.perf_counter() - t0_noe_wall
    
    pred_noe_val = scaler_ynoe.inverse_transform(mlp_noe.predict(X_val_s).reshape(-1, 1)).ravel()
    pred_noe_te = scaler_ynoe.inverse_transform(mlp_noe.predict(X_te_s).reshape(-1, 1)).ravel()
    
    # Conclusão do Monitoramento de Recursos Computacionais
    total_mot_wall = time.perf_counter() - t0_mot_wall
    total_mot_cpu = time.process_time() - t0_mot_cpu
    _, mot_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    
    n_iter_conj = int(getattr(mlp_conj, 'n_iter_', max_iter))
    n_iter_t = int(getattr(mlp_t, 'n_iter_', max_iter))
    n_iter_noe = int(getattr(mlp_noe, 'n_iter_', max_iter))
    
    telemetry_mot = {
        'training_time_s': round(total_mot_wall, 4),
        'training_time_ms': round(total_mot_wall * 1000.0, 1),
        'cpu_time_s': round(total_mot_cpu, 4),
        'cpu_percent': round((total_mot_cpu / max(total_mot_wall, 0.0001)) * 100.0, 1),
        'ram_peak_mb': round(mot_peak_bytes / (1024.0 * 1024.0), 3),
        'process_rss_mb': get_current_rss_mb(),
        'epochs_configured': max_iter,
        'models': {
            'conjunto': {
                'name': 'Rede Conjunta (Multi-Output: Torque + NOE)',
                'epochs_executed': n_iter_conj,
                'converged': bool(n_iter_conj < max_iter),
                'time_s': round(time_conj, 4),
                'speed_epochs_per_sec': round(n_iter_conj / max(time_conj, 0.0001), 1)
            },
            'torque': {
                'name': 'Rede Separada Torque (Single-Output)',
                'epochs_executed': n_iter_t,
                'converged': bool(n_iter_t < max_iter),
                'time_s': round(time_t, 4),
                'speed_epochs_per_sec': round(n_iter_t / max(time_t, 0.0001), 1)
            },
            'noe': {
                'name': 'Rede Separada NOE (Single-Output)',
                'epochs_executed': n_iter_noe,
                'converged': bool(n_iter_noe < max_iter),
                'time_s': round(time_noe, 4),
                'speed_epochs_per_sec': round(n_iter_noe / max(time_noe, 0.0001), 1)
            }
        }
    }
    
    # --------------------------------------------------------------------------
    # Avaliação Metrológica no Teste Cego e Teste Robusto Sintético
    # --------------------------------------------------------------------------
    y_val_t, y_te_t = Y_val[:, 0], Y_test[:, 0]
    y_val_noe, y_te_noe = Y_val[:, 1], Y_test[:, 1]
    
    # Teste Robusto em Larga Escala (2500 Amostras Sintéticas)
    X_rob, idx_rob_sample, Y_rob_cycle = generate_robust_motores_test(X, Y, n_samples=2500)
    X_rob_s = scaler_X.transform(X_rob)
    
    pred_conj_rob = scaler_Y_joint.inverse_transform(mlp_conj.predict(X_rob_s))
    pred_t_sep_rob = scaler_yt.inverse_transform(mlp_t.predict(X_rob_s).reshape(-1, 1)).ravel()
    pred_noe_sep_rob = scaler_ynoe.inverse_transform(mlp_noe.predict(X_rob_s).reshape(-1, 1)).ravel()
    
    # Amostras transitórias com ground-truth perturbado (1500 pontos)
    true_t_rob = Y_rob_cycle[:, 0]
    true_noe_rob = Y_rob_cycle[:, 1]
    
    # Cálculo das métricas aprofundadas
    n_params_mot = (2 * hidden_1 + hidden_1) + (hidden_1 * hidden_2 + hidden_2) + (hidden_2 * 1 + 1)
    t_conj_m = compute_comprehensive_metrics(y_te_t, pred_conj_te[:, 0], n_params=n_params_mot)
    t_sep_m = compute_comprehensive_metrics(y_te_t, pred_t_te, n_params=n_params_mot)
    noe_conj_m = compute_comprehensive_metrics(y_te_noe, pred_conj_te[:, 1], n_params=n_params_mot)
    noe_sep_m = compute_comprehensive_metrics(y_te_noe, pred_noe_te, n_params=n_params_mot)

    t_conj_rob_m = compute_comprehensive_metrics(true_t_rob, pred_conj_rob[1000:, 0], n_params=n_params_mot)
    t_sep_rob_m = compute_comprehensive_metrics(true_t_rob, pred_t_sep_rob[1000:], n_params=n_params_mot)
    noe_conj_rob_m = compute_comprehensive_metrics(true_noe_rob, pred_conj_rob[1000:, 1], n_params=n_params_mot)
    noe_sep_rob_m = compute_comprehensive_metrics(true_noe_rob, pred_noe_sep_rob[1000:], n_params=n_params_mot)

    # Montagem da Tabela Comparativa de Estratégias
    comparison_table = [
        {
            'target': 'Torque (Nm)',
            'strategy': 'Conjunta (Multi-Output)',
            'rmse_val': round(float(root_mean_squared_error(y_val_t, pred_conj_val[:, 0])), 2),
            'rmse_test': t_conj_m['rmse'],
            'mae_test': t_conj_m['mae'],
            'max_error': t_conj_m['max_error'],
            'mbe': t_conj_m['mbe'],
            'std_error': t_conj_m['std_error'],
            'r2_test': t_conj_m['r2'],
            'r2_adj': t_conj_m['r2_adj'],
            'nrmse_test': t_conj_m['nrmse_pct'],
            'smape_test': t_conj_m['smape_pct'],
            'acc_2pct': t_conj_m['acc_2pct'],
            'acc_5pct': t_conj_m['acc_5pct'],
            'rmse_robust': t_conj_rob_m['rmse'],
            'mae_robust': t_conj_rob_m['mae'],
            'acc_5pct_robust': t_conj_rob_m['acc_5pct']
        },
        {
            'target': 'Torque (Nm)',
            'strategy': 'Separada (Single-Output)',
            'rmse_val': round(float(root_mean_squared_error(y_val_t, pred_t_val)), 2),
            'rmse_test': t_sep_m['rmse'],
            'mae_test': t_sep_m['mae'],
            'max_error': t_sep_m['max_error'],
            'mbe': t_sep_m['mbe'],
            'std_error': t_sep_m['std_error'],
            'r2_test': t_sep_m['r2'],
            'r2_adj': t_sep_m['r2_adj'],
            'nrmse_test': t_sep_m['nrmse_pct'],
            'smape_test': t_sep_m['smape_pct'],
            'acc_2pct': t_sep_m['acc_2pct'],
            'acc_5pct': t_sep_m['acc_5pct'],
            'rmse_robust': t_sep_rob_m['rmse'],
            'mae_robust': t_sep_rob_m['mae'],
            'acc_5pct_robust': t_sep_rob_m['acc_5pct']
        },
        {
            'target': 'NOE (ppm)',
            'strategy': 'Conjunta (Multi-Output)',
            'rmse_val': round(float(root_mean_squared_error(y_val_noe, pred_conj_val[:, 1])), 2),
            'rmse_test': noe_conj_m['rmse'],
            'mae_test': noe_conj_m['mae'],
            'max_error': noe_conj_m['max_error'],
            'mbe': noe_conj_m['mbe'],
            'std_error': noe_conj_m['std_error'],
            'r2_test': noe_conj_m['r2'],
            'r2_adj': noe_conj_m['r2_adj'],
            'nrmse_test': noe_conj_m['nrmse_pct'],
            'smape_test': noe_conj_m['smape_pct'],
            'acc_2pct': noe_conj_m['acc_2pct'],
            'acc_5pct': noe_conj_m['acc_5pct'],
            'rmse_robust': noe_conj_rob_m['rmse'],
            'mae_robust': noe_conj_rob_m['mae'],
            'acc_5pct_robust': noe_conj_rob_m['acc_5pct']
        },
        {
            'target': 'NOE (ppm)',
            'strategy': 'Separada (Single-Output)',
            'rmse_val': round(float(root_mean_squared_error(y_val_noe, pred_noe_val)), 2),
            'rmse_test': noe_sep_m['rmse'],
            'mae_test': noe_sep_m['mae'],
            'max_error': noe_sep_m['max_error'],
            'mbe': noe_sep_m['mbe'],
            'std_error': noe_sep_m['std_error'],
            'r2_test': noe_sep_m['r2'],
            'r2_adj': noe_sep_m['r2_adj'],
            'nrmse_test': noe_sep_m['nrmse_pct'],
            'smape_test': noe_sep_m['smape_pct'],
            'acc_2pct': noe_sep_m['acc_2pct'],
            'acc_5pct': noe_sep_m['acc_5pct'],
            'rmse_robust': noe_sep_rob_m['rmse'],
            'mae_robust': noe_sep_rob_m['mae'],
            'acc_5pct_robust': noe_sep_rob_m['acc_5pct']
        }
    ]
    
    # --------------------------------------------------------------------------
    # Organização de Séries Temporais e Visualizações
    # --------------------------------------------------------------------------
    # 1. Ordem Cronológica Real do Teste em Bancada
    sort_time = np.argsort(idx_te)
    
    # 2. Ordem de Magnitude (Visualização Contínua sem zigue-zague)
    sort_t_mag = np.argsort(y_te_t)
    sort_noe_mag = np.argsort(y_te_noe)
    
    test_timeline = {
        # Modo 1: Série Cronológica (Sequência original dos ensaios)
        'chrono': {
            'sample_idx': [int(idx_te[i]) for i in sort_time],
            'torque_true': [round(float(y_te_t[i]), 2) for i in sort_time],
            'torque_conj': [round(float(pred_conj_te[i, 0]), 2) for i in sort_time],
            'torque_sep': [round(float(pred_t_te[i]), 2) for i in sort_time],
            'noe_true': [round(float(y_te_noe[i]), 2) for i in sort_time],
            'noe_conj': [round(float(pred_conj_te[i, 1]), 2) for i in sort_time],
            'noe_sep': [round(float(pred_noe_te[i]), 2) for i in sort_time],
        },
        # Modo 2: Curvas Ordenadas por Intensidade
        'sorted_torque': {
            'rank': list(range(1, len(y_te_t) + 1)),
            'true': [round(float(y_te_t[i]), 2) for i in sort_t_mag],
            'conj': [round(float(pred_conj_te[i, 0]), 2) for i in sort_t_mag],
            'sep': [round(float(pred_t_te[i]), 2) for i in sort_t_mag],
        },
        'sorted_noe': {
            'rank': list(range(1, len(y_te_noe) + 1)),
            'true': [round(float(y_te_noe[i]), 2) for i in sort_noe_mag],
            'conj': [round(float(pred_conj_te[i, 1]), 2) for i in sort_noe_mag],
            'sep': [round(float(pred_noe_te[i]), 2) for i in sort_noe_mag],
        },
        # Modo 3: Análise de Resíduos (Valor Medido - Valor Previsto)
        'errors': {
            'sample_idx': [int(idx_te[i]) for i in sort_time],
            'err_t_conj': [round(float(y_te_t[i] - pred_conj_te[i, 0]), 2) for i in sort_time],
            'err_t_sep': [round(float(y_te_t[i] - pred_t_te[i]), 2) for i in sort_time],
            'err_noe_conj': [round(float(y_te_noe[i] - pred_conj_te[i, 1]), 2) for i in sort_time],
            'err_noe_sep': [round(float(y_te_noe[i] - pred_noe_te[i]), 2) for i in sort_time],
        }
    }
    
    # Atualização do cache de estado global
    STATE['motores']['mlp_conjunto'] = mlp_conj
    STATE['motores']['mlp_torque'] = mlp_t
    STATE['motores']['mlp_noe'] = mlp_noe
    STATE['motores']['scaler_X'] = scaler_X
    STATE['motores']['scaler_Y_joint'] = scaler_Y_joint
    STATE['motores']['scaler_yt'] = scaler_yt
    STATE['motores']['scaler_ynoe'] = scaler_ynoe
    STATE['motores']['last_result'] = {
        'table': comparison_table,
        'timeline': test_timeline,
        'n_train': len(idx_tr),
        'n_val': len(idx_val),
        'n_test': len(idx_te),
        'robust_samples': len(X_rob),
        'telemetry': telemetry_mot
    }
    
    return STATE['motores']['last_result']


# ==============================================================================
# 8. CONTROLADOR DE REQUISIÇÕES HTTP REST E ARQUIVOS ESTÁTICOS
# ==============================================================================

class CustomHandler(BaseHTTPRequestHandler):
    """
    Handler HTTP com suporte a CORS, arquivos estáticos e rotas de API JSON.
    """

    def end_headers(self):
        """Adiciona cabeçalhos CORS restritos a origens locais autorizadas."""
        origin = self.headers.get('Origin')
        if origin in ALLOWED_ORIGINS:
            self.send_header('Access-Control-Allow-Origin', origin)
        else:
            self.send_header('Access-Control-Allow-Origin', 'http://127.0.0.1:8000')
        self.send_header('Vary', 'Origin')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

    def _send_json_error(self, status_code: int, message: str):
        """Envia resposta JSON padronizada para erros de requisição ou servidor."""
        self.send_response(status_code)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps({'error': message}).encode('utf-8'))

    def do_OPTIONS(self):
        """Responde às requisições preflight de CORS."""
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        """
        Roteia requisições GET para verificação de status e arquivos estáticos.
        """
        clean_path = self.path.split('?')[0]
        
        # Endpoint de Health-Check
        if clean_path == '/api/status':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({'status': 'online', 'exercises': ['ldr', 'motores', 'trafos', 'carga_eletrica']}).encode('utf-8'))
            return

        if clean_path == '/api/trafos/results':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            trafos_info = {
                'exercise': 'Questão 6 - Classificação de Óleo Mineral com PMC',
                'epocas_t1': 588,
                'epocas_t2': 713,
                'mse_final_t1': 0.049994,
                'mse_final_t2': 0.049965,
                'acuracia_treino': 1.0,
                'test_classifications': [
                    {'amostra': 1, 'x': [-0.3565, 0.0620, 5.9891], 'y_t1': -0.9979, 'classe_t1': 'C1 (-1)', 'y_t2': -0.9990, 'classe_t2': 'C1 (-1)'},
                    {'amostra': 2, 'x': [-0.7842, 1.1267, 5.5912], 'y_t1': 0.9798, 'classe_t1': 'C2 (+1)', 'y_t2': 0.9885, 'classe_t2': 'C2 (+1)'},
                    {'amostra': 3, 'x': [0.3012, 0.5611, 5.8234], 'y_t1': 0.9918, 'classe_t1': 'C2 (+1)', 'y_t2': 0.9955, 'classe_t2': 'C2 (+1)'},
                    {'amostra': 4, 'x': [0.7757, 1.0648, 8.0677], 'y_t1': 0.9983, 'classe_t1': 'C2 (+1)', 'y_t2': 0.9991, 'classe_t2': 'C2 (+1)'},
                    {'amostra': 5, 'x': [0.1570, 0.8028, 6.3040], 'y_t1': 0.9934, 'classe_t1': 'C2 (+1)', 'y_t2': 0.9958, 'classe_t2': 'C2 (+1)'},
                    {'amostra': 6, 'x': [-0.7014, 1.0316, 3.6005], 'y_t1': 0.9991, 'classe_t1': 'C2 (+1)', 'y_t2': 0.9998, 'classe_t2': 'C2 (+1)'},
                    {'amostra': 7, 'x': [0.3748, 0.1536, 6.1537], 'y_t1': -0.8179, 'classe_t1': 'C1 (-1)', 'y_t2': -0.9132, 'classe_t2': 'C1 (-1)'},
                    {'amostra': 8, 'x': [-0.6920, 0.9404, 4.4058], 'y_t1': 0.9971, 'classe_t1': 'C2 (+1)', 'y_t2': 0.9993, 'classe_t2': 'C2 (+1)'},
                    {'amostra': 9, 'x': [-1.3970, 0.7141, 4.9263], 'y_t1': -0.9959, 'classe_t1': 'C1 (-1)', 'y_t2': -0.9949, 'classe_t2': 'C1 (-1)'},
                    {'amostra': 10, 'x': [-1.8842, -0.2805, 1.2548], 'y_t1': -0.9996, 'classe_t1': 'C1 (-1)', 'y_t2': -0.9995, 'classe_t2': 'C1 (-1)'}
                ]
            }
            self.wfile.write(json.dumps(trafos_info).encode('utf-8'))
            return

        if clean_path == '/api/carga/results':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            carga_info = {
                'exercise': 'Questão 7 - Previsor Neural de Carga Elétrica',
                'horizonte': '1 a 24 horas recursivas à frente',
                'teste_cego_dias': 7,
                'rmse_recursivo_24h': 242.61,
                'mape_recursivo_24h': 6.57,
                'rmse_1_passo': 49.09,
                'mape_1_passo': 1.38,
                'baseline_persistencia_24h_rmse': 285.18,
                'baseline_persistencia_24h_mape': 6.92
            }
            self.wfile.write(json.dumps(carga_info).encode('utf-8'))
            return
            
        # Resolução segura de arquivos estáticos e gráficos (bloqueia path traversal)
        static_dir = os.path.join(BASE_DIR, 'static')
        if clean_path in ['/', '/index.html']:
            filepath = resolver_arquivo_seguro(static_dir, 'index.html')
        elif clean_path.startswith('/graficos/'):
            filepath = resolver_arquivo_seguro(
                os.path.join(PROJECT_DIR, 'graficos'),
                clean_path[len('/graficos/'):]
            )
        else:
            filepath = resolver_arquivo_seguro(static_dir, clean_path)

        if filepath is None:
            self.send_response(403)
            self.end_headers()
            self.wfile.write(b"403 Forbidden")
            return

        if os.path.exists(filepath) and os.path.isfile(filepath):
            mime_type, _ = mimetypes.guess_type(filepath)
            self.send_response(200)
            self.send_header('Content-Type', mime_type or 'application/octet-stream')
            self.end_headers()
            with open(filepath, 'rb') as f:
                self.wfile.write(f.read())
        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"404 Not Found")

    def do_POST(self):
        """
        Roteia requisições POST para treinamento e inferência dos modelos.
        """
        clean_path = self.path.split('?')[0]
        raw_length = self.headers.get('Content-Length', '0')
        try:
            content_length = int(raw_length)
        except ValueError:
            self._send_json_error(400, 'Cabeçalho Content-Length inválido.')
            return
        if content_length < 0:
            self._send_json_error(400, 'Cabeçalho Content-Length negativo.')
            return
        if content_length > MAX_BODY_BYTES:
            self._send_json_error(413, 'Corpo da requisição excede o limite de 1 MiB.')
            return

        body = self.rfile.read(content_length) if content_length > 0 else b'{}'
        try:
            data = json.loads(body.decode('utf-8')) if body else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json_error(400, 'JSON inválido no corpo da requisição.')
            return
        if not isinstance(data, dict):
            self._send_json_error(400, 'O corpo JSON deve ser um objeto.')
            return

        try:
            # ------------------------------------------------------------------
            # 1. Rota de Retreino do LDR
            # ------------------------------------------------------------------
            if clean_path == '/api/ldr/train':
                n_neurons = _ler_int_faixa(data, 'n_neurons', 4, 1, 64)
                activation = str(data.get('activation', 'tanh'))
                solver = str(data.get('solver', 'lbfgs'))
                if activation not in VALID_ACTIVATIONS:
                    raise ValueError("Parâmetro 'activation' inválido.")
                if solver not in VALID_SOLVERS:
                    raise ValueError("Parâmetro 'solver' inválido.")
                alpha = _ler_float_faixa(data, 'alpha', 0.005, 1e-8, 10.0)
                max_iter = _ler_int_faixa(data, 'max_iter', 4000, 1, 10000)

                res = train_ldr(
                    n_neurons=n_neurons,
                    activation=activation,
                    solver=solver,
                    alpha=alpha,
                    max_iter=max_iter
                )

                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(res).encode('utf-8'))

            # ------------------------------------------------------------------
            # 2. Rota de Inferência Pontual do LDR
            # ------------------------------------------------------------------
            elif clean_path == '/api/ldr/predict':
                v1 = _ler_float_faixa(data, 'v1', 2.0, -100.0, 100.0)
                v2 = _ler_float_faixa(data, 'v2', 4.0, -100.0, 100.0)

                # Garante que o modelo esteja instanciado
                if STATE['ldr']['model'] is None:
                    train_ldr()

                model = STATE['ldr']['model']
                sc_X = STATE['ldr']['scaler_X']
                sc_y = STATE['ldr']['scaler_y']

                inp_s = sc_X.transform([[v1, v2]])
                pred_s = model.predict(inp_s)
                y_pred_in = float(sc_y.inverse_transform(pred_s.reshape(-1, 1))[0][0])
                y_pred_cm = float(y_pred_in * INCH_TO_CM)

                resp = {
                    'v1': v1,
                    'v2': v2,
                    'y_pred_in': round(y_pred_in, 4),
                    'y_pred_cm': round(y_pred_cm, 4)
                }

                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(resp).encode('utf-8'))

            # ------------------------------------------------------------------
            # 3. Rota de Retreino de Motores
            # ------------------------------------------------------------------
            elif clean_path == '/api/motores/train':
                hidden_1 = _ler_int_faixa(data, 'hidden_1', 48, 1, 128)
                hidden_2 = _ler_int_faixa(data, 'hidden_2', 24, 1, 128)
                lr = _ler_float_faixa(data, 'lr', 0.005, 1e-6, 1.0)
                max_iter = _ler_int_faixa(data, 'max_iter', 2500, 1, 10000)

                res = train_motores(
                    hidden_1=hidden_1,
                    hidden_2=hidden_2,
                    lr=lr,
                    max_iter=max_iter
                )

                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(res).encode('utf-8'))

            # ------------------------------------------------------------------
            # 4. Rota de Inferência Pontual de Motores
            # ------------------------------------------------------------------
            elif clean_path == '/api/motores/predict':
                fr = _ler_float_faixa(data, 'fr', 150.0, -1e6, 1e6)
                speed = _ler_float_faixa(data, 'speed', 1200.0, -1e6, 1e6)

                if STATE['motores']['mlp_conjunto'] is None:
                    train_motores()

                sc_X = STATE['motores']['scaler_X']
                inp_s = sc_X.transform([[fr, speed]])

                # Predição Conjunta
                pred_conj = STATE['motores']['scaler_Y_joint'].inverse_transform(
                    STATE['motores']['mlp_conjunto'].predict(inp_s)
                )[0]

                # Predições Separadas Especializadas
                pred_t_sep = float(STATE['motores']['scaler_yt'].inverse_transform(
                    STATE['motores']['mlp_torque'].predict(inp_s).reshape(-1, 1)
                )[0][0])

                pred_noe_sep = float(STATE['motores']['scaler_ynoe'].inverse_transform(
                    STATE['motores']['mlp_noe'].predict(inp_s).reshape(-1, 1)
                )[0][0])

                resp = {
                    'fr': fr,
                    'speed': speed,
                    'torque_conj': round(float(pred_conj[0]), 2),
                    'noe_conj': round(float(pred_conj[1]), 2),
                    'torque_sep': round(pred_t_sep, 2),
                    'noe_sep': round(pred_noe_sep, 2)
                }

                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps(resp).encode('utf-8'))

            else:
                self._send_json_error(404, 'Endpoint não encontrado.')
        except ValueError as ve:
            self._send_json_error(400, str(ve))
        except Exception as e:
            print(f"[ERRO INTERNO] {clean_path}: {e}", file=sys.stderr)
            self._send_json_error(500, 'Erro interno ao processar requisição.')


# ==============================================================================
# 9. PONTO DE ENTRADA E INICIALIZAÇÃO DO SERVIDOR
# ==============================================================================

def run_server(port=8000, host='127.0.0.1'):
    """
    Inicializa o servidor HTTP multi-thread após pré-aquecer os modelos em memória.

    Args:
        port (int): Porta de escuta TCP (padrão: 8000).
        host (str): Interface de rede para bind (padrão: '127.0.0.1').
    """
    print("[Inicializando pré-carregamento dos modelos com banco de testes robusto...]")
    train_ldr()
    train_motores()
    
    server_address = (host, port)
    ThreadingHTTPServer.allow_reuse_address = True
    httpd = ThreadingHTTPServer(server_address, CustomHandler)
    
    print("\n" + "=" * 65)
    print(f" Soft Sensors Studio Backend Online: http://127.0.0.1:{port}")
    print("=" * 65 + "\n")
    
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[Servidor finalizado pelo usuário]")
    finally:
        httpd.server_close()


if __name__ == '__main__':
    run_server(port=8000)
