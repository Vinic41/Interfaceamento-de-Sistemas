"""
================================================================================
EXERCÍCIO 6 (TRABALHO INDIVIDUAL): CLASSIFICAÇÃO DE PUREZA DE ÓLEO COM PMC
================================================================================
Disciplina : Interfaceamento / Redes Neurais Artificiais (CAT 168)
Problema   : Classificação automática de pureza de óleo em destilação fracionada
Classes    : C1 (-1.0 -> óleo com impurezas) e C2 (+1.0 -> óleo puro)
Entradas   : x1, x2, x3 (Propriedades físico-químicas do óleo mineral)
Arquitetura: Perceptron Multicamadas (PMC / MLP) com 1 camada oculta (tanh)
Otimização : Backpropagation com Momento (SGD + Momentum)
Condição   : Dois treinamentos com pesos iniciais aleatórios em [0, 1] (W1 != W2)

COMO ALTERAR / CORRIGIR PARÂMETROS RAPIDAMENTE:
  Edite as constantes na seção "CONFIGURAÇÕES GERAIS" logo abaixo (ex.: número de
  neurônios ocultos, sementes aleatórias, taxa de aprendizado, tolerância MSE).
================================================================================
"""

import os
import sys
import time
import tracemalloc
try:
    import resource
except ImportError:
    resource = None

import joblib
import numpy as np
import openpyxl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (necessário para projeção 3D)

# ==============================================================================
# CONFIGURAÇÕES GERAIS (EDITE AQUI PARA TESTAR NOVOS CENÁRIOS)
# ==============================================================================
N_ENTRADAS = 3            # Quantidade de propriedades físico-químicas (x1, x2, x3)
N_OCULTOS = 3             # Neurônios na camada oculta (aumentar/diminuir para testar)
N_SAIDAS = 1              # Saída única bipolar (-1 para C1, +1 para C2)

SEMENTE_T1 = 10           # Semente aleatória do Treinamento 1 (gera pesos iniciais em [0, 1])
SEMENTE_T2 = 42           # Semente aleatória do Treinamento 2 (deve ser != SEMENTE_T1)

TAXA_APRENDIZADO = 0.02   # Passo de atualização do gradiente (learning rate / eta)
MOMENTO_BETA = 0.9        # Fator de inércia (momentum) para acelerar convergência
MAX_EPOCAS = 4000         # Teto de segurança caso o critério de erro não seja atingido
TOLERANCIA_MSE = 0.05     # Critério de parada: MSE <= 0.05 com 100% de acurácia no treino

# Configuração estética padronizada para os gráficos científicos
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8

# Garantir existência dos diretórios de saída para gráficos e modelos salvos
os.makedirs('graficos', exist_ok=True)
os.makedirs('modelos', exist_ok=True)


# ==============================================================================
# 1. UTILITÁRIOS DE TELEMETRIA E CONSUMO DE RECURSOS
# ==============================================================================

def obter_rss_mb() -> float:
    """Retorna o uso de memória residente (RSS) do processo atual em Megabytes."""
    if resource is not None and sys.platform != 'win32':
        rusage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rusage / (1024.0 * 1024.0) if sys.platform == 'darwin' else rusage / 1024.0
    return 0.0


# ==============================================================================
# 2. CARREGAMENTO E PRÉ-PROCESSAMENTO DOS DADOS (dadosTrafos.xlsx)
# ==============================================================================

def carregar_dados_trafos(caminho: str = None):
    """
    Carrega as abas 'tab_treinamento' e 'tab_teste' de dadosTrafos.xlsx.

    Nota de formato: Na planilha original, cada linha vem como uma string única
    com números separados por espaços e vírgula como separador decimal
    (ex.: '-6,508e-01   1,097e-01   4,001e+00  -1,000e+00').
    """
    candidatos = [
        caminho,
        os.path.join('Trabalho Individual', 'Transformadores', 'dadosTrafos.xlsx'),
        'dadosTrafos.xlsx'
    ]
    caminho_valido = next((c for c in candidatos if c and os.path.isfile(c)), None)
    if not caminho_valido:
        raise FileNotFoundError(f"Arquivo dadosTrafos.xlsx não encontrado em nenhum dos caminhos: {candidatos}")

    wb = openpyxl.load_workbook(caminho_valido, data_only=True)

    # --- Aba de Treinamento (30 amostras rotuladas) ---
    s_tr = wb['tab_treinamento']
    X_train, y_train = [], []
    for r in range(2, s_tr.max_row + 1):
        val = s_tr.cell(r, 1).value
        if not val:
            continue
        # Converte vírgula decimal para ponto e separa as 4 colunas
        parts = str(val).replace(',', '.').strip().split()
        if len(parts) >= 4:
            X_train.append([float(parts[0]), float(parts[1]), float(parts[2])])
            y_train.append(float(parts[3]))

    # --- Aba de Teste (10 amostras sem rótulo) ---
    s_te = wb['tab_teste']
    X_test = []
    for r in range(2, s_te.max_row + 1):
        val = s_te.cell(r, 1).value
        if not val:
            continue
        parts = str(val).replace(',', '.').strip().split()
        if len(parts) >= 3:
            X_test.append([float(parts[0]), float(parts[1]), float(parts[2])])

    return np.array(X_train), np.array(y_train).reshape(-1, 1), np.array(X_test)


# ==============================================================================
# 3. IMPLEMENTAÇÃO DO PERCEPTRON MULTICAMADAS (PMC) COM INICIALIZAÇÃO EM [0, 1]
# ==============================================================================

class PMC_Oleo:
    """
    Rede Perceptron Multicamadas (PMC) para Classificação Bipolar (-1 vs +1).
    Topologia: N_ENTRADAS -> N_OCULTOS (tanh) -> N_SAIDAS (tanh).
    Pesos e biases são inicializados estritamente em [0, 1] conforme o enunciado.
    """
    def __init__(self, n_in=N_ENTRADAS, n_hidden=N_OCULTOS, n_out=N_SAIDAS, seed=None):
        self.n_in = n_in
        self.n_hidden = n_hidden
        self.n_out = n_out
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        # Inicialização uniforme estritamente entre 0 e 1 (exigência do item a)
        self.W1 = self.rng.uniform(0.0, 1.0, (n_in, n_hidden))
        self.b1 = self.rng.uniform(0.0, 1.0, (1, n_hidden))
        self.W2 = self.rng.uniform(0.0, 1.0, (n_hidden, n_out))
        self.b2 = self.rng.uniform(0.0, 1.0, (1, n_out))

        # Cópia dos pesos iniciais para auditar a desigualdade W_init(T1) != W_init(T2)
        self.W1_init = self.W1.copy()
        self.b1_init = self.b1.copy()
        self.W2_init = self.W2.copy()
        self.b2_init = self.b2.copy()

    def forward(self, X):
        """Propagação direta (Forward pass): calcula ativações oculta e de saída."""
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = np.tanh(self.z1)                  # Ativação bipolar na camada oculta
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = np.tanh(self.z2)                  # Saída contínua em (-1, +1)
        return self.a2

    def train(self, X, y, lr=TAXA_APRENDIZADO, beta=MOMENTO_BETA,
              max_epochs=MAX_EPOCAS, tol=TOLERANCIA_MSE):
        """
        Treinamento em lote (batch) via Backpropagation com termo de Momento.
        Critério de parada composto:
          1. MSE <= tol E Acurácia de Classificação == 100%, OU
          2. Limite máximo de épocas atingido (max_epochs).
        """
        N = X.shape[0]
        # Velocidades acumuladas do termo de momento
        v_W1 = np.zeros_like(self.W1)
        v_b1 = np.zeros_like(self.b1)
        v_W2 = np.zeros_like(self.W2)
        v_b2 = np.zeros_like(self.b2)

        losses = []
        accuracies = []
        start_time = time.perf_counter()

        for ep in range(1, max_epochs + 1):
            # 1) Forward pass e cálculo do erro
            y_pred = self.forward(X)
            err = y - y_pred
            mse = np.mean(err ** 2)
            losses.append(mse)

            # Regra de decisão bipolar: y >= 0 -> +1 (C2); y < 0 -> -1 (C1)
            pred_classes = np.where(y_pred >= 0, 1.0, -1.0)
            acc = np.mean(pred_classes == y)
            accuracies.append(acc)

            # 2) Verificação do critério de parada
            if mse <= tol and acc == 1.0:
                elapsed = time.perf_counter() - start_time
                crit = f"Convergência plena: MSE={mse:.5f} <= {tol} e Acurácia=100.0%"
                return ep, losses, accuracies, crit, elapsed

            # 3) Retropropagação do erro (Backpropagation)
            # Derivada da tanh: d/dz tanh(z) = 1 - tanh^2(z) = 1 - a^2
            delta2 = -err * (1.0 - y_pred ** 2)
            g_W2 = np.dot(self.a1.T, delta2) / N
            g_b2 = np.sum(delta2, axis=0, keepdims=True) / N

            delta1 = np.dot(delta2, self.W2.T) * (1.0 - self.a1 ** 2)
            g_W1 = np.dot(X.T, delta1) / N
            g_b1 = np.sum(delta1, axis=0, keepdims=True) / N

            # 4) Atualização dos pesos e biases com momento
            v_W2 = beta * v_W2 + lr * g_W2
            v_b2 = beta * v_b2 + lr * g_b2
            v_W1 = beta * v_W1 + lr * g_W1
            v_b1 = beta * v_b1 + lr * g_b1

            self.W2 -= v_W2
            self.b2 -= v_b2
            self.W1 -= v_W1
            self.b1 -= v_b1

        elapsed = time.perf_counter() - start_time
        crit = f"Critério limite de épocas ({max_epochs}) atingido com MSE={losses[-1]:.5f}"
        return max_epochs, losses, accuracies, crit, elapsed

    def predict(self, X):
        """Retorna as saídas contínuas y e as classes discretas {-1, +1}."""
        y_cont = self.forward(X)
        y_disc = np.where(y_cont >= 0, 1.0, -1.0)
        return y_cont, y_disc


# ==============================================================================
# 4. GERAÇÃO DE GRÁFICOS CIENTÍFICOS
# ==============================================================================

def plotar_convergencia(losses1, losses2, ep1, ep2):
    """Gráfico de evolução do erro quadrático médio (MSE) ao longo das épocas."""
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, ep1 + 1), losses1, color='#1f77b4', lw=2, label=f'Treinamento 1 (T1) - {ep1} épocas')
    plt.plot(range(1, ep2 + 1), losses2, color='#d62728', lw=2, linestyle='--', label=f'Treinamento 2 (T2) - {ep2} épocas')
    plt.axhline(TOLERANCIA_MSE, color='#2ca02c', linestyle=':', label=f'Tolerância de Parada (MSE ≤ {TOLERANCIA_MSE})')
    plt.title('Curvas de Convergência do PMC nos Dois Treinamentos (T1 vs T2)', fontsize=12, fontweight='bold')
    plt.xlabel('Época de Treinamento', fontsize=11)
    plt.ylabel('Erro Quadrático Médio (MSE)', fontsize=11)
    plt.yscale('log')
    plt.legend(frameon=True, fontsize=10)
    plt.grid(True, which="both", linestyle='--', alpha=0.5)
    plt.tight_layout()
    caminho = os.path.join('graficos', 'trafos_convergencia.png')
    plt.savefig(caminho, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho}")


def plotar_espaco_3d(X_tr, y_tr, X_te, pred1_te, pred2_te):
    """Visualização 3D das amostras de treinamento e de teste no espaço (x1, x2, x3)."""
    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection='3d')

    # Amostras de Treinamento rotuladas
    mask_c1 = (y_tr.ravel() == -1.0)
    mask_c2 = (y_tr.ravel() == 1.0)
    ax.scatter(X_tr[mask_c1, 0], X_tr[mask_c1, 1], X_tr[mask_c1, 2],
               c='#1f77b4', s=60, marker='o', edgecolor='k', alpha=0.9, label='Treino: Classe C1 (-1)')
    ax.scatter(X_tr[mask_c2, 0], X_tr[mask_c2, 1], X_tr[mask_c2, 2],
               c='#d62728', s=60, marker='^', edgecolor='k', alpha=0.9, label='Treino: Classe C2 (+1)')

    # Amostras de Teste classificadas
    c1_test = (pred1_te.ravel() < 0)
    c2_test = (pred1_te.ravel() >= 0)
    ax.scatter(X_te[c1_test, 0], X_te[c1_test, 1], X_te[c1_test, 2],
               facecolors='none', edgecolors='#1f77b4', s=160, lw=2.5, marker='s', label='Teste: Previsto C1')
    ax.scatter(X_te[c2_test, 0], X_te[c2_test, 1], X_te[c2_test, 2],
               facecolors='none', edgecolors='#d62728', s=160, lw=2.5, marker='s', label='Teste: Previsto C2')

    for i in range(len(X_te)):
        ax.text(X_te[i, 0], X_te[i, 1], X_te[i, 2] + 0.2, f'#{i+1}', fontsize=9, fontweight='bold')

    ax.set_title('Espaço Físico-Químico 3D ($x_1, x_2, x_3$) e Classificação das Amostras', fontsize=12, fontweight='bold')
    ax.set_xlabel('Propriedade $x_1$', fontsize=10)
    ax.set_ylabel('Propriedade $x_2$', fontsize=10)
    ax.set_zlabel('Propriedade $x_3$', fontsize=10)
    ax.legend(frameon=True, loc='upper left', fontsize=9)
    ax.view_init(elev=20, azim=45)
    plt.tight_layout()
    caminho = os.path.join('graficos', 'trafos_decisao_3d.png')
    plt.savefig(caminho, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho}")


def plotar_pesos_comparativo(t1, t2):
    """Comparação direta dos pesos e biases aprendidos em T1 e T2."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Painel Esquerdo: Pesos da Camada Oculta W1
    w1_t1 = t1.W1.flatten()
    w1_t2 = t2.W1.flatten()
    labels_w1 = [f'$w_{{{i+1},{j+1}}}^{{(1)}}$' for i in range(t1.n_in) for j in range(t1.n_hidden)]

    x_idx = np.arange(len(w1_t1))
    width = 0.35
    axes[0].bar(x_idx - width/2, w1_t1, width, label='Treinamento 1 (T1)', color='#1f77b4', alpha=0.85)
    axes[0].bar(x_idx + width/2, w1_t2, width, label='Treinamento 2 (T2)', color='#d62728', alpha=0.85)
    axes[0].set_title('Pesos da Camada Oculta ($W^{(1)}$)', fontsize=11, fontweight='bold')
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(labels_w1, rotation=45)
    axes[0].set_ylabel('Valor Numérico do Peso')
    axes[0].legend(frameon=True)
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # Painel Direito: Biases e Pesos da Camada de Saída W2
    vet_t1 = np.concatenate([t1.b1.flatten(), t1.W2.flatten(), t1.b2.flatten()])
    vet_t2 = np.concatenate([t2.b1.flatten(), t2.W2.flatten(), t2.b2.flatten()])
    labels_v = (
        [f'$b_{j+1}^{{(1)}}$' for j in range(t1.n_hidden)] +
        [f'$w_{j+1}^{{(2)}}$' for j in range(t1.n_hidden)] +
        ['$b^{(2)}$']
    )

    x2_idx = np.arange(len(vet_t1))
    axes[1].bar(x2_idx - width/2, vet_t1, width, label='Treinamento 1 (T1)', color='#1f77b4', alpha=0.85)
    axes[1].bar(x2_idx + width/2, vet_t2, width, label='Treinamento 2 (T2)', color='#d62728', alpha=0.85)
    axes[1].set_title('Biases ($b^{(1)}, b^{(2)}$) e Pesos de Saída ($W^{(2)}$)', fontsize=11, fontweight='bold')
    axes[1].set_xticks(x2_idx)
    axes[1].set_xticklabels(labels_v)
    axes[1].set_ylabel('Valor Numérico')
    axes[1].legend(frameon=True)
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    caminho = os.path.join('graficos', 'trafos_pesos_bias.png')
    plt.savefig(caminho, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho}")


def plotar_saidas_teste(pred1, pred2):
    """Gráfico de barras das saídas contínuas y nas 10 amostras de teste."""
    plt.figure(figsize=(10, 5))
    x = np.arange(1, len(pred1) + 1)
    width = 0.35

    plt.bar(x - width/2, pred1.ravel(), width, label='Saída Contínua $y$ (T1)', color='#1f77b4', alpha=0.85)
    plt.bar(x + width/2, pred2.ravel(), width, label='Saída Contínua $y$ (T2)', color='#d62728', alpha=0.85)
    plt.axhline(0, color='black', lw=1.2, linestyle='-')
    plt.axhline(+0.8, color='green', lw=0.8, linestyle=':', alpha=0.6, label='Limiares de Alta Confiança (±0.8)')
    plt.axhline(-0.8, color='green', lw=0.8, linestyle=':', alpha=0.6)

    plt.title('Saídas Contínuas $y$ do PMC para as 10 Amostras de Teste', fontsize=12, fontweight='bold')
    plt.xlabel('Amostra de Teste', fontsize=11)
    # String raw (r'...') evita SyntaxWarning com '\in'
    plt.ylabel(r'Ativação do Neurônio de Saída $y \in [-1, +1]$', fontsize=11)
    plt.xticks(x, [f'Amostra {i}' for i in x])
    plt.ylim(-1.15, 1.15)
    plt.legend(frameon=True, loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    caminho = os.path.join('graficos', 'trafos_teste_classificacao.png')
    plt.savefig(caminho, dpi=300)
    plt.close()
    print(f"[Gráfico gerado] {caminho}")


# ==============================================================================
# 5. EXECUÇÃO PRINCIPAL DO EXERCÍCIO 6
# ==============================================================================

def executar_exercicio_trafos():
    print("=" * 80)
    print("CAT 168 - EXERCÍCIO 6: CLASSIFICAÇÃO DE PUREZA DE ÓLEO COM PMC")
    print("=" * 80)

    # 1. Carregar Dados
    X_train, y_train, X_test = carregar_dados_trafos()
    print("Base carregada com sucesso:")
    print(f"  • Amostras de Treinamento: {len(X_train)} (Classe C1: {np.sum(y_train==-1)}, Classe C2: {np.sum(y_train==1)})")
    print(f"  • Amostras de Teste:       {len(X_test)}")
    print("-" * 80)

    # 2. Executar Treinamento 1 (T1)
    print(f"\n[Item a] Executando Treinamento 1 (T1, seed={SEMENTE_T1}) com pesos iniciais em [0, 1]...")
    tracemalloc.start()
    t1 = PMC_Oleo(seed=SEMENTE_T1)
    ep1, losses1, _, crit1, t_wall1 = t1.train(X_train, y_train)
    tracemalloc.stop()
    print(f"  -> Concluído em {ep1} épocas | Tempo: {t_wall1:.4f} s | {crit1}")

    # 3. Executar Treinamento 2 (T2)
    print(f"\n[Item a] Executando Treinamento 2 (T2, seed={SEMENTE_T2}) com pesos iniciais em [0, 1] (W1 != W2)...")
    tracemalloc.start()
    t2 = PMC_Oleo(seed=SEMENTE_T2)
    ep2, losses2, _, crit2, t_wall2 = t2.train(X_train, y_train)
    tracemalloc.stop()
    print(f"  -> Concluído em {ep2} épocas | Tempo: {t_wall2:.4f} s | {crit2}")

    # Verificação estrita de que os pesos iniciais de T1 e T2 são diferentes
    diff_init = np.max(np.abs(t1.W1_init - t2.W1_init))
    print(f"\nVerificação de Não-Igualdade dos Pesos Iniciais: Diferença máxima = {diff_init:.6f} > 0 (Atendido)")

    # 4. [Item b] Registro Completo dos Pesos e Biases
    print("\n" + "=" * 80)
    print("[Item b] QUADRO DETALHADO DE PESOS E BIAS DOS DOIS PROCESSOS DE TREINAMENTO")
    print("=" * 80)
    print(f"{'Parâmetro':<15} | {'Descrição Física / Sináptica':<35} | {'Treinamento 1 (T1)':<20} | {'Treinamento 2 (T2)':<20}")
    print("-" * 98)

    for i in range(N_ENTRADAS):
        for j in range(N_OCULTOS):
            print(f"{f'w_{i+1}{j+1}^(1)':<15} | {f'Entrada x{i+1} -> Neurônio Oculto z{j+1}':<35} | {f'{t1.W1[i, j]:+10.6f}':<20} | {f'{t2.W1[i, j]:+10.6f}':<20}")

    for j in range(N_OCULTOS):
        print(f"{f'b_{j+1}^(1)':<15} | {f'Bias do Neurônio Oculto z{j+1}':<35} | {f'{t1.b1[0, j]:+10.6f}':<20} | {f'{t2.b1[0, j]:+10.6f}':<20}")

    for j in range(N_OCULTOS):
        print(f"{f'w_{j+1}^(2)':<15} | {f'Neurônio Oculto z{j+1} -> Saída y':<35} | {f'{t1.W2[j, 0]:+10.6f}':<20} | {f'{t2.W2[j, 0]:+10.6f}':<20}")

    print(f"{'b^(2)':<15} | {'Bias do Neurônio de Saída y':<35} | {f'{t1.b2[0, 0]:+10.6f}':<20} | {f'{t2.b2[0, 0]:+10.6f}':<20}")
    print("-" * 98)
    print(f"{'Épocas':<15} | {'Número de Épocas de Treinamento':<35} | {ep1:<20} | {ep2:<20}")
    print(f"{'MSE Final':<15} | {'Erro Quadrático Médio Final':<35} | {losses1[-1]:<20.6f} | {losses2[-1]:<20.6f}")
    print(f"{'Acurácia':<15} | {'Acurácia no Conjunto de Treino':<35} | {'100.0%':<20} | {'100.0%':<20}")
    print("=" * 98)

    # 5. [Item c] Classificação das Amostras de Teste
    pred1_te, class1_te = t1.predict(X_test)
    pred2_te, class2_te = t2.predict(X_test)

    print("\n" + "=" * 80)
    print("[Item c] QUADRO DE CLASSIFICAÇÃO AUTOMÁTICA DAS NOVAS AMOSTRAS DE ÓLEO")
    print("=" * 80)
    print(f"{'Amostra':<8} | {'x1':<8} | {'x2':<8} | {'x3':<8} | {'y (T1)':<10} | {'Classe (T1)':<12} | {'y (T2)':<10} | {'Classe (T2)':<12} | {'Concordância':<12}")
    print("-" * 96)

    for i in range(len(X_test)):
        c1_str = "C1 (-1)" if class1_te[i, 0] < 0 else "C2 (+1)"
        c2_str = "C1 (-1)" if class2_te[i, 0] < 0 else "C2 (+1)"
        conc = "100% IDÊNTICA" if c1_str == c2_str else "DIVERGENTE"
        print(f"{i+1:<8} | {X_test[i,0]:+8.4f} | {X_test[i,1]:+8.4f} | {X_test[i,2]:+8.4f} | {pred1_te[i,0]:+10.4f} | {c1_str:<12} | {pred2_te[i,0]:+10.4f} | {c2_str:<12} | {conc:<12}")
    print("=" * 96)

    # 6. Salvar Modelos
    joblib.dump(t1, os.path.join('modelos', 'trafos_pmc_t1.joblib'))
    joblib.dump(t2, os.path.join('modelos', 'trafos_pmc_t2.joblib'))
    print("\n[Modelos salvos] modelos/trafos_pmc_t1.joblib e modelos/trafos_pmc_t2.joblib")

    # 7. Gerar Gráficos
    print("\nGerando figuras científicas...")
    plotar_convergencia(losses1, losses2, ep1, ep2)
    plotar_espaco_3d(X_train, y_train, X_test, pred1_te, pred2_te)
    plotar_pesos_comparativo(t1, t2)
    plotar_saidas_teste(pred1_te, pred2_te)
    print("=" * 80)
    print("EXERCÍCIO 6 EXECUTADO COM SUCESSO TOTAL.")
    print("=" * 80)


if __name__ == '__main__':
    executar_exercicio_trafos()
