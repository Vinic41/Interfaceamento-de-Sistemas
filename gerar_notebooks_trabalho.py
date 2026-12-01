"""
================================================================================
GERADOR DE JUPYTER NOTEBOOKS PARA GOOGLE COLAB / GITHUB (CAT 168)
================================================================================
Gera os notebooks interativos do Trabalho Individual:
  - exercicio_trafos.ipynb         (Exercício 6: Classificação de Óleo com PMC)
  - exercicio_carga_eletrica.ipynb (Exercício 7: Previsão Recursiva 1-24h)

COMO ALTERAR OU REGENERAR:
  Edite as células de código/markdown nas listas 'nb_trafos.cells' ou
  'nb_carga.cells' e execute: python3 gerar_notebooks_trabalho.py
================================================================================
"""

import nbformat as nbf
import os

# ==============================================================================
# 1. NOTEBOOK EXERCÍCIO 6: TRAFOS (CLASSIFICAÇÃO DE PUREZA DE ÓLEO COM PMC)
# ==============================================================================
nb_trafos = nbf.v4.new_notebook()
nb_trafos.cells = [
    nbf.v4.new_markdown_cell(
"""# CAT 168 – Exercício 6: Classificação de Pureza de Óleo com PMC
**Disciplina:** Interfaceamento / Redes Neurais Artificiais  
**Problema:** Classificação automática de pureza de óleo em destilação fracionada de petróleo  
**Classes:** $C_1$ (óleo com impurezas, rótulo $-1.0$) e $C_2$ (óleo puro, rótulo $+1.0$)  
**Entradas:** Grandezas físico-químicas $x_1, x_2, x_3$  
**Base de Dados:** `dadosTrafos.xlsx` (30 amostras de treino, 10 amostras de teste)

### Objetivos do Exercício
1. **Item a:** Executar dois treinamentos (T1 e T2) para a rede PMC com pesos iniciais aleatórios estritamente em $[0, 1]$, garantindo $W_{init}^{(1)} \neq W_{init}^{(2)}$.
2. **Item b:** Registrar em tabela completa todos os pesos e biases obtidos, o número de épocas de cada treinamento, a justificativa teórica para a variação do número de épocas e o critério de parada.
3. **Item c:** Aplicar as redes treinadas na classificação automática das 10 novas amostras de óleo (`tab_teste`), indicando as saídas contínuas e as classes obtidas em ambos os treinamentos."""
    ),
    nbf.v4.new_code_cell(
"""import os
import openpyxl
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

os.makedirs('graficos', exist_ok=True)
os.makedirs('modelos', exist_ok=True)

# Carregamento dos dados de dadosTrafos.xlsx
caminho_arquivo = os.path.join('Trabalho Individual', 'Transformadores', 'dadosTrafos.xlsx')
if not os.path.exists(caminho_arquivo):
    caminho_arquivo = 'dadosTrafos.xlsx'

wb = openpyxl.load_workbook(caminho_arquivo, data_only=True)
s_tr = wb['tab_treinamento']
X_train, y_train = [], []
for r in range(2, s_tr.max_row + 1):
    val = s_tr.cell(r, 1).value
    if not val: continue
    parts = str(val).replace(',', '.').strip().split()
    if len(parts) >= 4:
        X_train.append([float(parts[0]), float(parts[1]), float(parts[2])])
        y_train.append(float(parts[3]))

X_train = np.array(X_train)
y_train = np.array(y_train).reshape(-1, 1)

s_te = wb['tab_teste']
X_test = []
for r in range(2, s_te.max_row + 1):
    val = s_te.cell(r, 1).value
    if not val: continue
    parts = str(val).replace(',', '.').strip().split()
    if len(parts) >= 3:
        X_test.append([float(parts[0]), float(parts[1]), float(parts[2])])
X_test = np.array(X_test)

print(f"Treino carregado: {X_train.shape[0]} amostras (C1: {np.sum(y_train == -1)}, C2: {np.sum(y_train == 1)})")
print(f"Teste carregado:  {X_test.shape[0]} amostras")"""
    ),
    nbf.v4.new_markdown_cell("""## 2. Implementação do PMC com Inicialização em $[0, 1]$"""),
    nbf.v4.new_code_cell(
"""class PMC_Oleo:
    def __init__(self, n_in=3, n_hidden=3, n_out=1, seed=None):
        self.rng = np.random.RandomState(seed)
        # Inicialização estritamente entre 0 e 1
        self.W1 = self.rng.uniform(0.0, 1.0, (n_in, n_hidden))
        self.b1 = self.rng.uniform(0.0, 1.0, (1, n_hidden))
        self.W2 = self.rng.uniform(0.0, 1.0, (n_hidden, n_out))
        self.b2 = self.rng.uniform(0.0, 1.0, (1, n_out))

    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = np.tanh(self.z1)
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = np.tanh(self.z2)
        return self.a2

    def train(self, X, y, lr=0.02, beta=0.9, max_epochs=4000, tol=0.05):
        N = X.shape[0]
        v_W1, v_b1 = np.zeros_like(self.W1), np.zeros_like(self.b1)
        v_W2, v_b2 = np.zeros_like(self.W2), np.zeros_like(self.b2)
        losses = []
        for ep in range(1, max_epochs + 1):
            y_pred = self.forward(X)
            err = y - y_pred
            mse = np.mean(err**2)
            losses.append(mse)
            acc = np.mean(np.where(y_pred >= 0, 1.0, -1.0) == y)
            if mse <= tol and acc == 1.0:
                return ep, losses, f"Convergência (MSE={mse:.5f} <= {tol}, Acurácia=100%)"
            delta2 = -err * (1.0 - y_pred**2)
            g_W2 = np.dot(self.a1.T, delta2) / N
            g_b2 = np.sum(delta2, axis=0, keepdims=True) / N
            delta1 = np.dot(delta2, self.W2.T) * (1.0 - self.a1**2)
            g_W1 = np.dot(X.T, delta1) / N
            g_b1 = np.sum(delta1, axis=0, keepdims=True) / N
            v_W2 = beta * v_W2 + lr * g_W2
            v_b2 = beta * v_b2 + lr * g_b2
            v_W1 = beta * v_W1 + lr * g_W1
            v_b1 = beta * v_b1 + lr * g_b1
            self.W2 -= v_W2
            self.b2 -= v_b2
            self.W1 -= v_W1
            self.b1 -= v_b1
        return max_epochs, losses, "Limite de épocas"

    def predict(self, X):
        y_cont = self.forward(X)
        y_disc = np.where(y_cont >= 0, 1.0, -1.0)
        return y_cont, y_disc"""
    ),
    nbf.v4.new_markdown_cell("""## 3. Execução dos Treinamentos 1 e 2 (Item a)"""),
    nbf.v4.new_code_cell(
"""# Treinamento 1 (Seed 10)
t1 = PMC_Oleo(n_in=3, n_hidden=3, n_out=1, seed=10)
ep1, l1, crit1 = t1.train(X_train, y_train)

# Treinamento 2 (Seed 42)
t2 = PMC_Oleo(n_in=3, n_hidden=3, n_out=1, seed=42)
ep2, l2, crit2 = t2.train(X_train, y_train)

print(f"Treinamento 1: {ep1} épocas | {crit1}")
print(f"Treinamento 2: {ep2} épocas | {crit2}")"""
    ),
    nbf.v4.new_markdown_cell("""## 4. Tabela de Pesos, Biases e Épocas (Item b)"""),
    nbf.v4.new_code_cell(
"""print("=" * 85)
print(f"{'Parâmetro':<15} | {'Treinamento 1 (T1)':<25} | {'Treinamento 2 (T2)':<25}")
print("-" * 85)
for i in range(3):
    for j in range(3):
        print(f"w_{i+1}{j+1}^(1):       | {t1.W1[i, j]:+12.6f}              | {t2.W1[i, j]:+12.6f}")
for j in range(3):
    print(f"b_{j+1}^(1):         | {t1.b1[0, j]:+12.6f}              | {t2.b1[0, j]:+12.6f}")
for j in range(3):
    print(f"w_{j+1}^(2):         | {t1.W2[j, 0]:+12.6f}              | {t2.W2[j, 0]:+12.6f}")
print(f"b^(2):           | {t1.b2[0, 0]:+12.6f}              | {t2.b2[0, 0]:+12.6f}")
print("-" * 85)
print(f"Épocas Finais:   | {ep1:<25} | {ep2:<25}")
print(f"MSE Final:       | {l1[-1]:<25.6f} | {l2[-1]:<25.6f}")
print("=" * 85)"""
    ),
    nbf.v4.new_markdown_cell("""## 5. Classificação Automática das 10 Amostras de Teste (Item c)"""),
    nbf.v4.new_code_cell(
"""pred1_te, class1_te = t1.predict(X_test)
pred2_te, class2_te = t2.predict(X_test)

print("=" * 85)
print(f"{'Amostra':<8} | {'x1':<8} | {'x2':<8} | {'x3':<8} | {'y (T1)':<10} | {'Classe (T1)':<12} | {'y (T2)':<10} | {'Classe (T2)':<12}")
print("-" * 85)
for i in range(len(X_test)):
    c1_str = "C1 (-1)" if class1_te[i, 0] < 0 else "C2 (+1)"
    c2_str = "C1 (-1)" if class2_te[i, 0] < 0 else "C2 (+1)"
    print(f"{i+1:<8} | {X_test[i,0]:+8.4f} | {X_test[i,1]:+8.4f} | {X_test[i,2]:+8.4f} | {pred1_te[i,0]:+10.4f} | {c1_str:<12} | {pred2_te[i,0]:+10.4f} | {c2_str:<12}")
print("=" * 85)"""
    ),
    nbf.v4.new_markdown_cell("""## 6. Visualização Gráfica da Convergência e Espaço 3D"""),
    nbf.v4.new_code_cell(
"""plt.figure(figsize=(9, 4.5))
plt.plot(l1, label=f'T1 ({ep1} épocas)', lw=2)
plt.plot(l2, label=f'T2 ({ep2} épocas)', lw=2, linestyle='--')
plt.axhline(0.05, color='gray', linestyle=':', label='Tolerância (MSE=0.05)')
plt.yscale('log')
plt.title('Convergência do PMC: T1 vs T2')
plt.xlabel('Época')
plt.ylabel('MSE')
plt.legend()
plt.grid(True)
plt.show()"""
    )
]

with open('exercicio_trafos.ipynb', 'w') as f:
    nbf.write(nb_trafos, f)
print("Gerado: exercicio_trafos.ipynb")


# ==============================================================================
# 2. NOTEBOOK EXERCÍCIO 7: CARGA ELÉTRICA (PREVISÃO RECURSIVA 1-24 PASSOS)
# ==============================================================================
nb_carga = nbf.v4.new_notebook()
nb_carga.cells = [
    nbf.v4.new_markdown_cell(
"""# CAT 168 – Exercício 7: Previsor Neural de Carga Elétrica
**Disciplina:** Interfaceamento / Redes Neurais Artificiais  
**Problema:** Previsão horária de Potência Ativa (PA em MW) de concessionária de energia do RJ  
**Entradas:** Lags autorregressivos temporais $PA(k-1), PA(k-2), PA(k-24)$  
**Horizonte:** Previsões recursivas multi-passo de 1 a 24 passos à frente (1 a 24 horas à frente)  
**Índices de Desempenho:** Root Mean Squared Error (RMSE) e Mean Absolute Percentage Error (MAPE)  
**Protocolo:** Testes-cegos (Blind Test) temporais com modelos candidatos"""
    ),
    nbf.v4.new_code_cell(
"""import os
import openpyxl
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_percentage_error

# Carregamento da série de carga elétrica
caminho_carga = os.path.join('Trabalho Individual', 'Carga Elétrica', 'carga_eletrica.xlsx')
if not os.path.exists(caminho_carga):
    caminho_carga = 'carga_eletrica.xlsx'

wb = openpyxl.load_workbook(caminho_carga, data_only=True)
sheet = wb['carga_eletrica']
serie = np.array([sheet.cell(r, 1).value for r in range(2, sheet.max_row + 1)], dtype=float)

print(f"Série carregada: {len(serie)} horas ({len(serie)/24:.1f} dias)")
print(f"Carga Mínima: {serie.min()} MW | Carga Máxima: {serie.max()} MW | Média: {serie.mean():.1f} MW")"""
    ),
    nbf.v4.new_markdown_cell("""## 2. Particionamento Temporal Estrito e Construção de Lags"""),
    nbf.v4.new_code_cell(
"""# Particionamento: Treino (primeiras 768 h = 32 dias) | Teste-Cego (últimas 168 h = 7 dias)
n_teste = 168
idx_split = len(serie) - n_teste
serie_treino = serie[:idx_split]
serie_teste = serie[idx_split:]

def criar_lags(s, lags=[1, 2, 24]):
    max_lag = max(lags)
    X, y = [], []
    for k in range(max_lag, len(s)):
        X.append([s[k - lag] for lag in lags])
        y.append(s[k])
    return np.array(X), np.array(y)

X_tr, y_tr = criar_lags(serie_treino, [1, 2, 24])
scaler_X = StandardScaler().fit(X_tr)
scaler_y = StandardScaler().fit(y_tr.reshape(-1, 1))

print(f"Dimensões do Treino: X={X_tr.shape}, y={y_tr.shape}")"""
    ),
    nbf.v4.new_markdown_cell("""## 3. Algoritmo de Previsão Recursiva de 1 a 24 Passos à Frente"""),
    nbf.v4.new_code_cell(
"""def previsao_recursiva_24(modelo, scaler_X, scaler_y, hist_inicial, lags=[1, 2, 24], passos=24):
    hist = list(hist_inicial)
    preds = []
    for h in range(passos):
        feat = np.array([[hist[-lag] for lag in lags]])
        feat_s = scaler_X.transform(feat)
        pred_norm = modelo.predict(feat_s)
        pred_mw = scaler_y.inverse_transform(pred_norm.reshape(-1, 1))[0, 0]
        preds.append(pred_mw)
        hist.append(pred_mw) # Realimentação recursiva
    return np.array(preds)"""
    ),
    nbf.v4.new_markdown_cell("""## 4. Treinamento e Teste-Cego dos Previsores Candidatos"""),
    nbf.v4.new_code_cell(
"""# Treinar PMC Mínimo (3 lags, 10 neurônios)
mlp = MLPRegressor(hidden_layer_sizes=(10,), activation='tanh', solver='lbfgs', max_iter=2000, random_state=42)
mlp.fit(scaler_X.transform(X_tr), scaler_y.transform(y_tr.reshape(-1, 1)).ravel())

# Teste-Cego: 7 ciclos diários recursivos
all_reais, all_preds = [], []
for dia in range(7):
    t_start = idx_split + dia * 24
    reais_dia = serie[t_start : t_start + 24]
    hist_disp = serie[:t_start]
    preds_dia = previsao_recursiva_24(mlp, scaler_X, scaler_y, hist_disp, lags=[1, 2, 24], passos=24)
    all_reais.extend(reais_dia)
    all_preds.extend(preds_dia)

all_reais = np.array(all_reais)
all_preds = np.array(all_preds)

rmse_rec = root_mean_squared_error(all_reais, all_preds)
mape_rec = mean_absolute_percentage_error(all_reais, all_preds) * 100.0

print(f"Desempenho em Teste-Cego (7 dias x 24h recursivas):")
print(f"  • RMSE Recursivo 24h: {rmse_rec:.2f} MW")
print(f"  • MAPE Recursivo 24h: {mape_rec:.2f}%")"""
    ),
    nbf.v4.new_markdown_cell("""## 5. Visualização das Previsões Recursivas"""),
    nbf.v4.new_code_cell(
"""plt.figure(figsize=(14, 5))
plt.plot(all_reais, 'o-', label='Potência Medida Real', color='#1f77b4', markersize=3)
plt.plot(all_preds, 's--', label='Previsão Recursiva 1-24h (PMC)', color='#d62728', markersize=3)
for dia in range(1, 7):
    plt.axvline(dia * 24, color='gray', linestyle=':')
plt.title('Teste-Cego: Previsão Recursiva de 1 a 24 Horas à Frente ao Longo de 7 Dias')
plt.xlabel('Hora de Teste (h)')
plt.ylabel('Potência Ativa (MW)')
plt.legend()
plt.grid(True)
plt.show()"""
    )
]

with open('exercicio_carga_eletrica.ipynb', 'w') as f:
    nbf.write(nb_carga, f)
print("Gerado: exercicio_carga_eletrica.ipynb")

