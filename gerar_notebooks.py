"""
================================================================================
GERADOR DOS NOTEBOOKS DOS EXERCÍCIOS 1 E 2 (LDRs E MOTORES)
================================================================================
Disciplina : CAT 168 – Interfaceamento de Sistemas (UFOP)
Autor      : Vinicius Henrique do Carmo Oliveira (Matrícula: 22.1.1037)
E-mail     : vinicius.carmo@aluno.ufop.edu.br

Gera os notebooks Jupyter para Google Colab / GitHub:
  - exercicio_ldrs.ipynb
  - exercicio_motores.ipynb
================================================================================
"""

import nbformat as nbf

# 1. Notebook LDRs (70% Treino, 15% Validação, 15% Teste)
nb_ldr = nbf.v4.new_notebook()
nb_ldr.cells = [
    nbf.v4.new_markdown_cell(
"""# Exercício 1: Sensor Virtual para Determinação da Posição com LDRs
**Disciplina:** CAT 168 – Interfaceamento de Sistemas  
**Modelo:** Perceptrons de Múltiplas Camadas (PMC / MLP)  
**Divisão dos Dados:** 70% Treino, 15% Validação e 15% Teste  

### Contexto do Problema
Um objeto esférico está suspenso entre uma fonte luminosa e duas células solares (LDRs). A posição vertical da esfera ($y$) modula o feixe luminoso incidente sobre cada sensor, produzindo as tensões $v_1$ e $v_2$.

O objetivo é projetar uma rede neural PMC que atue como motor de um **Sensor Virtual (SV)** regressor para estimar a posição $y$ (em polegadas) a partir das tensões de entrada $v_1$ e $v_2$ (em volts), **prezando estritamente pela parcimônia**."""
    ),
    
    nbf.v4.new_code_cell(
"""import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

os.makedirs('graficos', exist_ok=True)
os.makedirs('modelos', exist_ok=True)"""
    ),

    nbf.v4.new_markdown_cell("""## 1. Carregamento dos Dados e Divisão 70 / 15 / 15"""),
    nbf.v4.new_code_cell(
"""# Carregamento da planilha ball_pt.xlsx
df_raw = pd.read_excel('ball_pt.xlsx', header=None)
v1 = df_raw.iloc[0, 1:].dropna().values.astype(float)
v2 = df_raw.iloc[1, 1:].dropna().values.astype(float)
y = df_raw.iloc[2, 1:].dropna().values.astype(float)

df_ldr = pd.DataFrame({'v1': v1, 'v2': v2, 'y': y})
X = df_ldr[['v1', 'v2']].values
y_ldr = df_ldr['y'].values

# Divisão 70% Treino, 15% Validação e 15% Teste
X_train, X_temp, y_train, y_temp = train_test_split(X, y_ldr, test_size=0.30, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)

print(f"Total: {len(X)} amostras")
print(f"Treino (70%): {len(X_train)} | Validação (15%): {len(X_val)} | Teste (15%): {len(X_test)}")"""
    ),

    nbf.v4.new_markdown_cell("""## 2. Normalização dos Dados"""),
    nbf.v4.new_code_cell(
"""scaler_X = StandardScaler()
X_train_s = scaler_X.fit_transform(X_train)
X_val_s = scaler_X.transform(X_val)
X_test_s = scaler_X.transform(X_test)

scaler_y = StandardScaler()
y_train_s = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()"""
    ),

    nbf.v4.new_markdown_cell("""## 3. Metodologia: Estudo da Parcimônia no Conjunto de Validação (15%)"""),
    nbf.v4.new_code_cell(
"""candidatos = [1, 2, 3, 4, 5, 6, 8, 10, 15]
resultados = []

for n_neurons in candidatos:
    n_params = 2 * n_neurons + n_neurons + n_neurons * 1 + 1
    
    mlp = MLPRegressor(hidden_layer_sizes=(n_neurons,), activation='tanh', solver='lbfgs',
                       alpha=0.005, max_iter=4000, random_state=42)
    mlp.fit(X_train_s, y_train_s)
    
    p_tr = scaler_y.inverse_transform(mlp.predict(X_train_s).reshape(-1, 1)).ravel()
    p_val = scaler_y.inverse_transform(mlp.predict(X_val_s).reshape(-1, 1)).ravel()
    
    rmse_tr = root_mean_squared_error(y_train, p_tr)
    rmse_val = root_mean_squared_error(y_val, p_val)
    r2_val = r2_score(y_val, p_val)
    
    N = len(X_train)
    bic = N * np.log(max(rmse_tr**2, 1e-12)) + n_params * np.log(N)
    
    resultados.append({
        'Neurônios': n_neurons,
        'Parâmetros': n_params,
        'RMSE Treino': rmse_tr,
        'RMSE Validação': rmse_val,
        'R2 Validação': r2_val,
        'BIC': bic
    })

df_parcimonia = pd.DataFrame(resultados)
df_parcimonia"""
    ),

    nbf.v4.new_code_cell(
"""# Curva de Erro vs Complexidade
plt.figure(figsize=(9, 5))
plt.plot(df_parcimonia['Neurônios'], df_parcimonia['RMSE Validação'], 'o-', color='#d62728', lw=2, label='RMSE Validação (15%)')
plt.plot(df_parcimonia['Neurônios'], df_parcimonia['RMSE Treino'], 's--', color='#1f77b4', lw=1.5, label='RMSE Treino (70%)')
plt.axvline(x=4, color='#2ca02c', linestyle=':', lw=2, label='Modelo Parcimonioso Selecionado (4 neurônios)')
plt.title('Estudo da Parcimônia no Conjunto de Validação', fontweight='bold')
plt.xlabel('Neurônios na Camada Oculta')
plt.ylabel('RMSE (polegadas)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()"""
    ),

    nbf.v4.new_markdown_cell("""## 4. Avaliação Final no Conjunto de Teste Independente (15%)"""),
    nbf.v4.new_code_cell(
"""# Treina modelo final com 4 neurônios
modelo_final = MLPRegressor(hidden_layer_sizes=(4,), activation='tanh', solver='lbfgs',
                            alpha=0.005, max_iter=4000, random_state=42)
modelo_final.fit(X_train_s, y_train_s)

y_pred_tr = scaler_y.inverse_transform(modelo_final.predict(X_train_s).reshape(-1, 1)).ravel()
y_pred_val = scaler_y.inverse_transform(modelo_final.predict(X_val_s).reshape(-1, 1)).ravel()
y_pred_te = scaler_y.inverse_transform(modelo_final.predict(X_test_s).reshape(-1, 1)).ravel()

print(f"Treino (70%):     RMSE = {root_mean_squared_error(y_train, y_pred_tr):.5f} pol | R2 = {r2_score(y_train, y_pred_tr):.5f}")
print(f"Validação (15%):  RMSE = {root_mean_squared_error(y_val, y_pred_val):.5f} pol | R2 = {r2_score(y_val, y_pred_val):.5f}")
print(f"Teste (15%):      RMSE = {root_mean_squared_error(y_test, y_pred_te):.5f} pol | R2 = {r2_score(y_test, y_pred_te):.5f}")"""
    ),

    nbf.v4.new_code_cell(
"""# Gráfico de Aderência e Resíduos
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(y_train, y_pred_tr, color='#1f77b4', alpha=0.7, label='Treino (70%)')
axes[0].scatter(y_val, y_pred_val, color='#ff7f0e', marker='s', s=55, label='Validação (15%)')
axes[0].scatter(y_test, y_pred_te, color='#d62728', marker='^', s=65, label='Teste (15%)')
axes[0].plot([y_ldr.min(), y_ldr.max()], [y_ldr.min(), y_ldr.max()], 'k--', label='Ideal')
axes[0].set_title('Aderência: Real vs Estimado', fontweight='bold')
axes[0].set_xlabel('Posição Real y (pol)')
axes[0].set_ylabel('Posição Estimada y (pol)')
axes[0].legend()
axes[0].grid(True, linestyle='--', alpha=0.5)

res_tr = y_train - y_pred_tr
res_val = y_val - y_pred_val
res_te = y_test - y_pred_te
axes[1].scatter(y_pred_tr, res_tr, color='#1f77b4', alpha=0.7, label='Treino')
axes[1].scatter(y_pred_val, res_val, color='#ff7f0e', marker='s', s=55, label='Validação')
axes[1].scatter(y_pred_te, res_te, color='#d62728', marker='^', s=65, label='Teste')
axes[1].axhline(y=0, color='black', linestyle='--')
axes[1].set_title('Resíduos do Sensor Virtual', fontweight='bold')
axes[1].set_xlabel('Posição Estimada (pol)')
axes[1].set_ylabel('Erro Residual (pol)')
axes[1].legend()
axes[1].grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()"""
    )
]

with open('exercicio_ldrs.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb_ldr, f)
print('exercicio_ldrs.ipynb atualizado com sucesso!')

# 2. Notebook Motores (70% Treino, 15% Validação, 15% Teste)
nb_mot = nbf.v4.new_notebook()
nb_mot.cells = [
    nbf.v4.new_markdown_cell(
"""# Exercício 2: Soft Sensors para Motores de Combustão Interna
**Disciplina:** CAT 168 – Interfaceamento de Sistemas  
**Comparação:** Estratégia Conjunta (*Multi-Output*) vs Estratégia Separada (*Single-Output*)  
**Divisão dos Dados:** 70% Treino, 15% Validação e 15% Teste  

### Contexto do Problema
A base de dados `motores.xlsx` possui medições de operação de motor:
- **Entradas:** Fuel Rate (FR) e Speed (S).
- **Saídas:** Torque (T) e Nitrous Oxide Emissions (NOE).

### Objetivo
Desenvolver 3 regressores:
1. **Regressor Conjunto (Estratégia A):** $(FR, S) \\to [T, NOE]$
2. **Regressor Separado 1 (Estratégia B1):** $(FR, S) \\to T$
3. **Regressor Separado 2 (Estratégia B2):** $(FR, S) \\to NOE$

Comparar o desempenho das duas estratégias apontando qual delas apresenta maior capacidade de generalização através da métrica **RMSE** (*Root Mean Squared Error*)."""
    ),

    nbf.v4.new_code_cell(
"""import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

os.makedirs('graficos', exist_ok=True)
os.makedirs('modelos', exist_ok=True)"""
    ),

    nbf.v4.new_markdown_cell("""## 1. Carregamento dos Dados e Divisão 70 / 15 / 15"""),
    nbf.v4.new_code_cell(
"""df_raw = pd.read_excel('motores.xlsx', header=None)
fr = df_raw.iloc[0, 2:].dropna().values.astype(float)
speed = df_raw.iloc[1, 2:].dropna().values.astype(float)
torque = df_raw.iloc[4, 2:].dropna().values.astype(float)
noe = df_raw.iloc[5, 2:].dropna().values.astype(float)

df_motores = pd.DataFrame({'Fuel_Rate': fr, 'Speed': speed, 'Torque': torque, 'NOE': noe})
X = df_motores[['Fuel_Rate', 'Speed']].values
Y = df_motores[['Torque', 'NOE']].values

indices = np.arange(len(df_motores))
idx_tr, idx_temp = train_test_split(indices, test_size=0.30, random_state=42)
idx_val, idx_te = train_test_split(idx_temp, test_size=0.50, random_state=42)

X_train, X_val, X_test = X[idx_tr], X[idx_val], X[idx_te]
Y_train, Y_val, Y_test = Y[idx_tr], Y[idx_val], Y[idx_te]

print(f"Total: {len(df_motores)} amostras")
print(f"Treino (70%): {len(X_train)} | Validação (15%): {len(X_val)} | Teste (15%): {len(X_test)}")"""
    ),

    nbf.v4.new_markdown_cell("""## 2. Normalização dos Dados"""),
    nbf.v4.new_code_cell(
"""scaler_X = StandardScaler()
X_train_s = scaler_X.fit_transform(X_train)
X_val_s = scaler_X.transform(X_val)
X_test_s = scaler_X.transform(X_test)"""
    ),

    nbf.v4.new_markdown_cell("""## 3. Treinamento dos 3 Regressores"""),
    nbf.v4.new_code_cell(
"""# --- ESTRATÉGIA A: Regressor Conjunto (Multi-Output) ---
scaler_Y_joint = StandardScaler()
Y_train_s = scaler_Y_joint.fit_transform(Y_train)

mlp_conjunto = MLPRegressor(hidden_layer_sizes=(48, 24), activation='relu', solver='adam',
                            alpha=0.001, learning_rate_init=0.005, max_iter=3000, random_state=42)
mlp_conjunto.fit(X_train_s, Y_train_s)

pred_conj_val = scaler_Y_joint.inverse_transform(mlp_conjunto.predict(X_val_s))
pred_conj_test = scaler_Y_joint.inverse_transform(mlp_conjunto.predict(X_test_s))

# --- ESTRATÉGIA B: Regressores Separados (Single-Output) ---
# Modelo B1: Torque
scaler_yt = StandardScaler()
yt_train_s = scaler_yt.fit_transform(Y_train[:, 0].reshape(-1, 1)).ravel()
mlp_torque = MLPRegressor(hidden_layer_sizes=(48, 24), activation='relu', solver='adam',
                          alpha=0.001, learning_rate_init=0.005, max_iter=3000, random_state=42)
mlp_torque.fit(X_train_s, yt_train_s)
pred_t_sep_val = scaler_yt.inverse_transform(mlp_torque.predict(X_val_s).reshape(-1, 1)).ravel()
pred_t_sep_test = scaler_yt.inverse_transform(mlp_torque.predict(X_test_s).reshape(-1, 1)).ravel()

# Modelo B2: NOE
scaler_ynoe = StandardScaler()
ynoe_train_s = scaler_ynoe.fit_transform(Y_train[:, 1].reshape(-1, 1)).ravel()
mlp_noe = MLPRegressor(hidden_layer_sizes=(48, 24), activation='relu', solver='adam',
                       alpha=0.001, learning_rate_init=0.005, max_iter=3000, random_state=42)
mlp_noe.fit(X_train_s, ynoe_train_s)
pred_noe_sep_val = scaler_ynoe.inverse_transform(mlp_noe.predict(X_val_s).reshape(-1, 1)).ravel()
pred_noe_sep_test = scaler_ynoe.inverse_transform(mlp_noe.predict(X_test_s).reshape(-1, 1)).ravel()

print("Treinamento de todos os regressores concluído!")"""
    ),

    nbf.v4.new_markdown_cell("""## 4. Comparação de Desempenho e Generalização (RMSE)"""),
    nbf.v4.new_code_cell(
"""y_val_torque, y_test_torque = Y_val[:, 0], Y_test[:, 0]
y_val_noe, y_test_noe = Y_val[:, 1], Y_test[:, 1]

resumo = [
    {
        'Variável': 'Torque (Nm)',
        'Estratégia': 'Conjunta (Multi-Output)',
        'RMSE Val (15%)': root_mean_squared_error(y_val_torque, pred_conj_val[:, 0]),
        'RMSE Teste (15%)': root_mean_squared_error(y_test_torque, pred_conj_test[:, 0]),
        'NRMSE Teste (%)': (root_mean_squared_error(y_test_torque, pred_conj_test[:, 0]) / (y_test_torque.max() - y_test_torque.min())) * 100,
        'R2 Teste': r2_score(y_test_torque, pred_conj_test[:, 0])
    },
    {
        'Variável': 'Torque (Nm)',
        'Estratégia': 'Separada (Single-Output)',
        'RMSE Val (15%)': root_mean_squared_error(y_val_torque, pred_t_sep_val),
        'RMSE Teste (15%)': root_mean_squared_error(y_test_torque, pred_t_sep_test),
        'NRMSE Teste (%)': (root_mean_squared_error(y_test_torque, pred_t_sep_test) / (y_test_torque.max() - y_test_torque.min())) * 100,
        'R2 Teste': r2_score(y_test_torque, pred_t_sep_test)
    },
    {
        'Variável': 'NOE (ppm)',
        'Estratégia': 'Conjunta (Multi-Output)',
        'RMSE Val (15%)': root_mean_squared_error(y_val_noe, pred_conj_val[:, 1]),
        'RMSE Teste (15%)': root_mean_squared_error(y_test_noe, pred_conj_test[:, 1]),
        'NRMSE Teste (%)': (root_mean_squared_error(y_test_noe, pred_conj_test[:, 1]) / (y_test_noe.max() - y_test_noe.min())) * 100,
        'R2 Teste': r2_score(y_test_noe, pred_conj_test[:, 1])
    },
    {
        'Variável': 'NOE (ppm)',
        'Estratégia': 'Separada (Single-Output)',
        'RMSE Val (15%)': root_mean_squared_error(y_val_noe, pred_noe_sep_val),
        'RMSE Teste (15%)': root_mean_squared_error(y_test_noe, pred_noe_sep_test),
        'NRMSE Teste (%)': (root_mean_squared_error(y_test_noe, pred_noe_sep_test) / (y_test_noe.max() - y_test_noe.min())) * 100,
        'R2 Teste': r2_score(y_test_noe, pred_noe_sep_test)
    }
]

df_resumo = pd.DataFrame(resumo)
df_resumo"""
    ),

    nbf.v4.new_code_cell(
"""# Gráficos de Acompanhamento no Teste
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(y_test_torque[:80], 'k-', lw=1.8, label='Medido')
axes[0].plot(pred_conj_test[:80, 0], '--', color='#1f77b4', label='Conjunto')
axes[0].plot(pred_t_sep_test[:80], ':', color='#2ca02c', label='Separado')
axes[0].set_title('Torque: Comparativo de Teste (15%)', fontweight='bold')
axes[0].legend()
axes[0].grid(True, linestyle='--', alpha=0.5)

axes[1].plot(y_test_noe[:80], 'k-', lw=1.8, label='Medido')
axes[1].plot(pred_conj_test[:80, 1], '--', color='#d62728', label='Conjunto')
axes[1].plot(pred_noe_sep_test[:80], ':', color='#9467bd', label='Separado')
axes[1].set_title('NOE: Comparativo de Teste (15%)', fontweight='bold')
axes[1].legend()
axes[1].grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()"""
    )
]

with open('exercicio_motores.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb_mot, f)
print('exercicio_motores.ipynb atualizado com sucesso!')
