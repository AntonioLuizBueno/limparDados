#!/usr/bin/env python
# coding: utf-8

# In[5]:


import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler # <--- Novo Import
 
# =================================================================
# 1. CARREGAMENTO DO ARQUIVO: A ÚNICA COISA QUE VOCÊ PRECISA MUDAR!
# =================================================================
# Substitua o caminho abaixo pelo caminho do seu arquivo CSV
df = pd.read_csv("seu_arquivo.csv") # <-- Troque este caminho
 
print("--- Antes do Tratamento ---")
print(df.head())

# Inicializa os processadores
imputer_num = SimpleImputer(strategy="mean")
imputer_cat = SimpleImputer(strategy="most_frequent")
scaler = StandardScaler() # <--- Inicialização do Escalador

# =================================================================
# 2. IMPUTAÇÃO ROBUSTA (Limpeza de NaNs)
# =================================================================

# Itera sobre todas as colunas para tratar NaNs
for col in df.columns:
    coerced_series = pd.to_numeric(df[col], errors='coerce')
    
    # Condição A: Trata como Numérica (MÉDIA)
    # Deve ser do tipo numérico E ter pelo menos um valor válido.
    if coerced_series.dtype != object and not coerced_series.isnull().all():
        data_array = coerced_series.values.reshape(-1, 1)
        imputed_array = imputer_num.fit_transform(data_array)
        df[col] = imputed_array.flatten()
        
    # Condição B: Trata como Categórica (MODA)
    else:
        df[col] = df[col].astype('object')
        data_array = df[col].values.reshape(-1, 1)
        imputed_array = imputer_cat.fit_transform(data_array)
        df[col] = imputed_array.flatten()

print("\n--- Imputação de NaNs Concluída ---")


# =================================================================
# 3. CODIFICAÇÃO CATEGÓRICA (One-Hot Encoding)
# =================================================================

# 1. Identifica as colunas de texto (categóricas)
COLUNAS_PARA_CODIFICAR = df.select_dtypes(include=['object']).columns.to_list()

# 2. Aplica pd.get_dummies
df_codificado = pd.get_dummies(df, columns=COLUNAS_PARA_CODIFICAR, drop_first=True)

print("--- Codificação Categórica Concluída ---")


# =================================================================
# 4. ESCALONAMENTO DE VARIÁVEIS NUMÉRICAS (StandardScaler)
# =================================================================

# 1. Identifica as colunas numéricas que foram mantidas após a codificação
# (As colunas binárias criadas pelo get_dummies não precisam de escalonamento)
COLUNAS_NUMERICAS_FINAIS = df_codificado.select_dtypes(include=[np.number]).columns.to_list()

# 2. Aplica o StandardScaler APENAS nas colunas numéricas
df_codificado[COLUNAS_NUMERICAS_FINAIS] = scaler.fit_transform(df_codificado[COLUNAS_NUMERICAS_FINAIS])


# =================================================================
# 5. RESULTADO FINAL
# =================================================================
print("\n--- DataFrame FINAL (100% Pronto para ML) ---")
print("Colunas Numéricas escalonadas para Média=0 e DP=1.")
print(df_codificado.head())
print(f"\nNúmero Total de Colunas FINAL: {len(df_codificado.columns)}")

# A variável **df_codificado** é seu conjunto de dados totalmente pré-processado!





# In[ ]:




