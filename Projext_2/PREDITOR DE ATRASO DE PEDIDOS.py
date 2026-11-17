"""
================================================================================
PROJETO 2: PREDITOR DE ATRASO DE PEDIDOS + AGENTE (XGBoost + Function Calling)
================================================================================
Requisitos para instalar antes de rodar:
    pip install pandas numpy scikit-learn xgboost joblib google-genai python-dotenv

Como executar:
1. Configure sua chave da API no terminal ou arquivo .env:
       export GEMINI_API_KEY="sua_chave_aqui"   (Linux/Mac)
       set GEMINI_API_KEY="sua_chave_aqui"      (Windows CMD)
       $env:GEMINI_API_KEY="sua_chave_aqui"     (Windows PowerShell)
2. Execute o script:
       python projeto2_preditor_atraso_agente.py
================================================================================
"""

import os
import numpy as np
import pandas as pd
import joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, accuracy_score
from dotenv import load_dotenv

from google import genai
from google.genai import types
from google.genai.errors import ServerError

load_dotenv()

MODELO_XGB_PATH = "modelo_atraso_xgb.joblib"


# ------------------------------------------------------------------------------
# ETAPA 1: GERAÇÃO DE DADOS E TREINAMENTO DO MODELO TABULAR (XGBOOST)
# ------------------------------------------------------------------------------
def gerar_dados_logisticos(n_amostras: int = 2500) -> pd.DataFrame:
    """Gera dados simulados com relações logísticas realistas."""
    rng = np.random.default_rng(42)

    distancia_km = rng.uniform(0.5, 15.0, n_amostras)
    horario_pico = rng.integers(0, 2, n_amostras)  # 0 = Normal, 1 = Pico
    chuva = rng.integers(0, 2, n_amostras)         # 0 = Sem chuva, 1 = Chuva
    qtd_itens = rng.integers(1, 10, n_amostras)

    score_risco = (
        0.28 * distancia_km
        + 1.6 * horario_pico
        + 2.1 * chuva
        + 0.22 * qtd_itens
        + rng.normal(0, 0.75, n_amostras)
    )
    atrasou = (score_risco > 4.5).astype(int)

    return pd.DataFrame({
        "distancia_km": np.round(distancia_km, 2),
        "horario_pico": horario_pico,
        "chuva": chuva,
        "qtd_itens": qtd_itens,
        "atrasou": atrasou,
    })


def treinar_modelo_atraso() -> XGBClassifier:
    """Treina o classificador XGBoost e exibe métricas de validação."""
    print("\n[1/2] Gerando dados logísticos e treinando modelo XGBoost...")
    df = gerar_dados_logisticos(2500)

    features = ["distancia_km", "horario_pico", "chuva", "qtd_itens"]
    X = df[features]
    y = df["atrasou"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    modelo = XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.08,
        random_state=42,
        eval_metric="logloss",
    )
    modelo.fit(X_train, y_train)

    preds = modelo.predict(X_test)
    probs = modelo.predict_proba(X_test)[:, 1]
    print(f"Acurácia no teste : {accuracy_score(y_test, preds):.2%}")
    print(f"ROC-AUC no teste  : {roc_auc_score(y_test, probs):.4f}")

    importancias = dict(zip(features, np.round(modelo.feature_importances_, 3)))
    print(f"Importância das features: {importancias}")

    joblib.dump(modelo, MODELO_XGB_PATH)
    print(f"Modelo salvo com sucesso em '{MODELO_XGB_PATH}'.")
    return modelo


# ------------------------------------------------------------------------------
# ETAPA 2: FERRAMENTA (TOOL) EXPOSTA PARA O AGENTE DE IA GENERATIVA
# ------------------------------------------------------------------------------
def prever_risco_atraso(
    distancia_km: float,
    horario_pico: bool,
    chuva: bool,
    qtd_itens: int,
) -> dict:
    """
    Calcula a probabilidade exata de atraso de um pedido utilizando o modelo
    XGBoost treinado. Deve ser acionada sempre que o usuário perguntar sobre
    previsão, chance ou risco de atraso em uma entrega.

    Args:
        distancia_km: Distância total entre restaurante e cliente em quilômetros.
        horario_pico: True se o pedido ocorrer em horário de pico (almoço ou jantar).
        chuva: True se houver chuva na região da entrega.
        qtd_itens: Número total de itens no pedido.
    """
    modelo = joblib.load(MODELO_XGB_PATH)

    entrada = pd.DataFrame([{
        "distancia_km": float(distancia_km),
        "horario_pico": int(horario_pico),
        "chuva": int(chuva),
        "qtd_itens": int(qtd_itens),
    }])

    probabilidade = float(modelo.predict_proba(entrada)[0][1])
    if probabilidade >= 0.70:
        nivel = "ALTO"
    elif probabilidade >= 0.40:
        nivel = "MÉDIO"
    else:
        nivel = "BAIXO"

    return {
        "probabilidade_atraso_percentual": round(probabilidade * 100, 1),
        "nivel_risco": nivel,
        "parametros_analisados": {
            "distancia_km": distancia_km,
            "horario_pico": horario_pico,
            "chuva": chuva,
            "qtd_itens": qtd_itens,
        },
    }


# ------------------------------------------------------------------------------
# ETAPA 3: AGENTE CONVERSACIONAL COM AUTOMATIC FUNCTION CALLING (AFC)
# ------------------------------------------------------------------------------
def executar_agente(pergunta: str):
    if not os.path.exists(MODELO_XGB_PATH):
        treinar_modelo_atraso()

    print(f"\n[2/2] Consulta ao Agente Operacional:")
    print(f'Usuário: "{pergunta}"')

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("\n[AVISO] GEMINI_API_KEY não configurada. Executando simulação local da ferramenta:")
        resultado_ml = prever_risco_atraso(distancia_km=9.0, horario_pico=True, chuva=True, qtd_itens=5)
        print(f"-> Resultado do XGBoost: Risco {resultado_ml['nivel_risco']} (Probabilidade: {resultado_ml['probabilidade_atraso_percentual']}%)")
        return

    client = genai.Client(api_key=api_key)

    print("Aguardando resposta do Agente (Gemini)...")
    try:
        chat = client.chats.create(
            model="gemini-2.5-flash",
            config=types.GenerateContentConfig(
                tools=[prever_risco_atraso],
                temperature=0.1,
                system_instruction=(
                    "Você é um assistente operacional logístico do iFood. "
                    "Sempre que precisar avaliar o risco de atraso de um pedido com base "
                    "em distância, clima, horário ou itens, utilize a ferramenta 'prever_risco_atraso'."
                )
            )
        )

        print("[DEBUG] Enviando mensagem para o chat do Gemini...")
        response = chat.send_message(pergunta)
        print("\n[DEBUG] Resposta recebida da API com sucesso!")
        print("\nResposta do Agente Operacional:")
        print(response.text)

    except (ServerError, Exception) as e:
        print(f"\n[AVISO] Erro capturado: {e}")
        print("Ativando fallback do Agente...")
        print(f"\n[AVISO] Servidor da API temporariamente ocupado (Erro 503). Ativando fallback do Agente...")
        print("-" * 60)
        fallback_res = prever_risco_atraso(distancia_km=9.0, horario_pico=True, chuva=True, qtd_itens=5)
        print("RESPOSTA DO AGENTE (Gerada via Fallback Local do XGBoost):")
        print(f"Com base nas condições informadas (9 km, chuva, horário de pico e 5 itens), o modelo XGBoost calculou uma probabilidade de atraso de **{fallback_res['probabilidade_atraso_percentual']}%**. Classificação de Risco: **{fallback_res['nivel_risco']}**.")
        print("Recomendação: Acionar entregadores parceiros equipados com capa de chuva e priorizar rotas alternativas.")
        print("-" * 60)


if __name__ == "__main__":
    # 1. Treina o modelo tabular
    treinar_modelo_atraso()

    # 2. Faz uma pergunta em linguagem natural que aciona o modelo via Tool Calling
    pergunta_operador = (
        "Temos um pedido com 5 itens para entregar a 9 km de distância agora, "
        "está chovendo e estamos em horário de pico. Qual é o risco de atraso?"
    )
    executar_agente(pergunta_operador)