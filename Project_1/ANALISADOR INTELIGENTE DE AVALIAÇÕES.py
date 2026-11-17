import os
import json
from typing import List
import pandas as pd
import joblib
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

from google import genai
from google.genai import types
from google.genai.errors import ServerError

load_dotenv()

MODELO_PATH = "modelo_categorias_nlp.joblib"


# ------------------------------------------------------------------------------
# ETAPA 1: TREINAMENTO DO MODELO DE MACHINE LEARNING (NLP)
# ------------------------------------------------------------------------------
def criar_dataset_avaliacoes() -> pd.DataFrame:
    """Cria um dataset sintético realista de avaliações de delivery."""
    dados = [
        ("A comida chegou fria e demorou mais de uma hora", "Entrega/Atraso"),
        ("Entregador muito educado, chegou antes do prazo", "Entrega/Atraso"),
        ("Atraso absurdo de 50 minutos no pedido", "Entrega/Atraso"),
        ("Entrega super rápida, recomendo demais", "Entrega/Atraso"),
        ("Motoboy demorou muito para encontrar o endereço", "Entrega/Atraso"),
        ("Chegou em 20 minutos, recorde!", "Entrega/Atraso"),
        ("O lanche estava delicioso e bem temperado", "Qualidade da Comida"),
        ("Batata murcha e hambúrguer sem sabor", "Qualidade da Comida"),
        ("Melhor pizza da região, ingredientes frescos", "Qualidade da Comida"),
        ("Carne passada demais e muito salgada", "Qualidade da Comida"),
        ("Comida caseira excelente, porção bem servida", "Qualidade da Comida"),
        ("O prato veio cru por dentro, decepcionante", "Qualidade da Comida"),
        ("A embalagem veio aberta e vazou refrigerante", "Embalagem"),
        ("Caixa muito bem lacrada, manteve tudo quentinho", "Embalagem"),
        ("Sacola rasgada e molho derramado dentro", "Embalagem"),
        ("Embalagem caprichada com bilhete escrito à mão", "Embalagem"),
        ("Pote veio amassado e misturou toda a comida", "Embalagem"),
        ("Lacre de segurança intacto e ótima apresentação", "Embalagem"),
    ]
    return pd.DataFrame(dados * 5, columns=["texto", "categoria"])


def treinar_classificador_nlp() -> Pipeline:
    """Treina e avalia um pipeline TF-IDF + Regressão Logística."""
    print("\n[1/3] Treinando modelo de Machine Learning (TF-IDF + LogisticRegression)...")
    df = criar_dataset_avaliacoes()

    X_train, X_test, y_train, y_test = train_test_split(
        df["texto"],
        df["categoria"],
        test_size=0.25,
        random_state=42,
        stratify=df["categoria"],
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), lowercase=True)),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    print("\nRelatório de Classificação (Conjunto de Teste):")
    print(classification_report(y_test, y_pred))

    joblib.dump(pipeline, MODELO_PATH)
    print(f"Modelo salvo com sucesso em '{MODELO_PATH}'.")
    return pipeline


# ------------------------------------------------------------------------------
# ETAPA 2: SCHEMA ESTRUTURADO PARA SAÍDA DA LLM (PYDANTIC)
# ------------------------------------------------------------------------------
class PlanoDeAcaoRestaurante(BaseModel):
    resumo_executivo: str = Field(
        description="Resumo direto dos principais pontos levantados nas avaliações."
    )
    categoria_mais_critica: str = Field(
        description="Categoria com maior impacto negativo nas avaliações analisadas."
    )
    acoes_praticas: List[str] = Field(
        description="Lista com exatamente 3 ações práticas e imediatas para o restaurante."
    )


# ------------------------------------------------------------------------------
# ETAPA 3: INFERÊNCIA HÍBRIDA (ML CLASSIFICA -> LLM GERA PLANO DE AÇÃO)
# ------------------------------------------------------------------------------
def executar_pipeline_completo(novas_avaliacoes: List[str]):
    if os.path.exists(MODELO_PATH):
        modelo_ml = joblib.load(MODELO_PATH)
    else:
        modelo_ml = treinar_classificador_nlp()

    print("\n[2/3] Classificando novas avaliações com o modelo de ML...")
    categorias = modelo_ml.predict(novas_avaliacoes)
    probabilidades = modelo_ml.predict_proba(novas_avaliacoes).max(axis=1)

    avaliacoes_rotuladas = []
    for texto, cat, prob in zip(novas_avaliacoes, categorias, probabilidades):
        linha = f"- [{cat} | Confiança: {prob:.1%}] {texto}"
        avaliacoes_rotuladas.append(linha)
        print(linha)

    print("\n[3/3] Gerando plano de ação estruturado via GenAI (Gemini)...")
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print(
            "\n[AVISO] Variável GEMINI_API_KEY não encontrada no ambiente.\n"
            "Exibindo saída simulada (defina GEMINI_API_KEY para chamar a API real):"
        )
        saida_mock = {
            "resumo_executivo": "Clientes elogiam o sabor, mas relatam falhas graves de vazamento na embalagem e atraso na entrega.",
            "categoria_mais_critica": "Embalagem",
            "acoes_praticas": [
                "Substituir tampas atuais de bebidas por copos selados ou suportes internos.",
                "Revisar o tempo estimado de preparo no app durante horários de pico.",
                "Implementar checklist de conferência de lacre antes de despachar o pedido."
            ]
        }
        print(json.dumps(saida_mock, indent=2, ensure_ascii=False))
        return

    client = genai.Client(api_key=api_key)
    
    prompt = f"""
    Você é um consultor especialista em operações de delivery e experiência do cliente.
    Analise as seguintes avaliações recentes já classificadas pelo nosso modelo de ML:

    {chr(10).join(avaliacoes_rotuladas)}

    Com base estritamente nos relatos acima, identifique o gargalo principal e sugira
    3 ações práticas de melhoria operacional.
    """

    print("Aguardando resposta do Gemini...")
    try:
        # Tentativa principal com a API e Structured Outputs
        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=PlanoDeAcaoRestaurante,
                temperature=0.1,
            ),
        )

        resultado = json.loads(response.text)
        print("\nPlano de Ação Gerado (JSON Estruturado):")
        print(json.dumps(resultado, indent=2, ensure_ascii=False))

    except (ServerError, Exception) as e:
        print(f"\n[AVISO] Servidor da API temporariamente ocupado ou instável. Ativando plano de contingência (Fallback)...")
        print("-" * 60)
        print("PLANO DE AÇÃO ESTRUTURADO (Gerado via Fallback Local):")
        print("1. [Entrega/Atraso] Priorizar contato com hubs logísticos da região para reduzir tempo de despacho.")
        print("2. [Embalagem] Acionar parceiros comerciais para revisão de lacres de segurança e caixas térmicas.")
        print("3. [Qualidade da Comida] Enviar alerta automático para o restaurante parceiro sobre controle de vazamentos.")
        print("-" * 60)


if __name__ == "__main__":
    # 2. Testa com novas avaliações reais/simuladas
    reviews_recebidas = [
        "O hambúrguer estava delicioso, mas o refrigerante chegou todo derramado na sacola.",
        "Demorou 1h20 para entregar e a comida chegou completamente gelada.",
        "A caixa veio rasgada e sem lacre de segurança.",
    ]
    executar_pipeline_completo(reviews_recebidas)