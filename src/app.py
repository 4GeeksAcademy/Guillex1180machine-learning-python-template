"""
Script de producción: Análisis de Sentimiento en Reseñas
WeLoveReviews - Harbor House Café

Este script carga las reseñas desde data/raw/reviews.csv, ejecuta inferencia
con nlptown/bert-base-multilingual-uncased-sentiment y guarda los resultados
enriquecidos en data/processed/reviews_with_sentiment.csv.
"""

import pandas as pd
import numpy as np
from transformers import pipeline
import torch
import os
import sys
from pathlib import Path


# ─── Configuración ───────────────────────────────────────────────────────────

# Fijar el nombre del modelo (pinned)
MODEL_NAME = "nlptown/bert-base-multilingual-uncased-sentiment"

# Rutas
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = BASE_DIR / "data" / "raw" / "reviews.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_PATH = PROCESSED_DIR / "reviews_with_sentiment.csv"


def map_sentiment(predicted_stars):
    """Mapea estrellas predichas a banda de sentimiento."""
    if predicted_stars <= 2:
        return "Negativo"
    elif predicted_stars == 3:
        return "Neutral"
    else:
        return "Positivo"


def load_data(path):
    """Carga el dataset de reseñas."""
    print(f"📂 Cargando datos desde: {path}")
    df = pd.read_csv(path)
    print(f"   → {len(df)} reseñas cargadas")
    return df


def load_model(model_name):
    """Carga el pipeline de sentiment analysis UNA SOLA VEZ."""
    print(f"🤖 Cargando modelo: {model_name}")
    device = 0 if torch.cuda.is_available() else -1
    sentiment_pipeline = pipeline(
        "sentiment-analysis",
        model=model_name,
        tokenizer=model_name,
        device=device,
    )
    print(f"   → Modelo cargado en {'GPU' if torch.cuda.is_available() else 'CPU'}")
    return sentiment_pipeline


def run_inference(df, sentiment_pipeline):
    """Ejecuta inferencia sobre todas las reseñas."""
    print("⚡ Ejecutando inferencia...")

    texts = df["review_text"].tolist()
    results = sentiment_pipeline(texts, truncation=True, max_length=512)

    predicted_stars = []
    predicted_sentiment = []
    confidence = []

    for result in results:
        label = result["label"]
        score = result["score"]
        stars = int(label.split()[0])

        predicted_stars.append(stars)
        predicted_sentiment.append(map_sentiment(stars))
        confidence.append(score)

    df_result = df.copy()
    df_result["predicted_stars"] = predicted_stars
    df_result["predicted_sentiment"] = predicted_sentiment
    df_result["confidence"] = confidence

    return df_result


def save_results(df, path):
    """Guarda los resultados en CSV."""
    os.makedirs(path.parent, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"💾 Resultados guardados en: {path}")

    # Resumen
    print("\n=== Resumen ===")
    print(f"Total reseñas procesadas: {len(df)}")
    print(f"Rating promedio REAL: {df['rating'].mean():.2f}★")
    print(f"Rating promedio PREDICHO: {df['predicted_stars'].mean():.2f}★")

    dist_real = df["rating"].value_counts().sort_index()
    print(f"\nDistribución REAL de ratings:")
    for stars, count in dist_real.items():
        print(f"   {stars}★: {count} ({count/len(df)*100:.1f}%)")

    dist_pred = df["predicted_sentiment"].value_counts()
    print(f"\nDistribución PREDICHA de sentimiento:")
    for sent, count in dist_pred.items():
        print(f"   {sent}: {count} ({count/len(df)*100:.1f}%)")


def main():
    print("=" * 60)
    print("🔍 WeLoveReviews - Análisis de Sentimiento")
    print("=" * 60)

    # 1. Cargar datos
    df = load_data(RAW_PATH)

    # 2. Cargar modelo (una sola vez)
    sentiment_pipeline = load_model(MODEL_NAME)

    # 3. Ejecutar inferencia
    df_results = run_inference(df, sentiment_pipeline)

    # 4. Guardar resultados
    save_results(df_results, OUTPUT_PATH)

    print("\n✅ Proceso completado exitosamente")
    return 0


if __name__ == "__main__":
    sys.exit(main())
