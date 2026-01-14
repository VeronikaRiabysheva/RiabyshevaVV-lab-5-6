import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"
import chromadb
from sentence_transformers import SentenceTransformer
import pandas as pd
import numpy as np
import csv
from typing import List, Dict

# Загрузка модели
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
print("Модель для эмбеддингов загружена")

# Создание клиента ChromaDB (в памяти)
client = chromadb.Client()
# Создание коллекции
collection = client.create_collection(
    name="documents_collection",
    metadata={"hnsw:space": "cosine"}  # Использование косинусного расстояния
)
print("Коллекция создана")

# Примеры документов для базы знаний
documents = [
    "Машинное обучение - это область искусственного интеллекта",
    "Глубокое обучение использует нейронные сети с множеством слоев",
    "Трансформеры revolutionized обработку естественного языка",
    "BERT является популярной моделью для понимания текста",
    "GPT модели используются для генерации текста",
    "Векторные базы данных хранят embeddings для семантического поиска",
    "ChromaDB - это open-source векторная база данных",
    "Semantic search позволяет находить документы по смыслу",
    "Neural networks inspired биологическими нейронными сетями",
    "Natural Language Processing обрабатывает человеческий язык"
]
# Создание метаданных и идентификаторов
metadata = [{"category": "AI", "source": "educational"} for _ in range(len(documents))]
ids = [f"doc_{i}" for i in range(len(documents))]
print(f"Подготовлено {len(documents)} документов")

# Генерация эмбеддингов для документов
embeddings = model.encode(documents).tolist()

# Добавление документов в коллекцию
collection.add(
    documents=documents,
    embeddings=embeddings,
    metadatas=metadata,
    ids=ids
)
print("Документы добавлены в коллекцию")
def semantic_search(query: str, n_results: int = 3):
    # Генерация эмбеддинга для запроса
    query_embedding = model.encode([query]).tolist()
    # Поиск похожих документов
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "distances", "metadatas"]
    )
    return results

# Тестовые запросы
test_queries = [
    "искусственный интеллект",
    "нейронные сети",
    "обработка текста",
    "базы данных"
]
print("\nРезультаты семантического поиска:")
for query in test_queries:
    print(f"\nЗапрос: '{query}'")
    results = semantic_search(query)
    for i, (doc, distance) in enumerate(zip(results['documents'][0], results['distances'][0])):
        print(f"{i+1}. {doc} (расстояние: {distance:.4f})")


def filtered_search(query: str, filter_dict: Dict, n_results: int = 2):
    query_embedding = model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        where=filter_dict,
        include=["documents", "distances", "metadatas"]
    )
    return results

# Поиск с фильтрацией
print("\n\nПоиск с фильтрацией по категории:")
results = filtered_search(
    "модели машинного обучения",
    {"category": "AI"},
    n_results=2
)
for i, (doc, distance) in enumerate(zip(results['documents'][0], results['distances'][0])):
    print(f"{i+1}. {doc} (расстояние: {distance:.4f})")

# Анализ коллекции
print(f"\nИнформация о коллекции:")
print(f"Количество документов: {collection.count()}")
# Получение нескольких документов
sample_docs = collection.get(ids=["doc_0", "doc_1"])
print("\nПримеры документов:")
for doc in sample_docs['documents']:
    print(f"- {doc}")

# Создание персистентного клиента
persistent_client = chromadb.PersistentClient(path="./chroma_db")

# Создание или получение персистентной коллекции (фикс для существования)
persistent_collection = persistent_client.get_or_create_collection(
    name="persistent_docs",
    metadata={"hnsw:space": "cosine"}
)

# Если коллекция уже существовала, очищаем её (удаляем старые документы)
persistent_collection.delete(ids=persistent_collection.get()['ids'])  # Очищаем все ID

# Добавление документов в персистентную коллекцию (первые 5)
persistent_collection.add(
    documents=documents[:5],
    embeddings=embeddings[:5],
    metadatas=metadata[:5],
    ids=ids[:5]
)
print("Персистентная коллекция создана/обновлена и заполнена")

# Проверка загрузки
loaded_collection = persistent_client.get_collection("persistent_docs")
print(f"Загружено документов: {loaded_collection.count()}")

# Создание коллекции с реальными данными
def create_news_collection():
    # Пример данных (в реальности можно загрузить из файла)
    news_data = [
        "Рынок акций вырос на 2% сегодня",
        "Новая технология в области искусственного интеллекта представлена",
        "Криптовалюты показывают волатильность на рынке",
        "Ученые сделали breakthrough в квантовых вычислениях",
        "Центральные банки обсуждают monetary policy"
    ]
    news_metadata = [
        {"category": "finance", "date": "2024-01-15"},
        {"category": "technology", "date": "2024-01-15"},
        {"category": "crypto", "date": "2024-01-14"},
        {"category": "science", "date": "2024-01-14"},
        {"category": "economics", "date": "2024-01-13"}
    ]
    news_ids = [f"news_{i}" for i in range(len(news_data))]
    news_embeddings = model.encode(news_data).tolist()

    news_collection = client.create_collection(name="news_collection")
    news_collection.add(
        documents=news_data,
        embeddings=news_embeddings,
        metadatas=news_metadata,
        ids=news_ids
    )
    return news_collection

# Тестирование новостной коллекции
news_coll = create_news_collection()
results = news_coll.query(
    query_embeddings=model.encode(["финансовые новости"]).tolist(),
    n_results=2
)
print("\nПоиск в новостной коллекции:")
for doc in results['documents'][0]:
    print(f"- {doc}")


def create_news_collection():
    csv_data = [
        ["title", "description", "category", "rating", "publish_date"],
        ["Рынок акций вырос", "Рынок акций вырос на 2% сегодня", "finance", 4.5, "2024-01-15"],
        ["Новая AI технология", "Новая технология в области искусственного интеллекта представлена", "technology", 5.0, "2024-01-15"],
        ["Крипто волатильность", "Криптовалюты показывают волатильность на рынке", "crypto", 3.8, "2024-01-14"],
        ["Квантовый breakthrough", "Ученые сделали breakthrough в квантовых вычислениях", "science", 4.7, "2024-01-14"],
        ["Monetary policy", "Центральные банки обсуждают monetary policy", "economics", 4.2, "2024-01-13"]
    ]
    with open("news_data.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(csv_data)
    print("CSV-файл с реальными данными создан")

    news_df = pd.read_csv("news_data.csv")
    news_documents = news_df["description"].tolist()     
    news_metadata = []
    for _, row in news_df.iterrows():
        meta = {
            "title": row["title"],
            "category": row["category"],
            "rating": float(row["rating"]),
            "publish_date": row["publish_date"]
        }
        news_metadata.append(meta)
    news_ids = [f"news_{i}" for i in range(len(news_documents))]

    embed_texts = [f"{desc} (rating: {meta['rating']}, date: {meta['publish_date']})" for desc, meta in zip(news_documents, news_metadata)]
    news_embeddings = model.encode(embed_texts).tolist()

    news_collection2 = client.create_collection(name="news_collection2")
    news_collection2.add(
        documents=news_documents,
        embeddings=news_embeddings,
        metadatas=news_metadata,
        ids=news_ids
    )
    return news_collection2

# Тестирование новостной коллекции
news_coll = create_news_collection()
results = news_coll.query(
    query_embeddings=model.encode(["финансовые новости"]).tolist(),
    n_results=2
)
print("\nПоиск в новостной коллекции (с учётом типов данных):")
for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
    print(f"- {doc} (category: {meta['category']}, rating: {meta['rating']}, date: {meta['publish_date']})")

conditional_query = "повышение на 2% или больше" 
conditional_results = news_coll.query(
    query_embeddings=model.encode([conditional_query]).tolist(),
    n_results=3  
)
print("\nУсловный поиск: новости о повышении на 2% или больше:")
for i, (doc, distance, meta) in enumerate(zip(conditional_results['documents'][0], conditional_results['distances'][0], conditional_results['metadatas'][0])):
    print(f"{i+1}. {doc} (расстояние: {distance:.4f}, category: {meta['category']}, rating: {meta['rating']}, date: {meta['publish_date']})")