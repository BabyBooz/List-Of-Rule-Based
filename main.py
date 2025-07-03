import pandas as pd
import re
from pyvi import ViTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from elasticsearch import Elasticsearch, helpers
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import uvicorn

# ==== Tiền xử lý tiếng Việt ====
def vi_preprocess(text):
    text = text.lower().strip()
    text = re.sub(r"[-./,;:!?()\[\]{}'\"\\|@#$%^&*+=~`<>]", " ", text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = ViTokenizer.tokenize(text)
    return text.strip()

# ==== Keyword Extraction (TF-IDF) ====
# Lấy ra top-k từ khóa quan trọng nhất trong văn bản dựa trên trọng số TF-IDF.
def extract_keywords(text, vectorizer, top_k=5):
    tfidf = vectorizer.transform([text])
    indices = np.argsort(tfidf.toarray()[0])[::-1]
    features = vectorizer.get_feature_names_out()
    top_keywords = [features[i] for i in indices[:top_k] if tfidf[0, i] > 0]
    return top_keywords

# ==== Pattern matching với keyword overlap ====
# Tính tỷ lệ trùng lặp từ khóa giữa câu hỏi người dùng và mẫu dữ liệu.
def keyword_overlap(user_keywords, candidate_keywords):
    if not candidate_keywords:
        return 0
    return len(set(user_keywords) & set(candidate_keywords)) / len(set(candidate_keywords))

# ==== Semantic search với Qdrant ====
def semantic_search_qdrant(client, collection_name, model, user_input, top_n=5):
    input_emb = model.encode([user_input])[0].tolist()
    results = client.search(
        collection_name=collection_name,
        query_vector=input_emb,
        limit=top_n
    )
    return [
        {
            "question": hit.payload.get("pattern", ""),
            "answer": hit.payload.get("answer", ""),
            "keyword": hit.payload.get("keyword", [])
        }
        for hit in results
    ]

# ==== Tìm kiếm bằng Elasticsearch ====
def search_elasticsearch(es_client, es_index, user_keywords, size=10):
    body = {
        "query": {
            "bool": {
                "should": [
                    {"match": {"question": " ".join(user_keywords)}},
                    {"match": {"answer": " ".join(user_keywords)}}
                ]
            }
        },
        "size": size
    }
    try:
        res = es_client.search(index=es_index, body=body)
        return [
            {
                "question": hit["_source"]["question"],
                "answer": hit["_source"]["answer"],
                "keyword": hit["_source"].get("keyword", [])
            }
            for hit in res["hits"]["hits"]
        ]
    except Exception as e:
        print(f"[Elasticsearch] Search error: {e}")
        return []


# ==== Index dữ liệu vào Elasticsearch nếu chưa có ====
def index_to_elasticsearch(df, es_client, es_index):
    if not es_client.indices.exists(index=es_index):
        es_client.indices.create(index=es_index)
        print(f"[Elasticsearch] Created index: {es_index}")
    res = es_client.count(index=es_index)
    if res['count'] == 0:
        actions = []
        for idx, row in df.iterrows():
            actions.append({
                "_index": es_index,
                "_id": idx,
                "_source": {
                    "question": row["question"],
                    "answer": row["answer"],
                    "keyword": row["keyword"] if isinstance(row["keyword"], list) else [row["keyword"]]
                }
            })
        helpers.bulk(es_client, actions)
        print(f"[Elasticsearch] Indexed {len(actions)} documents to {es_index}")

# ==== Index dữ liệu vào Qdrant nếu chưa có ====
def index_to_qdrant(df, qdrant_client, collection_name, model):
    questions = df["question_p"].tolist()
    embeddings = model.encode(questions)
    if not qdrant_client.collection_exists(collection_name):
        qdrant_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=embeddings.shape[1],
                distance=Distance.COSINE
            )
        )
        print(f"[Qdrant] Created collection: {collection_name}")
    # Kiểm tra số lượng points hiện tại
    info = qdrant_client.get_collection(collection_name)
    if info.points_count == 0:
        points = []
        for idx, (row, emb) in enumerate(zip(df.itertuples(), embeddings)):
            points.append(PointStruct(
                id=idx,
                vector=emb.tolist(),
                payload={
                    "pattern": row.question,
                    "answer": row.answer,
                    "keyword": row.keyword
                }
            ))
        qdrant_client.upsert(
            collection_name=collection_name,
            points=points,
            wait=True
        )
        print(f"[Qdrant] Indexed {len(points)} points to {collection_name}")

# ==== Workflow trả lời chatbot ====
def chatbot_reply(user_input, es_client, es_index, qdrant_client, collection_name, model, vectorizer):
    user_input_p = vi_preprocess(user_input)
    user_keywords = extract_keywords(user_input_p, vectorizer, top_k=5)
    es_results = search_elasticsearch(es_client, es_index, user_keywords, size=10)
    qdrant_results = semantic_search_qdrant(qdrant_client, collection_name, model, user_input_p, top_n=10)
    candidates = es_results + qdrant_results
    scored = []
    for c in candidates:
        overlap_score = keyword_overlap(user_keywords, c["keyword"])
        scored.append((overlap_score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    if scored and scored[0][0] > 0:
        return scored[0][1]["answer"]
    if qdrant_results:
        return qdrant_results[0]["answer"]
    return "Xin lỗi, tôi chưa hiểu ý bạn. Bạn có thể diễn đạt lại không?"

# ==== Khởi tạo (chạy một lần khi start) ====
df = pd.read_excel("data/data_test.xlsx")
df["question_p"] = df["question"].apply(vi_preprocess)
vectorizer = TfidfVectorizer(max_features=1000)
vectorizer.fit(df["question_p"])
df["keyword"] = df["question_p"].apply(lambda x: extract_keywords(x, vectorizer, top_k=5))

# Khởi tạo Elasticsearch
es_client = Elasticsearch("http://localhost:9200")
es_index = "chatbot_patterns"
index_to_elasticsearch(df, es_client, es_index)

# Khởi tạo Qdrant và SentenceTransformer
semantic_model = SentenceTransformer("keepitreal/vietnamese-sbert")
collection_name = "chatbot_patterns"
qdrant_client = QdrantClient(host="localhost", port=6333)
index_to_qdrant(df, qdrant_client, collection_name, semantic_model)

# ==== FastAPI ====
class QueryRequest(BaseModel):
    chatInput: str

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/")
async def chatbot_api(request: QueryRequest):
    user_input = request.chatInput
    response = chatbot_reply(
        user_input,
        es_client,
        es_index,
        qdrant_client,
        collection_name,
        semantic_model,
        vectorizer
    )
    return {"output": response}

# ==== Chạy server ====
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

# uvicorn main:app --host 0.0.0.0 --port 8000