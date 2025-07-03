import pandas as pd
import re
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pyvi import ViTokenizer
import uvicorn
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from elasticsearch import Elasticsearch
from rapidfuzz import fuzz

import unicodedata
from underthesea import word_tokenize, pos_tag

VI_STOPWORDS = set([
    "và", "là", "của", "có", "cho", "một", "các", "những", "được", "với", "trong", "khi", "đã", "này", "thì", "lại"
    # ... add more stopwords
])

def normalize_unicode(text):
    return unicodedata.normalize('NFC', text)

def remove_diacritics(text):
    return ''.join(
        c for c in unicodedata.normalize('NFD', text)
        if unicodedata.category(c) != 'Mn'
    )

def remove_stopwords(tokens):
    return [w for w in tokens if w not in VI_STOPWORDS]

def vi_preprocess(text, remove_diacritics_flag=False, keep_pos=None):
    text = normalize_unicode(text)
    text = text.lower().strip()
    text = re.sub(r"[-./,;:!?()\[\]{}'\"\\|@#$%^&*+=~`<>]", " ", text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    tokens = word_tokenize(text, format="text").split()
    if keep_pos:
        tagged = pos_tag(' '.join(tokens))
        tokens = [w for w, pos in tagged if pos in keep_pos]
    tokens = remove_stopwords(tokens)
    text = ' '.join(tokens)
    if remove_diacritics_flag:
        text = remove_diacritics(text)
    return text.strip()

def is_meaningful(text):
    text = text.strip()
    if re.fullmatch(r'[^a-zA-Zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễ'
                    r'ìíịỉĩòóọỏõôồốộổỗơờớợởỡ'
                    r'ùúụủũưừứựữỳýỵỷỹđ\s]+', text):
        return False
    if text.isdigit():
        return False
    if len(set(text)) == 1:
        return False
    return len(re.findall(r'[a-zA-Zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễ'
                          r'ìíịỉĩòóọỏõôồốộổỗơờớợởỡ'
                          r'ùúụủũưừứựữỳýỵỷỹđ]', text)) >= 3

def fallback_response(client, collection_name):
    result = client.scroll(collection_name, limit=100)[0]
    for point in result:
        if point.payload.get('pattern', '') == '(.*)':
            return point.payload.get('answer')
    return "Xin lỗi, tôi chưa hiểu ý bạn. Bạn có thể diễn đạt lại không?"

# ==== Đọc dữ liệu từ Excel và lưu vào Qdrant & Elasticsearch ====
def upload_patterns_to_qdrant_and_elastic(
    excel_path, collection_name, model, es_index,
    qdrant_host="localhost", qdrant_port=6333, es_host="localhost", es_port=9200
):
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    es = Elasticsearch([f"http://{es_host}:{es_port}"])
    if not es.indices.exists(index=es_index):
        es.indices.create(index=es_index)
    df = pd.read_excel(excel_path)
    df = df.dropna(subset=['question', 'answer'])
    patterns_list = []
    for _, row in df.iterrows():
        patterns = [p.strip() for p in str(row['question']).split('|')]
        for pattern in patterns:
            if pattern:
                pattern_processed = vi_preprocess(pattern)
                doc = {
                    "pattern": pattern,
                    "pattern_processed": pattern_processed,
                    "answer": row['answer']
                }
                patterns_list.append(doc)
                es.index(index=es_index, document=doc)
    questions_for_embedding = [p['pattern_processed'] for p in patterns_list]
    embeddings = model.encode(questions_for_embedding)
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=embeddings.shape[1],
                distance=Distance.COSINE
            )
        )
    points = []
    for i, (p, emb) in enumerate(zip(patterns_list, embeddings)):
        points.append(PointStruct(
            id=i,
            vector=emb.tolist(),
            payload={
                "pattern": p['pattern'],
                "pattern_processed": p['pattern_processed'],
                "answer": p['answer']
            }
        ))
    client.upsert(
        collection_name=collection_name,
        points=points,
        wait=True
    )
    print(f"Đã upload {len(points)} patterns vào Qdrant & Elasticsearch!")
    return client, es

# ==== Lấy patterns từ Qdrant ====
def load_patterns_from_qdrant(client, collection_name, limit=10000):
    patterns_list = []
    try:
        points = client.scroll(collection_name=collection_name, limit=limit)[0]
        for point in points:
            payload = point.payload
            patterns_list.append({
                'pattern': payload.get('pattern', ''),
                'pattern_processed': payload.get('pattern_processed', ''),
                'answer': payload.get('answer', '')
            })
    except Exception as e:
        print(f"❌ Lỗi khi load patterns từ Qdrant: {e}")
    return patterns_list

# ==== Search Elasticsearch ====
def search_elasticsearch(user_input, es, es_index, top_k=10):
    query = {
        "multi_match": {
            "query": user_input,
            "fields": ["pattern", "pattern_processed"],
            "fuzziness": "AUTO"
        }
    }
    res = es.search(index=es_index, query=query, size=top_k)
    results = []
    for hit in res["hits"]["hits"]:
        results.append({
            "pattern_processed": hit["_source"]["pattern_processed"],
            "answer": hit["_source"]["answer"],
            "score_es": hit["_score"]
        })
    return results

# ==== Hybrid Matching: Fuzzy, Keyword, Semantic (Qdrant) + Lexical (Elasticsearch) ====
def hybrid_matching_qdrant(
    user_input, client, collection_name, model, es, es_index,
    top_k_each=10, semantic_threshold=0.7, hybrid_threshold=0.7  # <-- ngưỡng điểm tổng hợp
):
    if not is_meaningful(user_input):
        return fallback_response(client, collection_name)

    user_input_p = vi_preprocess(user_input)
    user_words = set(user_input_p.split())

    patterns_list = load_patterns_from_qdrant(client, collection_name, limit=10000)
    if not patterns_list:
        return fallback_response(client, collection_name)

    # Fuzzy + Keyword Overlap Matching
    fuzzy_candidates = []
    for p in patterns_list:
        pattern_p = p["pattern_processed"]
        pattern_words = set(pattern_p.split())
        f_score = fuzz.token_set_ratio(user_input_p, pattern_p) / 100
        k_score = len(user_words & pattern_words) / len(pattern_words) if pattern_words else 0
        score = (f_score + k_score) / 2
        fuzzy_candidates.append((score, p))
    fuzzy_candidates.sort(key=lambda x: x[0], reverse=True)
    top_fuzzy = fuzzy_candidates[:top_k_each]

    # Semantic Search từ Qdrant
    input_emb = model.encode([user_input_p])[0].tolist()
    semantic_hits = client.search(
        collection_name=collection_name,
        query_vector=input_emb,
        limit=top_k_each
    )
    top_semantic = []
    for hit in semantic_hits:
        if hit.score >= semantic_threshold:
            top_semantic.append({
                "score": hit.score,
                "pattern_processed": vi_preprocess(hit.payload.get("pattern", "")),
                "answer": hit.payload.get("answer", "")
            })

    # Lexical Search từ Elasticsearch
    top_lexical = search_elasticsearch(user_input, es, es_index, top_k_each)

    # Gộp ba danh sách + Loại trùng
    seen = set()
    combined = []

    for score, p in top_fuzzy:
        key = p["pattern_processed"]
        if key not in seen:
            seen.add(key)
            combined.append({
                "pattern_processed": p["pattern_processed"],
                "answer": p["answer"],
                "score_fuzzy": score,
                "score_semantic": 0,
                "score_es": 0
            })

    for sem in top_semantic:
        key = sem["pattern_processed"]
        if key not in seen:
            seen.add(key)
            combined.append({
                "pattern_processed": key,
                "answer": sem["answer"],
                "score_fuzzy": 0,
                "score_semantic": sem["score"],
                "score_es": 0
            })
        else:
            for c in combined:
                if c["pattern_processed"] == key:
                    c["score_semantic"] = sem["score"]
                    break

    for lex in top_lexical:
        key = lex["pattern_processed"]
        if key not in seen:
            seen.add(key)
            combined.append({
                "pattern_processed": key,
                "answer": lex["answer"],
                "score_fuzzy": 0,
                "score_semantic": 0,
                "score_es": lex["score_es"]
            })
        else:
            for c in combined:
                if c["pattern_processed"] == key:
                    c["score_es"] = lex["score_es"]
                    break

    if not combined:
        return fallback_response(client, collection_name)

    # Tính điểm tổng hợp và chọn tốt nhất, kiểm tra ngưỡng
    for c in combined:
        c["hybrid_score"] = (
            c["score_fuzzy"] +
            c["score_semantic"] +
            (c["score_es"] / 10)
        ) / 3

    combined.sort(key=lambda x: x["hybrid_score"], reverse=True)

    if combined[0]["hybrid_score"] < hybrid_threshold:
        return fallback_response(client, collection_name)
    return combined[0]["answer"]

# ==== FastAPI API ====
class QueryRequest(BaseModel):
    chatInput: str
    sessionId: str = None

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==== Khởi tạo model, upload data vào Qdrant & Elasticsearch ====
semantic_model = SentenceTransformer("VoVanPhuc/sup-SimCSE-VietNamese-phobert-base")
collection_name = "chatbot_patterns"
es_index = "chatbot_patterns"

client, es = upload_patterns_to_qdrant_and_elastic(
    excel_path='data/data_test.xlsx',
    collection_name=collection_name,
    model=semantic_model,
    es_index=es_index
)

@app.post("/")
async def chatbot_api(request: QueryRequest):
    user_input = request.chatInput
    response = hybrid_matching_qdrant(
        user_input, client, collection_name, semantic_model, es, es_index
    )
    return {"output": response}

if __name__ == "__main__":
    uvicorn.run("chatbot:app", host="0.0.0.0", port=8000, reload=False)

# uvicorn chatbot:app --host 0.0.0.0 --port 8000