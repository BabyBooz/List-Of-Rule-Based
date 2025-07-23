import pandas as pd
import re
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from elasticsearch import Elasticsearch
from rapidfuzz import fuzz
from underthesea import word_tokenize
from chatterbot import ChatBot
from chatterbot.trainers import ListTrainer

# Vietnamese stopwords
VI_STOPWORDS = {"và", "là", "của", "có", "cho", "một", "các", "những", "được", "với", "trong", "khi", "đã", "này", "thì", "lại"}

def vi_preprocess(text):
    """Tiền xử lý văn bản tiếng Việt"""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    tokens = word_tokenize(text, format="text").split()
    tokens = [w for w in tokens if w not in VI_STOPWORDS]
    return ' '.join(tokens).strip()

def is_meaningful(text):
    """Kiểm tra xem văn bản có ý nghĩa không"""
    text = text.strip()
    if text.isdigit() or len(set(text)) == 1:
        return False
    return len(re.findall(r'[a-zA-Zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựữỳýỵỷỹđ]', text)) >= 3

def fallback_response(chatterbot_instance=None, user_input=""):
    """Phản hồi dự phòng"""
    if chatterbot_instance and user_input:
        try:
            return str(chatterbot_instance.get_response(user_input))
        except:
            pass
    return "Xin lỗi, tôi chưa hiểu ý bạn. Bạn có thể diễn đạt lại không?"

def upload_patterns_to_qdrant_and_elastic(excel_path, collection_name, model, es_index):
    """Upload patterns vào Qdrant và Elasticsearch"""
    client = QdrantClient(host="localhost", port=6333)
    es = Elasticsearch(["http://localhost:9200"])

    if not es.indices.exists(index=es_index):
        es.indices.create(index=es_index)

    df = pd.read_excel(excel_path).dropna(subset=['question', 'answer'])
    patterns_list = []

    for _, row in df.iterrows():
        patterns = [p.strip() for p in str(row['question']).split('|')]
        for pattern in patterns:
            if pattern:
                pattern_processed = vi_preprocess(pattern)
                doc = {"pattern": pattern, "pattern_processed": pattern_processed, "answer": row['answer']}
                patterns_list.append(doc)
                es.index(index=es_index, document=doc)

    embeddings = model.encode([p['pattern_processed'] for p in patterns_list])

    if not client.collection_exists(collection_name):
        client.create_collection(collection_name=collection_name, vectors_config=VectorParams(size=embeddings.shape[1], distance=Distance.COSINE))

    points = [PointStruct(id=i, vector=emb.tolist(), payload=p) for i, (p, emb) in enumerate(zip(patterns_list, embeddings))]
    client.upsert(collection_name=collection_name, points=points, wait=True)

    print(f"✅ Uploaded {len(points)} patterns!")
    return client, es

def load_patterns_from_qdrant(client, collection_name, limit=10000):
    """Load patterns từ Qdrant"""
    try:
        points = client.scroll(collection_name=collection_name, limit=limit)[0]
        return [{'pattern': p.payload.get('pattern', ''), 'pattern_processed': p.payload.get('pattern_processed', ''), 'answer': p.payload.get('answer', '')} for p in points]
    except:
        return []

def search_elasticsearch(user_input, es, es_index, top_k=10):
    """Tìm kiếm trong Elasticsearch"""
    query = {"multi_match": {"query": user_input, "fields": ["pattern", "pattern_processed"], "fuzziness": "AUTO"}}
    res = es.search(index=es_index, query=query, size=top_k)
    return [{"pattern_processed": hit["_source"]["pattern_processed"], "answer": hit["_source"]["answer"], "score_es": hit["_score"]} for hit in res["hits"]["hits"]]

def hybrid_matching_with_chatterbot(user_input, client, collection_name, model, es, es_index, chatterbot_instance, top_k_each=10, semantic_threshold=0.7, hybrid_threshold=0.7):
    """Hybrid matching với ChatterBot integration"""
    if not is_meaningful(user_input):
        return fallback_response(chatterbot_instance, user_input)

    user_input_p = vi_preprocess(user_input)
    user_words = set(user_input_p.split())
    patterns_list = load_patterns_from_qdrant(client, collection_name, limit=10000)

    if not patterns_list:
        return fallback_response(chatterbot_instance, user_input)

    # Fuzzy + Keyword matching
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

    # Semantic search
    input_emb = model.encode([user_input_p])[0].tolist()
    semantic_hits = client.search(collection_name=collection_name, query_vector=input_emb, limit=top_k_each)
    top_semantic = [{"score": hit.score, "pattern_processed": vi_preprocess(hit.payload.get("pattern", "")), "answer": hit.payload.get("answer", "")} for hit in semantic_hits if hit.score >= semantic_threshold]

    # Elasticsearch search
    top_lexical = search_elasticsearch(user_input, es, es_index, top_k_each)

    # Combine results
    seen = set()
    combined = []

    for score, p in top_fuzzy:
        key = p["pattern_processed"]
        if key not in seen:
            seen.add(key)
            combined.append({"pattern_processed": key, "answer": p["answer"], "score_fuzzy": score, "score_semantic": 0, "score_es": 0})

    for sem in top_semantic:
        key = sem["pattern_processed"]
        if key not in seen:
            seen.add(key)
            combined.append({"pattern_processed": key, "answer": sem["answer"], "score_fuzzy": 0, "score_semantic": sem["score"], "score_es": 0})
        else:
            for c in combined:
                if c["pattern_processed"] == key:
                    c["score_semantic"] = sem["score"]
                    break

    for lex in top_lexical:
        key = lex["pattern_processed"]
        if key not in seen:
            seen.add(key)
            combined.append({"pattern_processed": key, "answer": lex["answer"], "score_fuzzy": 0, "score_semantic": 0, "score_es": lex["score_es"]})
        else:
            for c in combined:
                if c["pattern_processed"] == key:
                    c["score_es"] = lex["score_es"]
                    break

    if not combined:
        return fallback_response(chatterbot_instance, user_input)

    # Calculate hybrid score
    for c in combined:
        c["hybrid_score"] = (c["score_fuzzy"] + c["score_semantic"] + (c["score_es"] / 10)) / 3

    combined.sort(key=lambda x: x["hybrid_score"], reverse=True)

    # Use ChatterBot if score is low
    if combined[0]["hybrid_score"] < hybrid_threshold:
        return fallback_response(chatterbot_instance, user_input)

    return combined[0]["answer"]

def initialize_chatterbot():
    """Khởi tạo ChatterBot"""
    try:
        chatbot = ChatBot("VietNamese_Chatbot", storage_adapter='chatterbot.storage.SQLStorageAdapter', database_uri='sqlite:///database.sqlite3')
        trainer = ListTrainer(chatbot)
        trainer.train(["Xin chào", "Xin chào! Tôi có thể giúp gì cho bạn?", "Cảm ơn", "Không có gì!", "Tạm biệt", "Tạm biệt! Chúc bạn một ngày tốt lành!"])
        print("✅ ChatterBot initialized!")
        return chatbot
    except Exception as e:
        print(f"❌ ChatterBot error: {e}")
        return None

# FastAPI setup
class QueryRequest(BaseModel):
    chatInput: str
    sessionId: str = None

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

# Initialize components
semantic_model = SentenceTransformer("VoVanPhuc/sup-SimCSE-VietNamese-phobert-base")
collection_name = "chatbot_patterns"
es_index = "chatbot_patterns"

chatterbot_instance = initialize_chatterbot()
client, es = upload_patterns_to_qdrant_and_elastic('data/data_test.xlsx', collection_name, semantic_model, es_index)

@app.post("/")
async def chatbot_api(request: QueryRequest):
    response = hybrid_matching_with_chatterbot(request.chatInput, client, collection_name, semantic_model, es, es_index, chatterbot_instance)
    return {"output": response}

if __name__ == "__main__":
    uvicorn.run("chatbot:app", host="0.0.0.0", port=8001, reload=False)
