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
from rapidfuzz import fuzz
import numpy as np

# ==== Tiền xử lý tiếng Việt ====
def vi_preprocess(text):
    text = text.lower().strip()
    text = re.sub(r"[-./,;:!?()\[\]{}'\"\\|@#$%^&*+=~`<>]", " ", text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = ViTokenizer.tokenize(text)
    return text.strip()

# ==== Đọc dữ liệu từ Excel và lưu vào Qdrant nếu chưa có ====
def upload_patterns_to_qdrant(excel_path, collection_name, model, qdrant_host="localhost", qdrant_port=6333):
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    df = pd.read_excel(excel_path)
    df = df.dropna(subset=['question', 'answer'])
    patterns_list = []
    for _, row in df.iterrows():
        patterns = [p.strip() for p in str(row['question']).split('|')]
        for pattern in patterns:
            if pattern:
                pattern_processed = vi_preprocess(pattern)
                patterns_list.append({
                    'pattern': pattern,
                    'pattern_processed': pattern_processed,
                    'answer': row['answer']
                })
    # Tạo embedding
    questions_for_embedding = [p['pattern_processed'] for p in patterns_list]
    embeddings = model.encode(questions_for_embedding)
    # Tạo collection nếu chưa có
    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=embeddings.shape[1],
                distance=Distance.COSINE
            )
        )
    # Lưu vào Qdrant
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
    print(f"Đã upload {len(points)} patterns vào Qdrant!")
    return client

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

def is_meaningful(text):
    text = text.strip()
    if re.fullmatch(r'[^a-zA-Zà��ạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễ'
                    r'ìíịỉĩòóọỏõôồốộổỗơờớợởỡ'
                    r'ùúụủũưừứựửữỳýỵỷ��đ\s]+', text):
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

# ==== Hybrid Matching: Fuzzy, Keyword, Semantic (Qdrant) ====
def hybrid_matching_qdrant(user_input, client, collection_name, model, top_k_each=10, semantic_threshold=0.7, hybrid_threshold=0.8):
    if not is_meaningful(user_input):
        return fallback_response(client, collection_name)

    user_input_p = vi_preprocess(user_input)
    user_words = set(user_input_p.split())

    # ==== 1. Lấy patterns từ Qdrant ====
    patterns_list = load_patterns_from_qdrant(client, collection_name, limit=10000)
    if not patterns_list:
        return fallback_response(client, collection_name)

    # ==== 2. Fuzzy + Keyword Overlap Matching ====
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

    # ==== 3. Semantic Search từ Qdrant ====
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

    # ==== 4. Gộp hai danh sách + Loại trùng ====
    seen = set()
    combined = []

    # Add fuzzy candidates
    for score, p in top_fuzzy:
        key = p["pattern"]
        if key not in seen:
            seen.add(key)
            combined.append({
                "pattern_processed": p["pattern_processed"],
                "answer": p["answer"],
                "score_fuzzy": score,
                "score_semantic": 0  # chưa tính
            })

    # Add semantic candidates
    for sem in top_semantic:
        key = sem["pattern_processed"]
        if key not in seen:
            seen.add(key)
            combined.append({
                "pattern_processed": key,
                "answer": sem["answer"],
                "score_fuzzy": 0,
                "score_semantic": sem["score"]
            })
        else:
            # Nếu đã tồn tại từ fuzzy, cập nhật thêm điểm semantic
            for c in combined:
                if c["pattern_processed"] == key:
                    c["score_semantic"] = sem["score"]
                    break

    if not combined:
        return fallback_response(client, collection_name)

    # ==== 5. Tính điểm tổng hợp và áp dụng hybrid threshold ====
    final_candidates = []
    for c in combined:
        # Tính hybrid score dựa trên số điểm thực sự có
        scores = []
        if c["score_fuzzy"] > 0:
            scores.append(c["score_fuzzy"])
        if c["score_semantic"] > 0:
            scores.append(c["score_semantic"])

        c["hybrid_score"] = sum(scores) / len(scores) if scores else 0

        # Chỉ giữ lại các candidates có hybrid_score >= hybrid_threshold
        if c["hybrid_score"] >= hybrid_threshold:
            final_candidates.append(c)

    # Nếu không có candidate nào đạt threshold, trả về fallback
    if not final_candidates:
        return fallback_response(client, collection_name)

    final_candidates.sort(key=lambda x: x["hybrid_score"], reverse=True)
    return final_candidates[0]["answer"]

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

# ==== Khởi tạo model, upload data vào Qdrant (chạy 1 lần khi start) ====
semantic_model = SentenceTransformer("VoVanPhuc/sup-SimCSE-VietNamese-phobert-base")
collection_name = "chatbot_patterns"
client = upload_patterns_to_qdrant(
    excel_path='data/data_test.xlsx',
    collection_name=collection_name,
    model=semantic_model
)

@app.post("/")
async def chatbot_api(request: QueryRequest):
    user_input = request.chatInput
    response = hybrid_matching_qdrant(user_input, client, collection_name, semantic_model)
    return {"output": response}

if __name__ == "__main__":
    uvicorn.run("chatbot:app", host="0.0.0.0", port=8000, reload=False)

# uvicorn chatbot:app --host 0.0.0.0 --port 8000