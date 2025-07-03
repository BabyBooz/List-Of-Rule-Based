import pandas as pd
import re
from sentence_transformers import SentenceTransformer, util
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
# from pyvi import ViTokenizer
from qdrant_client import QdrantClient, models
import uvicorn

import unicodedata
from underthesea import word_tokenize, pos_tag


# ====== Đọc dữ liệu patterns từ file Excel ======
file_path = 'data/data_test.xlsx'
df = pd.read_excel(file_path)
patterns_list = []
for _, row in df.iterrows():
    patterns = [p.strip() for p in str(row['question']).split('|')]
    for pattern in patterns:
        patterns_list.append({'pattern': pattern, 'answer': row['answer']})

print("Đang tải mô hình semantic...")
semantic_model = SentenceTransformer("VoVanPhuc/sup-SimCSE-VietNamese-phobert-base")

def vi_preprocess(text):
    # Normalize Unicode
    text = unicodedata.normalize('NFC', text)
    # Lowercase
    text = text.lower()
    # Remove punctuation
    text = re.sub(r'[^\w\s]', ' ', text)
    # Tokenize
    tokens = word_tokenize(text)
    # POS Tagging
    tagged = pos_tag(' '.join(tokens))
    # Extract only nouns (N) and verbs (V)
    filtered = [word for word, tag in tagged if tag.startswith('N') or tag.startswith('V')]
    return ' '.join(filtered)

# ====== Qdrant Setup & Data Upsert ======
collection_name = "chatbot_patterns"
client = QdrantClient("localhost", port=6333)
embedding_dim = semantic_model.get_sentence_embedding_dimension()

# Tạo collection (chạy lại sẽ xóa và tạo mới)
client.recreate_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(size=embedding_dim, distance=models.Distance.COSINE),
)

# Tính embedding và lưu cả pattern gốc, pattern đã preprocess vào Qdrant
questions_for_embedding = [vi_preprocess(p['pattern']) for p in patterns_list]
pattern_embeddings = semantic_model.encode(questions_for_embedding, convert_to_numpy=True)

points = [
    models.PointStruct(
        id=i,
        vector=pattern_embeddings[i].tolist(),
        payload={
            "pattern": patterns_list[i]['pattern'],
            "pattern_processed": questions_for_embedding[i],
            "answer": patterns_list[i]['answer'],
        }
    )
    for i in range(len(patterns_list))
]
BATCH_SIZE = 500
for i in range(0, len(points), BATCH_SIZE):
    batch = points[i:i+BATCH_SIZE]
    client.upsert(collection_name=collection_name, points=batch)
    print(f"Upserted points {i} to {i+len(batch)-1}")
print(f"Đã tải {len(points)} patterns vào Qdrant thành công với batch upsert!")

print(f"Đã tải {len(patterns_list)} patterns vào Qdrant thành công!")

# ====== Load patterns từ Qdrant (dùng cho fuzzy/keyword) ======
def load_patterns_list_from_qdrant(client, collection_name):
    scroll = client.scroll(collection_name=collection_name, with_payload=True, limit=10000)
    patterns = []
    for point in scroll[0]:
        payload = point.payload
        patterns.append({
            "pattern": payload["pattern"],
            "pattern_processed": payload["pattern_processed"],
            "answer": payload["answer"]
        })
    return patterns

patterns_list = load_patterns_list_from_qdrant(client, collection_name)

# ====== Hàm kiểm tra meaningful ======
def is_meaningful(text):
    text = text.strip()
    if re.fullmatch(r'[^a-zA-Zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễ'
                    r'ìíịỉĩòóọỏõôồốộổỗơờớợởỡ'
                    r'ùúụủũưừứựửữỳýỵỷỹđ\s]+', text):
        return False
    if text.isdigit():
        return False
    if len(set(text)) == 1:
        return False
    return len(re.findall(r'[a-zA-Z àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễ'
                          r'ìíịỉĩòóọỏõôồốộổỗơờớợởỡ'
                          r'ùúụủũưừứựửữỳýỵỷỹđ]', text)) >= 3

# ====== Fallback response ======
def fallback_response(patterns_list):
    for p in patterns_list:
        if p['pattern'] == '(.*)':
            return p['answer']
    return "Xin lỗi, tôi chưa hiểu ý bạn. Bạn có thể diễn đạt lại không?"

# ====== Hybrid matching giữ nguyên logic ======
from rapidfuzz import fuzz

def hybrid_matching(user_input, patterns_list, model, top_n=10, semantic_threshold=0.7):
    if not is_meaningful(user_input):
        return fallback_response(patterns_list)
    user_input_p = vi_preprocess(user_input)
    user_words = set(user_input_p.split())
    # Fuzzy + keyword
    candidates = []
    for p in patterns_list:
        pattern_p = p['pattern_processed']
        pattern_words = set(pattern_p.split())
        f_score = fuzz.token_set_ratio(user_input_p, pattern_p)
        k_score = len(user_words & pattern_words) / len(pattern_words) if pattern_words else 0
        candidates.append((f_score + k_score, p, pattern_p))
    candidates.sort(reverse=True, key=lambda x: x[0])
    top_candidates = candidates[:top_n]
    if not top_candidates:
        return fallback_response(patterns_list)
    # Semantic matching trên top N ứng viên
    input_emb = model.encode([user_input_p], convert_to_tensor=True)
    candidate_texts = [c[2] for c in top_candidates]
    candidate_embeddings = model.encode(candidate_texts, convert_to_tensor=True)
    scores = util.pytorch_cos_sim(input_emb, candidate_embeddings)[0].cpu().numpy()
    best_idx = scores.argmax()
    best_score = scores[best_idx]
    if best_score >= semantic_threshold:
        return top_candidates[best_idx][1]['answer']
    return fallback_response(patterns_list)

# ====== FastAPI API ======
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

@app.post("/")
async def chatbot_api(request: QueryRequest):
    user_input = request.chatInput
    response = hybrid_matching(user_input, patterns_list, semantic_model)
    return {"output": response}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)

# uvicorn main:app --host 0.0.0.0 --port 8000