import pandas as pd
import re
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer, util
from pyvi import ViTokenizer
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

# ==== Đọc dữ liệu patterns từ file Excel ====
file_path = 'data/data_test.xlsx'  # Đây là file FAQ cho chatbot
df = pd.read_excel(file_path)

patterns_list = []
for _, row in df.iterrows():
    patterns = [p.strip() for p in str(row['question']).split('|')]
    for pattern in patterns:
        patterns_list.append({'pattern': pattern, 'answer': row['answer']})

print("Đang tải mô hình semantic...")
semantic_model = SentenceTransformer("VoVanPhuc/sup-SimCSE-VietNamese-phobert-base")
print("Đang tính embedding cho patterns...")

def vi_preprocess(text):
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = ViTokenizer.tokenize(text)
    return text

# Tính embedding cho patterns (word segment trước)
questions_for_embedding = [vi_preprocess(p['pattern']) for p in patterns_list]
pattern_embeddings = semantic_model.encode(questions_for_embedding, convert_to_tensor=True, show_progress_bar=False)
print(f"Đã tải {len(patterns_list)} patterns thành công!")

def hybrid_matching(user_input, patterns_list, model, top_n=10, semantic_threshold=0.7):
    user_input_p = vi_preprocess(user_input)
    user_words = set(user_input_p.split())
    # Lọc top N ứng viên bằng fuzzy + keyword
    candidates = []
    for p in patterns_list:
        pattern_p = vi_preprocess(p['pattern'])
        pattern_words = set(pattern_p.split())
        f_score = fuzz.token_set_ratio(user_input_p, pattern_p)
        k_score = len(user_words & pattern_words) / len(pattern_words) if pattern_words else 0
        candidates.append((f_score + k_score, p, pattern_p))
    candidates.sort(reverse=True, key=lambda x: x[0])
    top_candidates = candidates[:top_n]
    if not top_candidates:
        return None
    # Semantic matching trên top N ứng viên
    input_emb = model.encode([user_input_p], convert_to_tensor=True)
    candidate_texts = [c[2] for c in top_candidates]
    candidate_embeddings = model.encode(candidate_texts, convert_to_tensor=True)
    scores = util.pytorch_cos_sim(input_emb, candidate_embeddings)[0].cpu().numpy()
    best_idx = scores.argmax()
    best_score = scores[best_idx]
    if best_score >= semantic_threshold:
        return top_candidates[best_idx][1]['answer']
    return None

# ==== FastAPI phần ====
app = FastAPI()

class QueryRequest(BaseModel):
    chatInput: str

@app.post("/")
def chatbot_api(request: QueryRequest):
    user_input = request.chatInput
    response = hybrid_matching(user_input, patterns_list, semantic_model)
    if response is None:
        response = "Xin lỗi, tôi chưa hiểu ý bạn."
    return {"output": response}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)

# uvicorn main:app --host 0.0.0.0 --port 8000