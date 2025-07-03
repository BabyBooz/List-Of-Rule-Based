import pandas as pd
import re
from sentence_transformers import SentenceTransformer, util
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pyvi import ViTokenizer
import uvicorn
from rapidfuzz import fuzz
import numpy as np

# ==== Load model ====
model = SentenceTransformer("VoVanPhuc/sup-SimCSE-VietNamese-phobert-base")


# ==== Tiền xử lý tiếng Việt ====
def vi_preprocess(text):
    text = text.lower().strip()
    text = re.sub(r"[-./,;:!?()\[\]{}'\"\\|@#$%^&*+=~`<>]", " ", text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = ViTokenizer.tokenize(text)
    return text.strip()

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
    return len(re.findall(r'[a-zA-Zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễ'
                          r'ìíịỉĩòóọỏõôồốộổỗơờớợởỡ'
                          r'ùúụủũưừứựữỳýỵỷỹđ]', text)) >= 3

def fallback_response():
    for p in patterns_list:
        if p['pattern'] == '(.*)':
            return p['answer']
    return "Xin lỗi, tôi chưa hiểu ý bạn. Bạn có thể diễn đạt lại không?"


df = pd.read_excel("data/data_test.xlsx").dropna(subset=['question', 'answer'])

patterns_list = []
for _, row in df.iterrows():
    question = str(row['question']).strip()
    if question:
        processed = vi_preprocess(question)
        emb = model.encode(processed)
        patterns_list.append({
            "pattern": question,
            "pattern_processed": processed,
            "embedding": emb,
            "answer": row["answer"]
        })


def get_topk_fuzzy_keyword(user_input_p, user_words, k=10):
    fuzzy_candidates = []
    for p in patterns_list:
        pattern_p = p["pattern_processed"]
        pattern_words = set(pattern_p.split())
        f_score = fuzz.token_set_ratio(user_input_p, pattern_p) / 100
        k_score = len(user_words & pattern_words) / len(pattern_words) if pattern_words else 0
        score = (f_score + k_score) / 2
        fuzzy_candidates.append((score, p))
    fuzzy_candidates.sort(key=lambda x: x[0], reverse=True)
    return fuzzy_candidates[:k]

def get_topk_semantic(user_input_p, k=10):
    input_emb = model.encode(user_input_p, convert_to_tensor=True)
    pattern_embs = [p["embedding"] for p in patterns_list]
    sims = util.pytorch_cos_sim(input_emb, np.stack(pattern_embs))[0].cpu().numpy()
    top_indices = np.argsort(sims)[::-1][:k]
    return [(sims[i], patterns_list[i]) for i in top_indices]

def hybrid_matching(user_input, top_k=10, alpha=0.5):
    if not is_meaningful(user_input):
        return fallback_response()

    user_input_p = vi_preprocess(user_input)
    user_words = set(user_input_p.split())

    # Top K fuzzy + keyword
    fuzzy_candidates = get_topk_fuzzy_keyword(user_input_p, user_words, k=top_k)
    fuzzy_dict = {id(p): (score, p) for score, p in fuzzy_candidates}

    # Top K semantic
    semantic_candidates = get_topk_semantic(user_input_p, k=top_k)
    semantic_dict = {id(p): (score, p) for score, p in semantic_candidates}

    # Gộp results (theo id object)
    all_ids = set(fuzzy_dict.keys()) | set(semantic_dict.keys())
    combined = []
    for pid in all_ids:
        fuzzy_score = fuzzy_dict[pid][0] if pid in fuzzy_dict else 0
        semantic_score = semantic_dict[pid][0] if pid in semantic_dict else 0
        # Chuẩn hóa điểm về [0,1] (ở đây fuzzy đã [0,1], semantic có thể nhỏ hơn 0, nên chuẩn hóa)
        semantic_score_norm = (semantic_score + 1) / 2  # Cosine similarity [-1,1] => [0,1]
        hybrid_score = alpha * fuzzy_score + (1 - alpha) * semantic_score_norm
        pattern = fuzzy_dict[pid][1] if pid in fuzzy_dict else semantic_dict[pid][1]
        combined.append({
            "pattern": pattern["pattern"],
            "answer": pattern["answer"],
            "hybrid_score": hybrid_score,
            "fuzzy_score": fuzzy_score,
            "semantic_score": semantic_score_norm
        })

    combined.sort(key=lambda x: x["hybrid_score"], reverse=True)
    if not combined or combined[0]["hybrid_score"] < 0.5:
        return fallback_response()
    return combined[0]["answer"]


# ==== Khởi tạo FastAPI ====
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
    response = hybrid_matching(user_input)
    return {"output": response}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)

# uvicorn main:app --host 0.0.0.0 --port 8000