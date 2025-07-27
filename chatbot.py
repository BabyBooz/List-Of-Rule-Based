import pandas as pd
import re
from pyvi import ViTokenizer
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import spacy
from spacy.matcher import PhraseMatcher
import uvicorn

# ==== Tiền xử lý tiếng Việt ====
def vi_preprocess(text):
    text = str(text).lower().strip()
    text = re.sub(r"[-./,;:!?()\[\]{}'\"\\|@#$%^&*+=~`<>]", " ", text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = ViTokenizer.tokenize(text)
    return text.strip()

# ==== Đọc dữ liệu ====
df = pd.read_excel("data/data_test.xlsx")
df = df.dropna(subset=['question', 'answer'])
df['pattern'] = df['question'].astype(str)
df['pattern_processed'] = df['pattern'].apply(vi_preprocess)
patterns_list = df[['pattern', 'pattern_processed', 'answer']].to_dict(orient='records')
pattern_texts = [p['pattern_processed'] for p in patterns_list]

# ==== TF-IDF Matcher ====
class TfidfMatcher:
    def __init__(self, patterns):
        self.vectorizer = TfidfVectorizer()
        self.patterns = patterns
        self.tfidf_matrix = self.vectorizer.fit_transform(patterns)

    def match(self, user_input, top_k=3):
        user_vec = self.vectorizer.transform([user_input])
        similarities = cosine_similarity(user_vec, self.tfidf_matrix).flatten()
        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = []
        for idx in top_indices:
            results.append({
                'pattern_processed': self.patterns[idx],
                'score_tfidf': similarities[idx]
            })
        return results

tfidf_matcher = TfidfMatcher(pattern_texts)

# ==== Wildcard Matching ====
def wildcard_match(user_input: str, pattern: str) -> bool:
    regex_pattern = re.escape(pattern)
    regex_pattern = regex_pattern.replace(r'\*', '.*').replace(r'\?', '.')
    regex_pattern = '^' + regex_pattern + '$'
    return re.match(regex_pattern, user_input) is not None

# ==== Keyword Overlap ====
def keyword_overlap_score(user_input: str, pattern_processed: str) -> float:
    user_words = set(user_input.split())
    pattern_words = set(pattern_processed.split())
    if not pattern_words:
        return 0.0
    overlap = user_words & pattern_words
    score = len(overlap) / len(pattern_words)
    return score

# ==== spaCy PhraseMatcher ====
nlp = spacy.blank("en")
matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
spacy_patterns = [nlp(text) for text in pattern_texts]
matcher.add("PATTERNS", spacy_patterns)

def spacy_phrase_match(user_input):
    doc = nlp(user_input)
    matches = matcher(doc)
    matched_phrases = [doc[start:end].text for _, start, end in matches]
    return matched_phrases

# ==== Hybrid Matching Pipeline ====
def hybrid_matching(user_input, patterns_list, tfidf_matcher,
                   tfidf_threshold=0.4,
                   keyword_overlap_threshold=0.5,
                   spacy_min_match_length=3):
    user_input_p = vi_preprocess(user_input)

    # Kiểm tra độ dài input tối thiểu
    if len(user_input_p.strip()) < 2:
        return "Xin lỗi, tôi chưa hiểu ý bạn. Bạn có thể diễn đạt lại không?"

    # 1. Wildcard Matching (trên pattern gốc, có thể chứa * ?)
    for p in patterns_list:
        if "*" in p['pattern'] or "?" in p['pattern']:
            if wildcard_match(user_input, p['pattern']):
                return p['answer']

    # 2. spaCy PhraseMatcher (trên pattern_processed) - thêm threshold độ dài
    matches = spacy_phrase_match(user_input_p)
    if matches:
        for m in matches:
            # Chỉ chấp nhận match nếu độ dài đủ lớn
            if len(m.strip()) >= spacy_min_match_length:
                for p in patterns_list:
                    if m.lower() == p['pattern_processed']:
                        return p['answer']

    # 3. TF-IDF + Cosine Similarity - tăng threshold
    tfidf_results = tfidf_matcher.match(user_input_p)
    if tfidf_results and tfidf_results[0]['score_tfidf'] > tfidf_threshold:
        for p in patterns_list:
            if tfidf_results[0]['pattern_processed'] == p['pattern_processed']:
                return p['answer']

    # 4. Keyword Overlap - tăng threshold
    best_score = 0
    best_answer = None
    for p in patterns_list:
        score = keyword_overlap_score(user_input_p, p['pattern_processed'])
        if score > best_score:
            best_score = score
            best_answer = p['answer']

    # Chỉ trả về nếu score vượt threshold và có ít nhất 2 từ khớp
    if best_score > keyword_overlap_threshold:
        user_words = set(user_input_p.split())
        for p in patterns_list:
            if keyword_overlap_score(user_input_p, p['pattern_processed']) == best_score:
                pattern_words = set(p['pattern_processed'].split())
                overlap = user_words & pattern_words
                if len(overlap) >= 2:  # Ít nhất 2 từ khớp
                    return best_answer

    return "Xin lỗi, tôi chưa hiểu ý bạn. Bạn có thể diễn đạt lại không?"

# ==== FastAPI ====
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
    response = hybrid_matching(user_input, patterns_list, tfidf_matcher)
    return {"output": response}

if __name__ == "__main__":
    uvicorn.run("chatbot:app", host="0.0.0.0", port=8000, reload=False)
