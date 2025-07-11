import os
import django
from django.conf import settings
from django.core.management import execute_from_command_line
from django.http import JsonResponse
from django.urls import path
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
import json
import pandas as pd
import re
from sentence_transformers import SentenceTransformer
from pyvi import ViTokenizer
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from rapidfuzz import fuzz
import numpy as np

# Cấu hình Django
if not settings.configured:
    settings.configure(
        DEBUG=True,
        SECRET_KEY='django-simple-chatbot-key',
        ALLOWED_HOSTS=['*'],
        INSTALLED_APPS=[
            'django.contrib.contenttypes',
            'django.contrib.auth',
        ],
        MIDDLEWARE=[
            'django.middleware.security.SecurityMiddleware',
            'django.middleware.common.CommonMiddleware',
        ],
        ROOT_URLCONF=__name__,
        USE_TZ=True,
    )
    django.setup()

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

    # Kiểm tra collection đã tồn tại chưa
    if client.collection_exists(collection_name):
        print(f"Collection '{collection_name}' đã tồn tại, bỏ qua việc upload dữ liệu.")
        return client

    print("Đang đọc dữ liệu từ Excel...")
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

    print(f"Tổng số patterns: {len(patterns_list)}")

    # Tạo embedding
    print("Đang tạo embeddings...")
    questions_for_embedding = [p['pattern_processed'] for p in patterns_list]
    embeddings = model.encode(questions_for_embedding)

    # Tạo collection
    print("Đang tạo collection...")
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=embeddings.shape[1],
            distance=Distance.COSINE
        )
    )

    # Chia nhỏ dữ liệu để upload (batch size = 1000)
    batch_size = 1000
    total_batches = (len(patterns_list) + batch_size - 1) // batch_size

    print(f"Đang upload dữ liệu theo {total_batches} batch...")

    for i in range(0, len(patterns_list), batch_size):
        batch_patterns = patterns_list[i:i + batch_size]
        batch_embeddings = embeddings[i:i + batch_size]

        points = []
        for j, pattern_data in enumerate(batch_patterns):
            points.append(PointStruct(
                id=i + j,
                vector=batch_embeddings[j].tolist(),
                payload={
                    'pattern': pattern_data['pattern'],
                    'pattern_processed': pattern_data['pattern_processed'],
                    'answer': pattern_data['answer']
                }
            ))

        client.upsert(collection_name=collection_name, points=points)
        batch_num = (i // batch_size) + 1
        print(f"Hoàn thành batch {batch_num}/{total_batches}")

    print("Upload dữ liệu hoàn tất!")
    return client

# ==== Tìm kiếm bằng Fuzzy + Semantic với Qdrant ====
def hybrid_matching_qdrant(user_input, client, collection_name, model, fuzzy_threshold=70, semantic_threshold=0.7, top_k=5):
    user_input_processed = vi_preprocess(user_input)

    # Tìm kiếm semantic với Qdrant
    user_embedding = model.encode([user_input_processed])
    semantic_results = client.search(
        collection_name=collection_name,
        query_vector=user_embedding[0].tolist(),
        limit=top_k
    )

    # Fuzzy matching
    fuzzy_results = []
    for result in semantic_results:
        pattern_processed = result.payload['pattern_processed']
        fuzzy_score = fuzz.ratio(user_input_processed, pattern_processed)

        if fuzzy_score >= fuzzy_threshold:
            fuzzy_results.append({
                'pattern': result.payload['pattern'],
                'answer': result.payload['answer'],
                'score_fuzzy': fuzzy_score,
                'score_semantic': result.score * 100
            })

    # Nếu không có kết quả fuzzy, lấy semantic
    if not fuzzy_results:
        for result in semantic_results:
            if result.score >= semantic_threshold:
                fuzzy_results.append({
                    'pattern': result.payload['pattern'],
                    'answer': result.payload['answer'],
                    'score_fuzzy': 0,
                    'score_semantic': result.score * 100
                })

    if not fuzzy_results:
        return "Xin lỗi, tôi không hiểu câu hỏi của bạn. Bạn có thể diễn đạt lại được không?"

    # Kết hợp điểm số
    combined = fuzzy_results
    for c in combined:
        c["hybrid_score"] = (c["score_fuzzy"] + c["score_semantic"]) / 2

    combined.sort(key=lambda x: x["hybrid_score"], reverse=True)
    return combined[0]["answer"]

# ==== Khởi tạo model, upload data vào Qdrant (chạy 1 lần khi start) ====
print("Đang khởi tạo model...")
semantic_model = SentenceTransformer("VoVanPhuc/sup-SimCSE-VietNamese-phobert-base")
collection_name = "chatbot_patterns"
client = upload_patterns_to_qdrant(
    excel_path='data/data_test.xlsx',
    collection_name=collection_name,
    model=semantic_model
)
print("Khởi tạo hoàn tất!")

@csrf_exempt
@require_http_methods(["POST"])
def chatbot_api(request):
    try:
        data = json.loads(request.body)
        user_input = data.get('chatInput', '')
        session_id = data.get('sessionId', None)

        if not user_input:
            return JsonResponse({'error': 'chatInput is required'}, status=400)

        response = hybrid_matching_qdrant(user_input, client, collection_name, semantic_model)
        return JsonResponse({"output": response})

    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

# URL patterns
urlpatterns = [
    path('', chatbot_api, name='chatbot_api'),
]

if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        execute_from_command_line(sys.argv)
    else:
        # Chạy development server
        os.environ.setdefault('DJANGO_SETTINGS_MODULE', __name__)
        execute_from_command_line(['manage.py', 'runserver', '0.0.0.0:8000'])
