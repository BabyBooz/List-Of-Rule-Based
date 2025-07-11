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

# ==== Tiền xử lý tiếng Việt nâng cao ====
def vi_preprocess(text):
    text = text.lower().strip()
    # Xử lý các từ viết tắt và từ đồng nghĩa
    text = re.sub(r'\bk\b', 'không', text)
    text = re.sub(r'\bko\b', 'không', text)
    text = re.sub(r'\bkh\b', 'không', text)
    text = re.sub(r'\bđc\b', 'được', text)
    text = re.sub(r'\bdc\b', 'được', text)
    text = re.sub(r'\bj\b', 'gì', text)
    text = re.sub(r'\bz\b', 'vậy', text)
    text = re.sub(r'\bthks\b', 'cảm ơn', text)
    text = re.sub(r'\btks\b', 'cảm ơn', text)
    text = re.sub(r'\bxin chào\b', 'chào', text)
    text = re.sub(r'\bhello\b', 'chào', text)
    text = re.sub(r'\bhi\b', 'chào', text)

    # Xử lý dấu câu và ký tự đặc biệt
    text = re.sub(r"[-./,;:!?()\[\]{}'\"\\|@#$%^&*+=~`<>]", " ", text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)

    # Tokenize tiếng Việt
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

# ==== Tìm kiếm bằng Fuzzy + Semantic với Qdrant cải tiến ====
def hybrid_matching_qdrant(user_input, client, collection_name, model, fuzzy_threshold=60, semantic_threshold=0.6, top_k=10):
    user_input_processed = vi_preprocess(user_input)

    # Tìm kiếm semantic với Qdrant (tăng top_k để có nhiều lựa chọn hơn)
    user_embedding = model.encode([user_input_processed])
    semantic_results = client.search(
        collection_name=collection_name,
        query_vector=user_embedding[0].tolist(),
        limit=top_k
    )

    # Fuzzy matching với nhiều thuật toán
    fuzzy_results = []
    for result in semantic_results:
        pattern_processed = result.payload['pattern_processed']

        # Sử dụng nhiều thuật toán fuzzy matching
        ratio_score = fuzz.ratio(user_input_processed, pattern_processed)
        partial_ratio_score = fuzz.partial_ratio(user_input_processed, pattern_processed)
        token_sort_ratio = fuzz.token_sort_ratio(user_input_processed, pattern_processed)
        token_set_ratio = fuzz.token_set_ratio(user_input_processed, pattern_processed)

        # Tính điểm fuzzy trung bình từ các thuật toán
        avg_fuzzy_score = (ratio_score + partial_ratio_score + token_sort_ratio + token_set_ratio) / 4

        # Giảm ngưỡng fuzzy để có nhiều kết quả hơn
        if avg_fuzzy_score >= fuzzy_threshold:
            semantic_score = result.score * 100

            # Tính hybrid score với trọng số điều chỉnh
            # Ưu tiên semantic hơn nếu điểm semantic cao
            if semantic_score > 80:
                hybrid_score = semantic_score * 0.7 + avg_fuzzy_score * 0.3
            else:
                hybrid_score = semantic_score * 0.5 + avg_fuzzy_score * 0.5

            fuzzy_results.append({
                'pattern': result.payload['pattern'],
                'answer': result.payload['answer'],
                'score_fuzzy': avg_fuzzy_score,
                'score_semantic': semantic_score,
                'hybrid_score': hybrid_score
            })

    # Nếu không có kết quả fuzzy, giảm ngưỡng semantic
    if not fuzzy_results:
        for result in semantic_results:
            if result.score >= semantic_threshold:
                semantic_score = result.score * 100
                fuzzy_results.append({
                    'pattern': result.payload['pattern'],
                    'answer': result.payload['answer'],
                    'score_fuzzy': 0,
                    'score_semantic': semantic_score,
                    'hybrid_score': semantic_score
                })

    # Nếu vẫn không có kết quả, lấy kết quả tốt nhất
    if not fuzzy_results and semantic_results:
        best_result = semantic_results[0]
        return best_result.payload['answer']

    if not fuzzy_results:
        return "Xin lỗi, tôi không hiểu câu hỏi của bạn. Bạn có thể diễn đạt lại được không?"

    # Sắp xếp theo hybrid score
    fuzzy_results.sort(key=lambda x: x["hybrid_score"], reverse=True)

    # Trả về kết quả tốt nhất
    return fuzzy_results[0]["answer"]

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
