import os
import pandas as pd

# Đường dẫn tuyệt đối, luôn đúng bất kể chạy từ đâu
file_path = os.path.join(os.path.dirname(__file__), 'data_test.xlsx')
df = pd.read_excel(file_path)

patterns_list = []
for _, row in df.iterrows():
    patterns = [p.strip() for p in str(row['question']).split('|')]
    for pattern in patterns:
        patterns_list.append({
            'pattern': pattern,
            'answer': row['answer'],
            'keywords': row.get('keywords', None)
        })
print("Số patterns:", len(patterns_list))
print("Ví dụ pattern:", patterns_list[0] if patterns_list else "Không có pattern nào")