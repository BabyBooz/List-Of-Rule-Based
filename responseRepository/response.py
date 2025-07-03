def get_fallback_response(patterns_list):
    for p in patterns_list:
        if p['pattern'] == '(.*)':
            return p['answer']
    return "🤖Xin lỗi, tôi chưa hiểu ý bạn. Bạn có thể diễn đạt lại không?"


def format_response(text):
    # Nếu cần định dạng thêm như thêm icon, xuống dòng,...
    return text
