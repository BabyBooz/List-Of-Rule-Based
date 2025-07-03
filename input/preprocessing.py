import re

def preprocess(text):
    text = text.lower().strip()
    text = re.sub(r"[-./,;:!?()\[\]{}'\"\\|@#$%^&*+=~`<>]", " ", text)
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def is_meaningful(text):
    text = text.strip()
    if re.fullmatch(r'[^a-zA-Z\u00C0-\u1EF9\s]+', text):
        return False
    if text.isdigit():
        return False
    if len(set(text)) == 1:
        return False
    return len(re.findall(r'[a-zA-Z\u00C0-\u1EF9]', text)) >= 3