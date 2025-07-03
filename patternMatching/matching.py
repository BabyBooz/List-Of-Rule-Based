from input.preprocessing import  preprocess
import re
from rapidfuzz import fuzz

def matchExact(user_input, patterns_list):
    user_input_p = preprocess(user_input)
    for p in patterns_list:
        if p['pattern'] == '(.*)':
            continue
        if user_input_p == p['pattern']:
            return p['answer']
    return None

def matchRegex(user_input, patterns_list):
    user_input_p = preprocess(user_input)
    for p in patterns_list:
        if p['pattern'] == '(.*)':
            continue
        try:
            if re.fullmatch(p['pattern'], user_input_p):
                return p['answer']
        except re.error:
            continue
    return None

def matchFuzzy(user_input, patterns_list, threshold=80):
    user_input_p = preprocess(user_input)
    best_score = 0
    best_answer = None
    for p in patterns_list:
        if p['pattern'] == '(.*)':
            continue
        score = fuzz.token_set_ratio(user_input_p, preprocess(p['pattern']))
        if score > best_score:
            best_score = score
            best_answer = p['answer']
    return best_answer if best_score >= threshold else None

def matchKeywordPro(user_input, patterns_list, threshold=0.5):
    user_input_p = preprocess(user_input)
    user_words = set(user_input_p.split())
    best_score = 0
    best_answer = None
    for p in patterns_list:
        pattern_words = set(preprocess(p['pattern']).split())
        if not pattern_words:
            continue
        match_count = len(user_words & pattern_words)
        prob = match_count / len(pattern_words)
        if prob > best_score:
            best_score = prob
            best_answer = p['answer']
    return best_answer if best_score >= threshold else None