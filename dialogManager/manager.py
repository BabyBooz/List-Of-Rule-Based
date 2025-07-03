from input.preprocessing import is_meaningful
from knowledgeBase.loader import patterns_list
from responseRepository.response import get_fallback_response
from patternMatching import matching

def get_chatbot_response(user_input: str) -> str:
    if not is_meaningful(user_input):
        return get_fallback_response(patterns_list)

    for matcher in [matching.matchExact, matching.matchRegex, matching.matchFuzzy, matching.matchKeywordPro]:
        answer = matcher(user_input, patterns_list)
        if answer:
            return answer

    return get_fallback_response(patterns_list)