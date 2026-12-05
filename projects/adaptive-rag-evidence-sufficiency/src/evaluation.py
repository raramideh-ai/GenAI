import re
import string
from collections import Counter
from .data import hop_keys


def normalize_answer(value):
    s = str(value or '').lower()
    s = ''.join(ch for ch in s if ch not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', s).split())


def token_f1(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if not common:
        return 0.0
    return 2 * common / (len(p) + len(g))


def accepted_answers(example):
    answers = [example['final_answer']]
    keys = hop_keys(example)
    if keys:
        answers.extend(example[keys[-1]].get('optional_answers', []) or [])
    answers = [a for a in answers if a is not None]
    return answers


def score_prediction(pred, example):
    answers = accepted_answers(example)
    return {'em': max(float(normalize_answer(pred) == normalize_answer(a)) for a in answers),
            'f1': max(token_f1(pred, a) for a in answers)}
