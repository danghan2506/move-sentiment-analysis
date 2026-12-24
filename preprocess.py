import re
from functools import lru_cache
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

nltk.download('stopwords', quiet=True)

_KEEP = {'no', 'nor', 'not'}                       # giữ lại các từ phủ định
_STOP = set(stopwords.words('english')) - _KEEP
_STEM = lru_cache(maxsize=None)(PorterStemmer().stem)

_CONTRACTIONS = [(r"won't", "will not"), (r"can't", "can not"), (r"cannot", "can not"),
                 (r"n't", " not"), (r"'re", " are"), (r"'ve", " have"),
                 (r"'ll", " will"), (r"'d", " would"), (r"'m", " am")]

def clean_text(text):
    text = re.sub(r'<[^>]+>', ' ', text)            # bỏ thẻ HTML như <br />
    text = re.sub(r'\[[^\]]*\]', ' ', text)         # bỏ nội dung trong ngoặc vuông
    text = text.lower().replace('\u2019', "'")
    for pat, rep in _CONTRACTIONS:
        text = re.sub(pat, rep, text)
    return re.sub(r'[^a-z0-9\s]', ' ', text)        # thay ký tự đặc biệt bằng khoảng trắng

def preprocess_text(text):
    tokens = clean_text(text).split()
    tokens = [t for t in tokens if t not in _STOP and (len(t) > 1 or t.isdigit())]
    return ' '.join(_STEM(t) for t in tokens)
