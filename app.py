from fastapi import FastAPI
from pydantic import BaseModel

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

from src.preprocess import clean_text
from src.explain import get_top_matching_keywords

app = FastAPI(title="AI CV–Job Matcher")

class MatchRequest(BaseModel):
    cv_text: str
    job_description: str

# Load models ONCE
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
tfidf_vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

@app.post("/match")
def match_cv(request: MatchRequest):

    cv_clean = clean_text(request.cv_text)
    jd_clean = clean_text(request.job_description)

    tfidf_matrix = tfidf_vectorizer.fit_transform([cv_clean, jd_clean])
    cv_vec, jd_vec = tfidf_matrix[0:1], tfidf_matrix[1:2]

    tfidf_score = cosine_similarity(cv_vec, jd_vec)[0][0]
    keywords = get_top_matching_keywords(tfidf_vectorizer, cv_vec, jd_vec)

    embeddings = embedding_model.encode([cv_clean, jd_clean])
    cv_emb, jd_emb = embeddings[0:1], embeddings[1:2]
    semantic_score = cosine_similarity(cv_emb, jd_emb)[0][0]

    final_score = 0.7 * semantic_score + 0.3 * tfidf_score

    return {
        "final_match_score": round(final_score * 100, 2),
        "semantic_score": round(semantic_score * 100, 2),
        "tfidf_score": round(tfidf_score * 100, 2),
        "top_matching_keywords": keywords
    }