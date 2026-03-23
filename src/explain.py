import numpy as np

def get_top_matching_keywords(vectorizer, cv_vec, jd_vec, top_n=10):
    feature_names = vectorizer.get_feature_names_out()
    cv_arr = cv_vec.toarray()[0]
    jd_arr = jd_vec.toarray()[0]

    overlap = cv_arr * jd_arr
    top_indices = np.argsort(overlap)[::-1][:top_n]

    return [feature_names[i] for i in top_indices if overlap[i] > 0]