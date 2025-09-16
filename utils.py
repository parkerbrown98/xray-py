import numpy as np
from numpy.linalg import norm

def cosine_similarity(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))

def recognize_face(face_embedding, celebrity_db, threshold=0.4):
    best_match = None
    best_score = -1
    for name, emb in celebrity_db.items():
        score = cosine_similarity(face_embedding, emb)
        if score > best_score:
            best_score = score
            best_match = name
    return best_match if best_score > threshold else None