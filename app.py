import os
import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
from typing import List, Dict
from numpy.linalg import norm
from insightface.app import FaceAnalysis

# -------------------
# Utility functions
# -------------------

def cosine_similarity(a, b):
    return float(np.dot(a, b) / (norm(a) * norm(b)))

def load_celebrity_db(path="celebrity_embeddings.npy") -> Dict[str, np.ndarray]:
    if not os.path.exists(path):
        raise RuntimeError(f"Celebrity embeddings DB not found at {path}")
    return np.load(path, allow_pickle=True).item()

# -------------------
# Initialize model
# -------------------
app = FastAPI(title="Face Recognition Service")

insight_app = FaceAnalysis(name="buffalo_l")
insight_app.prepare(ctx_id=0, det_size=(640, 640))  # ctx_id=-1 for CPU

celebrity_db = load_celebrity_db()

# -------------------
# Response schema
# -------------------
class FaceMatch(BaseModel):
    bbox: List[int]
    match: str
    score: float

class RecognitionResponse(BaseModel):
    faces: List[FaceMatch]

# -------------------
# Endpoint
# -------------------

@app.post("/recognize", response_model=RecognitionResponse)
async def recognize_faces(file: UploadFile = File(...), threshold: float = 0.4):
    """
    Accepts an uploaded image (frame) and returns recognized celebrities
    for each detected face.
    """
    # Read image from UploadFile
    data = await file.read()
    np_arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    faces = insight_app.get(img)
    results = []

    for face in faces:
        best_match = None
        best_score = -1
        for name, emb in celebrity_db.items():
            score = cosine_similarity(face.normed_embedding, emb)
            if score > best_score:
                best_match = name
                best_score = score

        if best_score > threshold:
            results.append(FaceMatch(
                bbox=[int(v) for v in face.bbox],
                match=str(best_match),
                score=best_score
            ))
        else:
            results.append(FaceMatch(
                bbox=[int(v) for v in face.bbox],
                match="Unknown",
                score=best_score
            ))

    return RecognitionResponse(faces=results)

class BatchRecognitionResponse(BaseModel):
    results: Dict[str, List[FaceMatch]]  # frame_id -> list of matches

@app.post("/recognize_batch", response_model=BatchRecognitionResponse)
async def recognize_batch(
    files: List[UploadFile] = File(...),
    threshold: float = Form(0.4)
):
    """
    Accepts multiple uploaded frames, returns recognition results per frame.
    """
    batch_results = {}

    for file in files:
        data = await file.read()
        np_arr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        faces = insight_app.get(img)
        matches = []

        for face in faces:
            best_match = None
            best_score = -1
            for name, emb in celebrity_db.items():
                score = cosine_similarity(face.normed_embedding, emb)
                if score > best_score:
                    best_match = name
                    best_score = score

            if best_score > threshold:
                matches.append(FaceMatch(
                    bbox=[int(v) for v in face.bbox],
                    match=str(best_match),
                    score=best_score
                ))
            else:
                matches.append(FaceMatch(
                    bbox=[int(v) for v in face.bbox],
                    match="Unknown",
                    score=best_score
                ))

        batch_results[file.filename] = matches

    return BatchRecognitionResponse(results=batch_results)