import os
import numpy as np
import cv2
import scipy.io as sio
import torch
import onnxruntime as ort
from insightface.app import FaceAnalysis

print(ort.get_device())
print(torch.cuda.is_available())

meta = sio.loadmat("data/imdb.mat")
full_paths = meta["imdb"][0][0]["full_path"][0]   # array of strings (image paths)
names = meta["imdb"][0][0]["name"][0]             # array of names
face_scores = meta["imdb"][0][0]["face_score"][0] # face detection scores

dataset_dir = "data"
celebs = {}

for i, path in enumerate(full_paths):
    name = names[i][0] if len(names[i]) > 0 else None
    score = face_scores[i]
    if name is None or score < 0:  # skip unlabeled or bad faces
        continue
    
    img_path = os.path.join(dataset_dir, path[0])  # relative path
    if not os.path.exists(img_path):
        continue
    
    celebs.setdefault(name, []).append(img_path)

app = FaceAnalysis(name="buffalo_l", providers=['CUDAExecutionProvider'])
app.prepare(ctx_id=0, det_size=(640, 640))

celebrity_db = {}

for name, img_paths in celebs.items():
    print(f"Processing {name} with {len(img_paths)} images")
    embeddings = []
    for img_path in img_paths[:10]:  # limit for speed, or use all
        img = cv2.imread(img_path)
        if img is None:
            continue
        faces = app.get(img)
        if not faces:
            continue
        # take largest face
        face = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
        embeddings.append(face.normed_embedding)
    if embeddings:
        celebrity_db[name] = np.mean(embeddings, axis=0)

np.save("celebrity_embeddings.npy", celebrity_db)