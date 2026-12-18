"""haggle Week 2 test ship: flags every second of every timelapse (scores about 0.09).
It also checks the box has what the Ship tab promises: frames, embeddings and CLIP weights that load offline."""

import csv

import numpy as np
import open_clip
import torch
from PIL import Image

videos = list(csv.DictReader(open("test/videos.csv")))
embeddings = np.load("test/embeddings.npz")
np.load("train/embeddings.npz")

model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
first = next(v for v in videos if int(v["frames"]) > 0)
with torch.no_grad():
    vector = model.encode_image(preprocess(Image.open(f"test/frames/{first['id']}/000000.jpg")).unsqueeze(0))[0]
vector = vector / vector.norm()
given = torch.from_numpy(embeddings[first["id"]][0].astype("float32"))
print(f"frame 0 vs its given embedding: cosine {float(vector @ given):.4f}")

with open("predictions.csv", "w", newline="") as file:
    out = csv.writer(file)
    out.writerow(["id", "start", "end"])
    for video in videos:
        out.writerow([video["id"], 0, video["duration"]])
