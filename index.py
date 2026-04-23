import os
import numpy as np
import faiss
import json
import time
from utils import extract_frames, get_image_embedding

VIDEO_PATH = "data/sample.mp4"
FRAME_FOLDER = "frames"
INDEX_FILE = "embeddings/faiss.index"
META_FILE = "embeddings/meta.json"

os.makedirs(FRAME_FOLDER, exist_ok=True)
os.makedirs("embeddings", exist_ok=True)

start_time = time.time()
extract_frames(VIDEO_PATH, FRAME_FOLDER, frame_rate=1)

embeddings = []
metadata = []

frame_files = sorted(os.listdir(FRAME_FOLDER))

for i, file in enumerate(frame_files):
    path = os.path.join(FRAME_FOLDER, file)

    emb = get_image_embedding(path)
    embeddings.append(emb[0])

    metadata.append({
        "frame": file,
        "timestamp": i  
    })

    print(f"Processed {file}")

embeddings = np.array(embeddings).astype("float32")

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

faiss.write_index(index, INDEX_FILE)

with open(META_FILE, "w") as f:
    json.dump(metadata, f)

end_time = time.time()

total_time = end_time - start_time
num_frames = len(frame_files)

print("\nIndexing complete!")
print(f"Total frames: {num_frames}")
print(f"Indexing time: {total_time:.2f} sec")
print(f"Throughput: {num_frames / total_time:.2f} frames/sec")