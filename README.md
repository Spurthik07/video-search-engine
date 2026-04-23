#  Intelligent Video Search Engine  
A lightweight AI system that enables semantic search over videos using natural language queries, returning relevant frames in sub-second time.

## Overview

This project builds a simple but effective system that lets users search through video content using natural language queries. Instead of manually scrubbing through footage, you can type something like "person walking" or "person after 10 sec" and get back the most relevant frames with timestamps.

The goal was to combine computer vision and language understanding to make video retrieval faster and more intuitive.

## How It Works

The system follows a straightforward pipeline:

**1. Video → Frames**
The input video is sampled at 1 frame per second. This reduces computation while still capturing meaningful content throughout the video.

**2. Frames → Embeddings**
Each sampled frame is passed through CLIP to generate a semantic vector embedding. CLIP understands visual content in a way that aligns with natural language, making it ideal for this task.

**3. Indexing**
All frame embeddings are stored in a FAISS index, which enables fast similarity search at query time.

**4. Query Processing**
The user's natural language query is encoded into the same embedding space using CLIP's text encoder. FAISS then retrieves the most semantically similar frames.

**5. Results**
Each result includes a timestamp, a relevance score, and a frame preview.

## Tech Stack

- Python
- OpenCV — frame extraction
- CLIP — image and text embeddings
- FAISS — vector similarity search
- Streamlit — user interface

## Setup & Installation

```bash
git clone https://github.com/Spurthik07/video-search-engine.git
cd video-search-engine

python -m venv venv
venv\Scripts\activate        

pip install -r requirements.txt
```

## How to Run

**Step 1 — Add your video**

Place your video at:
data/sample.mp4

**Step 2 — Build the index (run once)**
```bash
python index.py
```

**Step 3 — Launch the app**
```bash
python -m streamlit run app.py
```

Open your browser at `http://localhost:8501`

## Supported Query Types

**Object queries** — "person", "bag", "door"

**Scene queries** — "corridor", "office"

**Action queries** — "person walking", "person standing"

**Temporal queries** — "person after 10 sec", "person before 20 sec", "person between 5 and 15 sec"

**Open-ended queries** — "empty corridor", "anything unusual"

## Performance & Benchmarks

**Indexing**
- Sampling rate: 1 FPS
- Total frames indexed: ~38
- Indexing time: ~12 seconds
- Throughput: ~3 frames/sec

**Query latency**
- First query: ~800–900 ms (model warm-up)
- Subsequent queries: ~250–500 ms

Sub-second retrieval is achieved after the initial warm-up.

## Design Decisions

**Why CLIP?**
CLIP supports joint image-text embeddings, which means both frames and text queries live in the same vector space. This makes semantic search possible without any task-specific training.

**Why FAISS?**
FAISS provides fast approximate nearest-neighbour search and scales well as the number of indexed frames grows. It runs entirely in-process with no infrastructure overhead. For this project size, exact search (IndexFlatL2) is sufficient and extremely fast.

**Why 1 FPS sampling?**
It strikes a reasonable balance between coverage and computation. At 1 FPS, a 1-minute video produces ~60 frames — enough to capture distinct moments without indexing redundant near-identical frames.

## Temporal Filtering

The system supports time-based constraints extracted from the query:

- 'after X seconds' — only search frames past a given point
- 'before X seconds' — only search frames up to a given point
- 'between X and Y seconds' — restrict search to a time window

**Limitation:** This is frame-index-based, not sequence-aware. The system has no understanding of motion or what changes between frames.

## Logging & Output

- Query results saved to `results.json` (timestamp, score, frame path, query string)
- Logs written to `logs.txt` with timestamps for each query and indexing event

## Known Limitations

- No motion or temporal sequence understanding — each frame is treated independently
- Complex multi-concept queries can underperform
- No re-ranking step after initial retrieval
- Only tested on short clips (~30–60 seconds)

## Future Improvements

Given more time, the areas I would address first:

- Video-level embeddings for genuine temporal understanding
- A re-ranking step using a more powerful model on top-K candidates
- Query decomposition for compound queries ("person carrying a bag near the entrance")
- Larger-scale indexing with FAISS IVF or HNSW for bigger archives
- Evaluation metrics (Precision@K, MRR) to measure retrieval quality objectively

## Scalability

For larger video archives the main bottlenecks would be the flat FAISS index (linear scan) and the single-process indexing pipeline. The natural next steps would be switching to FAISS IVFFlat or HNSW for approximate search, batching frame extraction and embedding across multiple workers, and adding GPU acceleration for the CLIP inference step.

## Demo Video
A short demo showing indexing and query results using the Streamlit UI.

[Watch Demo Video](https://drive.google.com/file/d/1eAQAeaIY0FREr-80Pmaf6bJMSPGLKodE/view?usp=drivesdk)

## Author

Spurthi K