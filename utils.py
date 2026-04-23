import cv2
import os
from PIL import Image
import torch
import clip
import streamlit as st

device = "cuda" if torch.cuda.is_available() else "cpu"

@st.cache_resource
def load_model():
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()
    return model, preprocess

model, preprocess = load_model()

def extract_frames(video_path, output_folder, frame_rate=1):
    os.makedirs(output_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps == 0:
        fps = 25

    interval = int(fps * frame_rate)
    count = 0
    frame_id = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if count % interval == 0:
            frame_path = f"{output_folder}/frame_{frame_id}.jpg"
            cv2.imwrite(frame_path, frame)
            frame_id += 1

        count += 1

    cap.release()
    print(f"Extracted {frame_id} frames")

def get_image_embedding(image_path):
    image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        embedding = model.encode_image(image)

    embedding = embedding / embedding.norm(dim=-1, keepdim=True)

    return embedding.cpu().numpy()

def get_text_embedding(text):
    text_tokens = clip.tokenize([text]).to(device)

    with torch.no_grad():
        embedding = model.encode_text(text_tokens)

    embedding = embedding / embedding.norm(dim=-1, keepdim=True)

    return embedding.cpu().numpy()