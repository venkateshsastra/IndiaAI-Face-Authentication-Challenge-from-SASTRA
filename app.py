from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1, MTCNN
import faiss
import torch.nn.functional as F

app = Flask(__name__)
CORS(app)

# -----------------------------
# Load FaceNet model and MTCNN
# -----------------------------
model = InceptionResnetV1(pretrained='vggface2').eval()
mtcnn = MTCNN(image_size=160, margin=0)

# -----------------------------
# Load embeddings and labels
# -----------------------------
embeddings = np.load('embeddings.npy')
labels = np.load('labels.npy')

# L2-normalize embeddings
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

# -----------------------------
# Create FAISS index for cosine similarity
# -----------------------------
embedding_dim = embeddings.shape[1]
index = faiss.IndexFlatIP(embedding_dim)  # Inner product = cosine similarity
index.add(embeddings)

# -----------------------------
# Routes
# -----------------------------
@app.route('/', methods=['GET'])
def home():
    return "Face Authentication API is running!"

@app.route('/verify', methods=['POST'])
def verify_face():
    global labels

    if 'image' not in request.files:
        return jsonify({"status": "error", "message": "No image uploaded"})

    file = request.files['image']
    img = Image.open(file).convert('RGB')

    # Detect and crop face
    face_cropped = mtcnn(img)
    if face_cropped is None:
        return jsonify({"status": "error", "message": "No face detected"})

    img_tensor = face_cropped.unsqueeze(0)

    # Generate normalized embedding
    with torch.no_grad():
        emb = model(img_tensor)
        emb = F.normalize(emb, p=2, dim=1).numpy()

    # Search in FAISS index
    D, I = index.search(emb, k=1)
    similarity = D[0][0]

    threshold = 0.8  # Cosine similarity threshold
    if similarity > threshold:
        return jsonify({"status": "duplicate", "existing_id": int(labels[I[0][0]]), "similarity": float(similarity)})
    else:
        new_id = len(labels) + 1
        index.add(emb)
        labels = np.append(labels, new_id)
        return jsonify({"status": "unique", "new_id": int(new_id), "similarity": float(similarity)})

# -----------------------------
# Run Flask
# -----------------------------
if __name__ == '__main__':
    app.run(port=5000, debug=True)
