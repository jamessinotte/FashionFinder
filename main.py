import io
import os

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from backend_search import FashionSearchBackend

# Comma-separated list of allowed frontend origins.
ALLOWED_ORIGINS = os.environ.get(
    "ALLOWED_ORIGINS", "http://localhost:5173"
).split(",")
IMAGES_DIR = os.environ.get("IMAGES_DIR", "data/images")
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", 10 * 1024 * 1024))

app = FastAPI(title="FashionFinder")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in ALLOWED_ORIGINS if origin.strip()],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.mount("/images", StaticFiles(directory=IMAGES_DIR), name="images")

search_backend = FashionSearchBackend()


@app.get("/")
def home():
    return {"message": "FashionFinder backend is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search")
async def search_image(
    file: UploadFile = File(...),
    top_k: int = Query(default=5, ge=1, le=50),
):
    image_bytes = await file.read()

    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded image is too large")

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Invalid image file")

    results = search_backend.search(image, top_k)

    return {"results": results}

