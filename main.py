from fastapi import FastAPI, UploadFile, File, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
import io

from backend_search import FashionSearchBackend

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/images", StaticFiles(directory="data/images"), name="images")

search_backend = FashionSearchBackend()


@app.get("/")
def home():
    return {"message": "FashionFinder backend is running"}



@app.post("/search")
async def search_image(
    file: UploadFile = File(...),
    top_k: int = Query(default=5)
):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    results = search_backend.search(image, top_k)

    return {"results": results}

