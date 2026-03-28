import uvicorn
from pathlib import Path
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from predict import predict_from_bytes


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

app = FastAPI(title="CIFAR-10 Linear Classifier")

# Serve static assets (CSS/JS)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/")
def index(request: Request):
    """Render the main upload page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/predict")
async def predict_endpoint(image: UploadFile = File(...)):
    """Accept an uploaded image and return prediction results."""
    if not image.filename:
        return JSONResponse(
            status_code=400,
            content={"error": "No file name provided."},
        )

    # Basic content-type check before attempting to decode bytes.
    if image.content_type and not image.content_type.startswith("image/"):
        return JSONResponse(
            status_code=400,
            content={"error": "Invalid file type. Please upload an image file."},
        )

    try:
        file_bytes = await image.read()
        if len(file_bytes) > 10 * 1024 * 1024:
            return JSONResponse(
                status_code=400,
                content={"error": "File is too large. Please upload an image under 10 MB."},
            )

        result = predict_from_bytes(file_bytes)
        return JSONResponse(content=result)
    except FileNotFoundError as exc:
        return JSONResponse(
            status_code=500,
            content={"error": str(exc), "hint": "Run `python train.py` first."},
        )
    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content={"error": str(exc)},
        )
    except Exception:
        return JSONResponse(
            status_code=500,
            content={"error": "Unexpected server error during prediction. Please try again."},
        )


if __name__ == "__main__":
    # Single-command local run: python app.py
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
