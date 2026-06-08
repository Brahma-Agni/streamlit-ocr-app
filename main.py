from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import pytesseract

# 1. Initialize the FastAPI application
app = FastAPI(title="OCR API Microservice")

# 2. Enable CORS so your friend's React frontend can access it from anywhere
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows any origin/domain to hit this endpoint
    allow_credentials=True,
    allow_methods=["*"],  # Allows POST, GET, OPTIONS, etc.
    allow_headers=["*"],  # Allows all headers
)

@app.get("/")
def health_check():
    """A simple root endpoint to verify the server is live."""
    return {"status": "online", "message": "OCR Engine is running smoothly."}

@app.post("/extract-text/")
async def extract_text(file: UploadFile = File(...)):
    """
    Endpoint that receives an image file, extracts text via Tesseract OCR,
    and returns the extracted text directly to the sender as JSON.
    """
    # Validate that the uploaded file is actually an image
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(
            status_code=400, 
            detail="Invalid image format. Only JPG, JPEG, and PNG are allowed."
        )

    try:
        # 1. Read the uploaded file bytes asynchronously
        file_bytes = await file.read()
        
        # 2. Convert raw bytes into an OpenCV image matrix
        np_array = np.frombuffer(file_bytes, dtype=np.uint8)
        img = cv2.imdecode(np_array, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode the image.")
        
        # 3. Your exact Image Pre-processing Logic
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        processed_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        
        # 4. Tesseract Text Extraction
        text = pytesseract.image_to_string(processed_img)
        
        # 5. Return the response to the sender
        # FastAPI automatically transforms this dictionary into a JSON string
        return {
            "status": "success",
            "extracted_text": text.strip()
        }
        
    except Exception as e:
        # Catch unforeseen pipeline errors safely without crashing the backend
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")
