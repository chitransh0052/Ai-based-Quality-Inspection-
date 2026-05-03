from fastapi import FastAPI, File, UploadFile
from ocr_engine import DateExtractor 

app = FastAPI()

extractor = DateExtractor()

@app.get("/")
def home():
    return {"message": "OCR API is running"}

@app.post("/extract_date")
async def extract_date(file: UploadFile = File(...)):
 
    image_bytes = await file.read()
    
 
    results = extractor.extract(image_bytes)
    
    return results

