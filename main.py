from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import fitz  # PyMuPDF
from transformers import pipeline
import uvicorn
import os

app = FastAPI()

# Allow frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Load models once
print("Loading models... (only first time will take long)")
qa_model = pipeline("question-answering", 
                    model="distilbert-base-cased-distilled-squad")
summarizer_model = pipeline("summarization", model="facebook/bart-large-cnn")


# Extract text from PDF
def extract_text_from_pdf(file_path):
    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text()
    return text.strip()


@app.post("/upload/")
async def upload_file(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as f:
        f.write(await file.read())
    return {"filename": file.filename}


@app.post("/query/")
async def query_pdf(filename: str = Form(...), questions: str = Form(...)):
    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path):
        return {"error": "File not found"}

    text = extract_text_from_pdf(file_path)
    questions_list = [q.strip() for q in questions.split(",") if q.strip()]
    results = []

    for question in questions_list:
        if len(question.split()) < 3 or "explain" in question.lower():
            # Summarization
            summary = summarizer_model(text[:3000], max_length=150, 
                                       min_length=50,
                                       do_sample=False)
            results.append({"question": question,
                            "answer": summary[0]['summary_text']})
        else:
            # QA
            answer = qa_model(question=question, context=text)
            results.append({"question": question, "answer": answer['answer']})

    return {"results": results}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
