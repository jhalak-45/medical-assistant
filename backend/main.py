
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(
    title="MediMind AI API",
    description="Medical Knowledge Assistant using RAG and LLMs",
    version="1.0.0"
)

# CORS CONFIGURATION

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "https://medical-assistant1.vercel.app/"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# REQUEST MODEL

class ChatRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        max_length=5000
    )



# HOME ROUTE
@app.get("/")
def home():
    return {
        "message": "MediMind AI Backend is running",
        "status": "success"
    }



# HEALTH CHECK

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "MediMind AI"
    }



# CHAT API


@app.post("/api/chat")
def chat(request: ChatRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question cannot be empty."
        )

    # print(f"Received question: {question}")

    try:
        # Lazy import of RAG generator
        from src.generator import generate_answer

        result = generate_answer(question)

        if not isinstance(result, dict):
            raise HTTPException(
                status_code=500,
                detail="Generator returned an invalid response."
            )

        return {
            "answer": result.get("answer", ""),
            "sources": result.get("sources", [])
        }

    except HTTPException:
        raise

    except  ValueError as err:
        print(f"ERROR: {err}")

        raise HTTPException(
            status_code=500,
            detail="An error occurred while generating the answer."
        )


