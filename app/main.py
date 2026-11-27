from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.questions import router as questions_router


app = FastAPI(
    title="PMX AI Interview Coach",
    description="AI-powered personalised technical interview question generation engine.",
    version="1.0.0"
)


# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Register API routers
app.include_router(questions_router)


@app.get("/")
def home():
    return {
        "message": "PMX AI Interview Coach Backend is running!",
        "status": "success"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AI Interview Coach"
    }