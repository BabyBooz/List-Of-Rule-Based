from fastapi import FastAPI, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dialogManager.manager import get_chatbot_response

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

router = APIRouter()

class QueryRequest(BaseModel):
    chatInput: str
    sessionId: str = None

@router.post("/")
async def chatbot_api(request: QueryRequest):
    response = get_chatbot_response(request.chatInput)
    return {"output": response}

app.include_router(router)

#uvicorn chatbot:app --host 0.0.0.0 --port 8000