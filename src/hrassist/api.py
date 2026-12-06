"""FastAPI service. POST /chat {session_id, message}; GET /cost/{session_id}. n8n W2 calls this via HTTP node."""
from fastapi import FastAPI
from pydantic import BaseModel

from . import store
from .baseline import BaselineAssistant

app = FastAPI(title="HR Assistant")
_assistant = None


def assistant():
    global _assistant
    if _assistant is None:
        _assistant = BaselineAssistant()
    return _assistant


class ChatIn(BaseModel):
    session_id: str
    message: str


@app.post("/chat")
def chat(body: ChatIn):
    return assistant().chat(body.session_id, body.message)


@app.get("/cost/{session_id}")
def cost(session_id: str):
    con = store.connect()
    rows = con.execute("SELECT stage, SUM(cost_inr) c, SUM(in_tokens) i, SUM(out_tokens) o FROM cost_log "
                       "WHERE session_id=? GROUP BY stage", (session_id,)).fetchall()
    return {"session_id": session_id, "by_stage": [dict(r) for r in rows], "total_inr": sum(r["c"] for r in rows)}
