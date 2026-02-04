from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.messages import HumanMessage
from graph import app_graph

app = FastAPI()

# === Request & Response Schemas ===
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str

# === Chat Endpoint ===
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    try:
        # Invoke the RAG workflow with the user's message
        result = app_graph.invoke({
            "messages": [HumanMessage(content=req.message)]
        },
        {
            "recursion_limit": 30})
        print(result)

        # Extract last LLM message safely
        if isinstance(result, dict) and "messages" in result and result["messages"]:
            # Last message from LLM
            last_message = result["messages"][-1].content
        else:
            last_message = str(result)  # fallback

        return {"response": last_message}

    except Exception as e:
        # Catch any errors and return
        return {"response": f"Error: {str(e)}"}
