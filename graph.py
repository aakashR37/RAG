from chunkking_data import chunk_doc  # Your retriever
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langchain_core.messages import SystemMessage
from langchain_ollama import ChatOllama

# === LLM Setup ===
llm = ChatOllama(model="llama3.2", temperature=0.2)  # lower temperature for factual QA

# === Workflow Graph ===
workflow = StateGraph(state_schema=MessagesState)

# === Memory ===
memory = MemorySaver()  # Will save conversation history

# === Model Node ===
def call_model(state: MessagesState):
    """
    RAG node: retrieves relevant chunks and passes to LLM
    """
    # Get the latest user message
    user_message = state["messages"][-1].content

    # Retrieve relevant document chunks
    retrieved_chunks = chunk_doc(user_message)  # should return a string or list of text chunks
    print(retrieved_chunks)
    if isinstance(retrieved_chunks, list):
        retrieved_chunks = "\n".join(retrieved_chunks)

    # System prompt for RAG

    """
    system_prompt = (
        "You are a helpful assistant for question-answering tasks.\n"
        f"Use the following retrieved content to answer the question:\n{retrieved_chunks}\n"
        "If the answer is not in the content, reply: 'no data found'."
        "If answer is found mention ticket_id in the answer"
    )
    """


    system_prompt = ("You are a helpful assistant for question-answering tasks.\n"
    "Use only the retrieved content below to answer the question."
    f"Retrieved content: {retrieved_chunks}\n"
    "Instructions: If the answer is not found, respond exactly: no data found\n"
    "If the answer is found, respond in the following format:   Answer: <your answer> Ticket_ID: <ticket_id> Do not use outside knowledge.")



    # Prepare messages
    messages = [SystemMessage(content=system_prompt)] + state["messages"]

    # Call LLM
    response = llm.invoke(messages)

    # Return updated messages for the graph
    return {"messages": response}

# Add node and edge
workflow.add_node("model", call_model)
workflow.add_edge(START, "model")

# Compile workflow
app_graph = workflow.compile(checkpointer=None)
