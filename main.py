from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, trim_messages


from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


load_dotenv()

os.environ['LANGCHAIN_API_KEY'] = os.getenv('LANGCHAIN_API_KEY')
os.environ['OPENAI_API_KEY'] = os.getenv('OPENAI_API_KEY')
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ['LANGCHAIN_PROJECT'] = os.getenv('LANGCHAIN_PROJECT')


app = FastAPI()

class Tea(BaseModel):
    id:int
    name:str
    origin:str

teas: List[Tea] = []

@app.get("/")
def read_root():
    return {"message":"Welcome!!!!"}

@app.get("/teas")
def getAllTeas():
    return teas

@app.post("/teas")
def add_tea(tea:Tea):
    teas.append(tea)
    return tea

@app.put("/teas/{tea_id}")
def update_tea(tea_id:int, updated_tea:Tea):
    for index, tea in enumerate(teas):
        if tea.id == tea_id:
            teas[index] = update_tea
            return update_tea
    return {"err":"tea not found"}

@app.delete("/teas/{tea_id}")
def delete_tea(tea_id:int):
    for index, tea in enumerate(teas):
        if tea.id == tea_id:
            deleted = teas.pop(index)
            return deleted
    return {'err':'tea not found'}


class ChatRequest(BaseModel):
    message: str

store = {}

def get_session_history(session_id:str)->BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = ChatMessageHistory()
    return store[session_id]

@app.post("/chat")
def withMessageHistoryPrompt(request: ChatRequest):
    llm=ChatOpenAI(model="gpt-4o-mini")
    prompt=ChatPromptTemplate.from_messages(
        [
            ('system',"You are a helpful assistant. Answer all the question with best of your ability in {language}."),
            MessagesPlaceholder(variable_name="messages")
        ] 
    )
    chain = prompt|llm
    config= {"configurable":{"session_id":"chat2"}}
    withMessageHistory = RunnableWithMessageHistory(chain, get_session_history, input_messages_key="messages")
    # result= chain.invoke({"messages":[HumanMessage(content=request.message)]})
    result= withMessageHistory.invoke({'messages':[HumanMessage(content=request.message)], "language":"hindi"}, config=config)
    return {"response": result}


#  below is simple function to get response.

def getLLMRespone(request: ChatRequest):
    llm=ChatOpenAI(model="gpt-4o-mini")
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system","You are a personal assistant. reply with best of your knowledge."),
            ("user", "{input}")
        ]
    )
    output_parser = StrOutputParser()  
    chain = prompt|llm|output_parser
    result = chain.invoke({"input":request.message})
    return {"response": result}

# below is simple function to get response and aware of message history

def withMessageHistoryLLM(request: ChatRequest):
    llm=ChatOpenAI(model="gpt-4o-mini")
    config = {"configurable":{"session_id":"chat1"}}
    with_message_history = RunnableWithMessageHistory(llm, get_session_history)
    result= with_message_history.invoke(
        [HumanMessage(content=request.message)],
        config= config
    )
    return {"response": result}