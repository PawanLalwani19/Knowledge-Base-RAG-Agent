import threading
import webbrowser
from fastapi import FastAPI, Form, Request
from fastapi.templating import Jinja2Templates
import uvicorn

from agent import ask

app = FastAPI()
templates = Jinja2Templates(directory="templates")


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(request, "index.html", {"answer": None, "error": None, "question": ""})


@app.post("/")
def submit(request: Request, question: str = Form("")):
    if not question.strip():
        return templates.TemplateResponse(
            request, "index.html",
            {"answer": None, "error": "Please type a question first.", "question": ""},
        )
    try:
        answer = ask(question.strip())
        return templates.TemplateResponse(
            request, "index.html", {"answer": answer, "error": None, "question": question}
        )
    except Exception as e:
        return templates.TemplateResponse(
            request, "index.html",
            {"answer": None, "error": f"Something went wrong: {e}", "question": question},
        )


if __name__ == "__main__":
    threading.Timer(1.5, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)