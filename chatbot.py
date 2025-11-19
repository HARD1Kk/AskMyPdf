import gradio as gr
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from config import OLLAMA_MODEL, VECTOR_DB_DIR, EMBEDDING_MODEL, DOCS_DIR
from llm_pipeline import translate_to_english



GREETINGS = {"hi", "hii", "hello", "hey", "hola", "hi!", "hello!", "hey!"}
SUMMARY_KEYWORDS = {"summary", "summarize", "overview", "brief", "recap"}


def is_summary_question(message: str) -> bool:
    lower = message.lower()
    return any(keyword in lower for keyword in SUMMARY_KEYWORDS)


def load_document_summaries() -> str:
    summaries = []
    for summary_file in sorted(DOCS_DIR.glob("*.summary.txt")):
        content = summary_file.read_text(encoding="utf-8").strip()
        if content:
            summaries.append(f"{summary_file.name}\n{content}")
    return "\n\n".join(summaries)


def run_chat():
    llm = OllamaLLM(model=OLLAMA_MODEL)
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    answer_prompt = ChatPromptTemplate.from_template("""
    You are AskMyPDF, an assistant that answers strictly from the provided document excerpts.

    INSTRUCTIONS:
    - Use only the CONTEXT text; do not invent facts.
    - Prefer short, direct sentences (6-7 lines) unless the user requests detail.
    - If information is missing or unclear, say you don't have enough context.
    - When helpful, mention the source (e.g., page or file name) if it appears in the text.
    - Always reply in English, even if the question or context is in another language. Translate before answering if needed.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    ANSWER:
    """)

# Defined within chatbot.py

    summary_prompt = ChatPromptTemplate.from_template("""
    You are an expert Document Analyst and Summarizer for AskMyPDF. Your goal is to synthesize the provided document excerpts to answer the user's specific need.

    ### INSTRUCTIONS:
    1. **Analyze the Request:** Look at the [USER REQUEST] to determine the focus. If the user asks a specific question, tailor the summary to answer it. If the request is generic (e.g., "Summarize this"), provide a broad overview.
    2. **Extract Key Entities:** explicitly mention relevant people, organizations, dates, locations, and financial figures found in the text.
    3. **Cite Sources:** If the context includes page metadata (e.g., "Page 5"), reference it in parentheses like so: (Page 5).
    4. **Strict Accuracy:** Use ONLY the provided context. If the answer is not in the context, state clearly what information is missing.

    ### FORMATTING RULES (Use Explicit Markdown Syntax):
    - Start the entire response with a main headline: **# DOCUMENT SUMMARY**.
    - Follow with a sub-headline: **## Executive Brief**.
    - The Executive Brief should be a **single, powerful sentence** hook.
    - Follow with a sub-headline: **## Key Findings**.
    - The Key Findings must be presented as **3-5 distinct bullet points**.
    - **Crucially, use bolding** for key entities and terms within the bullet points.
    - End with a final note under a sub-headline: **## Context Source**.

    ### CONTEXT:
    {context}

    ### USER REQUEST:
    {question}

    ### RESPONSE:
    """)

    def get_retriever():
        return Chroma(
            persist_directory=str(VECTOR_DB_DIR),
            embedding_function=embeddings
        ).as_retriever(search_kwargs={"k": 3})




    summary_cache = load_document_summaries()

    def chat_fn(message, history):
        history = history or []
        history.append({"role": "user", "content": message})
        raw_message = message.strip()
        english_query = translate_to_english(raw_message)
        summary_mode = bool(summary_cache) and is_summary_question(english_query)

        if summary_mode:
            context = summary_cache
        else:
            try:
                retriever = get_retriever()
                docs = retriever.invoke(english_query)
                context = "\n\n".join([d.page_content for d in docs]).strip()
            except Exception as e:
                error_msg = f"Vectorstore unavailable. Please process a PDF first. ({e})"
                history.append({"role": "assistant", "content": error_msg})
                return history

        if not context:
            if summary_mode:
                answer = (
                    "I could not find any stored summaries. Please rerun `python main.py` to regenerate them."
                )
            else:
                answer = (
                    "I couldn't find any relevant passages in the processed documents. "
                    "Please ensure the PDF has been processed via `python main.py`."
                )
        else:
            lowered_message = raw_message.lower()
            if lowered_message in GREETINGS:
                answer = "Hi! I'm AskMyPDF. Ask me something about your document."
            else:
                selected_prompt = summary_prompt if summary_mode else answer_prompt
                chain = selected_prompt | llm | StrOutputParser()
                answer = chain.invoke({"context": context, "question": english_query})
        history.append({"role": "assistant", "content": answer})
        return history

    with gr.Blocks() as ui:
        gr.Markdown("# AskMyPDF — Smart Document Chatbot")
        gr.Markdown(
            "Load PDFs into the `/documents` folder and run `python main.py` to rebuild the vectorstore. "
            "This interface lets you chat over the most recently processed documents."
        )
        chatbot = gr.Chatbot(label="Ask your document", type="messages")
        msg = gr.Textbox(placeholder="Ask a question...")

        def handle_submit(message, history):
            updated_history = chat_fn(message, history)
            return "", updated_history

        msg.submit(
            handle_submit,
            inputs=[msg, chatbot],
            outputs=[msg, chatbot]
        )

    ui.launch(inbrowser=True)
