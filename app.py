import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from pathlib import Path
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
CHAT_MODEL = os.getenv("OPENROUTER_CHAT_MODEL", "openai/gpt-oss-120b")
EMBEDDING_MODEL = os.getenv(
    "OPENROUTER_EMBEDDING_MODEL", "openai/text-embedding-3-small"
)
FAISS_INDEX_PATH = "faiss_index_openrouter"


def get_openrouter_api_key():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY in your .env file.")
    return api_key


def get_embeddings():
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=get_openrouter_api_key(),
        base_url=OPENROUTER_BASE_URL,
    )




def get_pdf_text(pdf_docs):
    text=""
    for pdf in pdf_docs:
        pdf_reader= PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return  text



def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    chunks = text_splitter.split_text(text)
    return chunks


def get_vector_store(text_chunks):
    if not text_chunks:
        raise ValueError("Cannot create a vector store without extracted PDF text.")

    embeddings = get_embeddings()
    vector_store = FAISS.from_texts(text_chunks, embedding=embeddings)
    vector_store.save_local(FAISS_INDEX_PATH)


def get_conversational_chain():

    prompt_template = """
    Answer the question as detailed as possible from the provided context, make sure to provide all the details, if the answer is not in
    provided context just say, "answer is not available in the context", don't provide the wrong answer\n\n
    Context:\n {context}?\n
    Question: \n{question}\n

    Answer:
    """

    model = ChatOpenAI(
        model=CHAT_MODEL,
        temperature=0.3,
        api_key=get_openrouter_api_key(),
        base_url=OPENROUTER_BASE_URL,
    )

    prompt = PromptTemplate(template = prompt_template, input_variables = ["context", "question"])
    return prompt | model



def user_input(user_question):
    if not Path(FAISS_INDEX_PATH).exists():
        st.error("Process your PDFs first to create an OpenRouter-compatible index.")
        return

    embeddings = get_embeddings()
    
    # This app creates the local index; never load an index from an untrusted source.
    new_db = FAISS.load_local(
        FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
    )
    docs = new_db.similarity_search(user_question)

    chain = get_conversational_chain()

    
    context = "\n\n".join(doc.page_content for doc in docs)
    response = chain.invoke({"context": context, "question": user_question})

    st.write("Reply: ", response.content)




def main():
    st.set_page_config("Chat PDF")
    st.header("Chat with PDF using OpenRouter")

    user_question = st.text_input("Ask a Question from the PDF Files")

    if user_question:
        user_input(user_question)

    with st.sidebar:
        st.title("Menu:")
        pdf_docs = st.file_uploader("Upload your PDF Files and Click on the Submit & Process Button", accept_multiple_files=True)
        if st.button("Submit & Process"):
            with st.spinner("Processing..."):
                raw_text = get_pdf_text(pdf_docs)
                text_chunks = get_text_chunks(raw_text)
                if not text_chunks:
                    st.error(
                        "No extractable text found. Upload a text-based PDF or OCR scanned PDFs first."
                    )
                else:
                    get_vector_store(text_chunks)
                    st.success("Done")



if __name__ == "__main__":
    main()