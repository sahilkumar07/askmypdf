import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain_cohere import CohereEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

# =============================
# 🔹 Setup API Keys and Pinecone
# =============================
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "your_groq_key_here")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")
PINECONE_INDEX = os.getenv("PINECONE_INDEX")

# Initialize Pinecone client
pc = Pinecone(api_key=PINECONE_API_KEY)
if PINECONE_INDEX not in [idx["name"] for idx in pc.list_indexes()]:
    pc.create_index(
        name=PINECONE_INDEX,
        dimension=1024,  # Cohere embeddings dimension
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

# =============================
# 🔹 Streamlit App
# =============================
st.title("🧠 AskMyPdf")

# Upload PDF
file = st.file_uploader("Upload a PDF file", type="pdf")

if file is not None:
    # Save uploaded PDF temporarily
    temp_path = "temp_uploaded.pdf"
    with open(temp_path, "wb") as f:
        f.write(file.getbuffer())

    # Create embeddings and store in Pinecone
    if "vectors" not in st.session_state:
        loader = PyPDFLoader(temp_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        final_documents = splitter.split_documents(docs)

        embeddings = CohereEmbeddings(model="embed-multilingual-v3.0", cohere_api_key=COHERE_API_KEY)

        # Store in Pinecone
        vectorstore = PineconeVectorStore.from_documents(
            documents=final_documents,
            embedding=embeddings,
            index_name=PINECONE_INDEX
        )
        st.session_state.vectors = vectorstore

    # Setup LLM (Groq)
    llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.1-8b-instant")

   
    prompt = ChatPromptTemplate.from_template("""
    You are an expert assistant. 
    Your job is to always answer **only from the given context** and never say you lack information. 
    If the context does not contain a direct answer, respond with: "The answer is not available in the provided context."

    <context>
    {context}
    </context>

    User Question: {input}

    Instructions:
    - Provide the most accurate and concise answer from the context.  
    - Do not speculate, apologize, or mention missing data.  
    - If the user requests, you may also generate multiple-choice questions (MCQs) based only on the context.  
    - Dont Hallucinate give answer properly think twice before answering i will give you a tip of $10 on each correct answer
    -Ignore little  bit of spelling and grammatical mistake in Input given. and think yourself correct input and then give proper answer
    """)

    document_chain = create_stuff_documents_chain(llm, prompt)
    retriever = st.session_state.vectors.as_retriever()
    retrieval_chain = create_retrieval_chain(retriever, document_chain)

    # User question
    user_input = st.text_input("Enter your question:")
    if user_input:
        response = retrieval_chain.invoke({"input": user_input})
        st.subheader("📌 Answer:")
        st.write(response["answer"])