import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from google import genai
from dotenv import load_dotenv

load_dotenv()


# Title
st.title("AI Study Assistant")


# Gemini client
client = genai.Client()


# Load embedding model only once
@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(
        "all-MiniLM-L6-v2"
    )


model = load_embedding_model()


# Conversation history
if "messages" not in st.session_state:

    st.session_state.messages = []


# Store processed PDF information
if "collection" not in st.session_state:

    st.session_state.collection = None


if "pdf_name" not in st.session_state:

    st.session_state.pdf_name = None


# Upload PDF
pdf = st.file_uploader(
    "Upload your PDF",
    type="pdf"
)


if pdf:

    # Process PDF only if a new PDF is uploaded
    if st.session_state.pdf_name != pdf.name:

        # STEP 3: Extract text
        reader = PdfReader(pdf)

        text = ""

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:
                text += page_text


        # STEP 4: Split text into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )

        chunks = splitter.split_text(text)

        st.write(
            "Number of chunks:",
            len(chunks)
        )


        # STEP 5: Create embeddings
        embeddings = model.encode(
            chunks
        )


        st.write(
            "Embedding size:",
            len(embeddings[0])
        )


        # STEP 6: Create ChromaDB
        chroma_client = chromadb.Client()

        collection = chroma_client.get_or_create_collection(
            name="pdf_collection"
        )


        # Store chunks and embeddings
        collection.add(
            documents=chunks,
            embeddings=embeddings.tolist(),
            ids=[
                f"chunk_{i}"
                for i in range(len(chunks))
            ]
        )


        # Save collection in session
        st.session_state.collection = collection

        st.session_state.pdf_name = pdf.name

        # Clear old conversation when new PDF is uploaded
        st.session_state.messages = []


        st.success(
            "PDF processed successfully!"
        )


    else:

        # Use already processed collection
        collection = st.session_state.collection


    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.write(
                message["content"]
            )


    # Chat input
    question = st.chat_input(
        "Ask a question about your PDF"
    )


    if question:

        # Display user question
        with st.chat_message("user"):

            st.write(question)


        # Save user question
        st.session_state.messages.append(
            {
                "role": "user",
                "content": question
            }
        )


        # STEP 7: Convert question into embedding
        question_embedding = model.encode(
            [question]
        )


        # Retrieve relevant chunks
        results = collection.query(
            query_embeddings=question_embedding.tolist(),
            n_results=3
        )


        # Combine retrieved chunks
        relevant_chunks = "\n\n".join(
            results["documents"][0]
        )


        # STEP 8: Create Gemini prompt
        prompt = f"""
Answer the question using only the information provided below.

Context:
{relevant_chunks}

Question:
{question}

Give a simple and clear answer.
"""


        # Generate answer
        response = client.interactions.create(
            model="gemini-3.8-flash",
            input=prompt
        )


        answer = response.output_text


        # Display AI answer
        with st.chat_message("assistant"):

            st.write(answer)


        # Save AI answer
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer
            }
        )