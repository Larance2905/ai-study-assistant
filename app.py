
import streamlit as st
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from google import genai
from google.genai import types
from dotenv import load_dotenv
import hashlib
import io
import time
import os


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

load_dotenv()

st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Study Assistant")
st.caption("Upload your PDFs and ask questions using AI.")


# --------------------------------------------------
# 2. GEMINI API CONFIGURATION
# --------------------------------------------------

api_key = os.getenv("GEMINI_API_KEY")

try:
    if not api_key:
        api_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

if not api_key:
    st.error(
        "Gemini API key is missing. "
        "Please configure GEMINI_API_KEY."
    )
    st.stop()

client = genai.Client(api_key=api_key)


# --------------------------------------------------
# 3. LOAD EMBEDDING MODEL
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


with st.spinner("Loading embedding model..."):
    model = load_embedding_model()


# --------------------------------------------------
# 4. CHROMADB CLIENT
# --------------------------------------------------

@st.cache_resource
def load_chroma_client():
    return chromadb.PersistentClient(
        path="./chroma_db"
    )


chroma_client = load_chroma_client()


# --------------------------------------------------
# 5. SESSION STATE INITIALIZATION
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

if "collection" not in st.session_state:
    st.session_state.collection = None

if "processed_fingerprint" not in st.session_state:
    st.session_state.processed_fingerprint = None


# --------------------------------------------------
# 6. VOICE TRANSCRIPTION FUNCTION
# --------------------------------------------------

def transcribe_audio(audio_file):

    audio_bytes = audio_file.getvalue()

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(
                data=audio_bytes,
                mime_type=audio_file.type or "audio/wav"
            ),
            (
                "Transcribe the spoken question accurately. "
                "Return only the spoken words. "
                "Do not answer the question."
            )
        ]
    )

    return (response.text or "").strip()


# --------------------------------------------------
# 7. TEXT TO SPEECH FUNCTION
# --------------------------------------------------

def generate_speech(text):

    tts_client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            api_version="v1beta"
        )
    )

    response = tts_client.models.generate_content(
        model="gemini-3.8-flash-tts",
        contents=text,
        config={
            "response_modalities": ["AUDIO"],
            "speech_config": {
                "voice_config": {
                    "prebuilt_voice_config": {
                        "voice_name": "Kore"
                    }
                }
            }
        }
    )

    for part in response.parts:
        if part.inline_data:
            return part.inline_data.data

    return None

    # for part in response.parts:
    #     if part.inline_data:
    #         return part.inline_data.data

    # return None


# --------------------------------------------------
# 8. MULTIPLE PDF UPLOAD
# --------------------------------------------------

pdf_files = st.file_uploader(
    "Upload your PDFs",
    type="pdf",
    accept_multiple_files=True
)


if pdf_files:

    # Identify uploaded documents
    fingerprint_data = [
        (
            pdf.name,
            hashlib.sha256(pdf.getvalue()).hexdigest()
        )
        for pdf in pdf_files
    ]

    fingerprint = hashlib.sha256(
        str(fingerprint_data).encode()
    ).hexdigest()


    # --------------------------------------------------
    # 9. PROCESS PDF DOCUMENTS
    # --------------------------------------------------

    if fingerprint != st.session_state.processed_fingerprint:

        with st.spinner("Processing your PDF documents..."):

            all_chunks = []
            all_metadata = []
            all_ids = []

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )

            for pdf in pdf_files:

                pdf_bytes = pdf.getvalue()

                reader = PdfReader(
                    io.BytesIO(pdf_bytes)
                )

                text = ""

                for page in reader.pages:

                    page_text = page.extract_text()

                    if page_text:
                        text += page_text + "\n"

                # Split PDF text into chunks
                chunks = splitter.split_text(text)

                # Generate unique document ID
                file_id = hashlib.sha256(
                    pdf.name.encode() + pdf_bytes
                ).hexdigest()[:16]

                # Store chunks and source information
                for i, chunk in enumerate(chunks):

                    all_chunks.append(chunk)

                    all_metadata.append({
                        "source": pdf.name
                    })

                    all_ids.append(
                        f"{file_id}_chunk_{i}"
                    )


            # --------------------------------------------------
            # 10. RESET OLD COLLECTION
            # --------------------------------------------------

            try:
                chroma_client.delete_collection(
                    name="pdf_collection"
                )
            except Exception:
                pass

            collection = chroma_client.create_collection(
                name="pdf_collection"
            )


            # --------------------------------------------------
            # 11. GENERATE AND STORE EMBEDDINGS
            # --------------------------------------------------

            if all_chunks:

                embeddings = model.encode(
                    all_chunks,
                    show_progress_bar=False
                )

                collection.add(
                    documents=all_chunks,
                    embeddings=embeddings.tolist(),
                    metadatas=all_metadata,
                    ids=all_ids
                )

                st.write(
                    "Total chunks:",
                    len(all_chunks)
                )

                st.write(
                    "Embedding size:",
                    len(embeddings[0])
                )


            # Save collection in session
            st.session_state.collection = collection

            st.session_state.processed_fingerprint = fingerprint

            # Clear previous conversation
            st.session_state.messages = []


        if all_chunks:
            st.success(
                f"{len(pdf_files)} PDF(s) processed successfully!"
            )
        else:
            st.warning(
                "No extractable text found in the uploaded PDFs."
            )


    # --------------------------------------------------
    # 12. GET EXISTING COLLECTION
    # --------------------------------------------------

    collection = st.session_state.collection


    # --------------------------------------------------
    # 13. DISPLAY UPLOADED DOCUMENTS
    # --------------------------------------------------

    st.subheader("📄 Uploaded Documents")

    for pdf in pdf_files:
        st.write(f"📄 {pdf.name}")


    # --------------------------------------------------
    # 14. DISPLAY CHAT HISTORY
    # --------------------------------------------------

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.write(message["content"])

            if message.get("sources"):
                st.caption(
                    "📚 Sources: "
                    + ", ".join(message["sources"])
                )


    # --------------------------------------------------
    # 15. COMBINED TEXT AND VOICE CHAT INPUT
    # --------------------------------------------------

    chat_prompt = st.chat_input(
        "Ask a question about your PDFs...",
        accept_audio=True,
        audio_sample_rate=16000
    )

    question = None

    if chat_prompt:

        # Typed question
        if chat_prompt.text and chat_prompt.text.strip():

            question = chat_prompt.text.strip()

        # Voice question
        elif chat_prompt.audio:

            try:

                with st.spinner("🎤 Understanding your voice..."):

                    question = transcribe_audio(
                        chat_prompt.audio
                    )

                if not question:
                    st.warning(
                        "No speech detected. Please try again."
                    )

                else:
                    st.info(
                        f"🎤 Recognized question: {question}"
                    )

            except Exception as e:

                st.error(
                    "Voice transcription failed. "
                    "Please try again."
                )

                print(f"Transcription error: {e}")


    # --------------------------------------------------
    # 16. PROCESS USER QUESTION
    # --------------------------------------------------

    if question:

        if collection and collection.count() > 0:

            # Display user question
            with st.chat_message("user"):
                st.write(question)

            # Save user message
            st.session_state.messages.append({
                "role": "user",
                "content": question
            })


            # --------------------------------------------------
            # 17. QUESTION EMBEDDING
            # --------------------------------------------------

            question_embedding = model.encode(
                [question]
            )


            # --------------------------------------------------
            # 18. RETRIEVE RELEVANT CHUNKS
            # --------------------------------------------------

            results = collection.query(
                query_embeddings=question_embedding.tolist(),
                n_results=min(3, collection.count()),
                include=["documents", "metadatas"]
            )

            retrieved_documents = results["documents"][0]

            retrieved_metadata = results["metadatas"][0]

            relevant_chunks = "\n\n".join(
                retrieved_documents
            )


            # --------------------------------------------------
            # 19. PREPARE SOURCE REFERENCES
            # --------------------------------------------------

            source_names = list(dict.fromkeys(
                metadata["source"]
                for metadata in retrieved_metadata
            ))


            # --------------------------------------------------
            # 20. PREPARE GEMINI PROMPT
            # --------------------------------------------------

            prompt = f"""
You are an AI Study Assistant.

Answer the question using only the information
provided in the context below.

Context:
{relevant_chunks}

Question:
{question}

Instructions:
1. Give a simple and clear answer.
2. Explain the answer in an understandable way.
3. Do not invent information.
4. If the answer is not available in the context,
   say that the uploaded PDFs do not contain the answer.
"""


            # --------------------------------------------------
            # 21. GEMINI RETRY AND FALLBACK
            # --------------------------------------------------

            models = [
                "gemini-3.5-flash-lite",
                "gemini-3.8-flash"
            ]

            answer = None

            with st.spinner("Generating your answer..."):

                for model_name in models:

                    for attempt in range(2):

                        try:

                            response = client.interactions.create(
                                model=model_name,
                                input=prompt
                            )

                            answer = response.output_text

                            if answer:
                                break

                        except Exception as e:

                            print(
                                f"Gemini error: {model_name}, "
                                f"attempt {attempt + 1}: {e}"
                            )

                            if attempt == 0:
                                time.sleep(2)

                    if answer:
                        break


            # --------------------------------------------------
            # 22. HANDLE GEMINI FAILURE
            # --------------------------------------------------

            if not answer:

                answer = (
                    "Sorry, Gemini is temporarily unavailable. "
                    "Please try again in a moment."
                )


            # --------------------------------------------------
            # 23. GENERATE SPOKEN ANSWER
            # --------------------------------------------------

            audio_response = None

            if answer and not answer.startswith("Sorry, Gemini"):

                try:

                    with st.spinner("🔊 Generating spoken answer..."):

                        audio_response = generate_speech(answer)

                except Exception as e:

                    print(
                        f"Text-to-speech error: {e}"
                    )


            # --------------------------------------------------
            # 24. DISPLAY AI ANSWER AND AUDIO
            # --------------------------------------------------

            with st.chat_message("assistant"):

                st.write(answer)

                if audio_response:

                    st.audio(
                        audio_response,
                        format="audio/wav"
                    )

                if source_names:

                    st.caption(
                        "📚 Sources: "
                        + ", ".join(source_names)
                    )


            # --------------------------------------------------
            # 25. SAVE CHAT HISTORY
            # --------------------------------------------------

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": source_names
            })


        elif collection and collection.count() == 0:

            st.warning(
                "No readable text was found in your uploaded PDFs."
            )


else:

    st.info(
        "Upload one or more PDFs to start studying."
    )
