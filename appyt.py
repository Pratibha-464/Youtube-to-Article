import streamlit as st
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import YoutubeLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from promptyt import human_article_prompt, system_article_message
import markdown


# ==============================
# PAGE CONFIGRATION
# ==============================
st.set_page_config(page_title="YouTube Article", layout="centered")

# ==============================
# CSS STYLING
# ==============================
st.markdown("""
                <style>

                /* Title styling */
                .title {
                    text-align: center;
                    font-size: 42px;
                    font-weight: 800;
                    background: linear-gradient(90deg, #60a5fa, #a78bfa);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                }

                /* Subtitle spacing fix */
                .subtitle {
                    text-align: center;
                    color: #94a3b8;
                    margin-bottom: 10px;
                }

                /* Input card (glass effect) */
                .input-card {
                    background: rgba(15, 23, 42, 0.6);
                    border: 1px solid rgba(148, 163, 184, 0.2);
                    padding: 18px;
                    border-radius: 16px;
                    box-shadow: 0 8px 24px rgba(0,0,0,0.25);
                    backdrop-filter: blur(10px);
                }

                /* Align input row properly */
                div[data-testid="stHorizontalBlock"] {
                    align-items: end;
                }

                /* Button styling */
                .stButton > button {
                    background: linear-gradient(90deg, #60a5fa, #3b82f6);
                    color: white;
                    border-radius: 10px;
                    height: 42px;
                    font-weight: 600;
                    border: none;
                    transition: 0.2s;
                }

                .stButton > button:hover {
                    transform: translateY(-2px);
                    box-shadow: 0 8px 20px rgba(59,130,246,0.4);
                }

                </style>
                """, unsafe_allow_html=True)
# ==============================
# ENV SETUP
# ==============================
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("gemini_key")

# ==============================
#  LLM
# ==============================
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash-lite",
    temperature=0.2,
)

# ==============================
#  LOAD TRANSCRIPT
# ==============================
def load_transcript(url):
    loader = YoutubeLoader.from_youtube_url(url, add_video_info=False)
    docs = loader.load()
    return docs[0].page_content

# ==============================
# ROUTER LOGIC
# ==============================
def is_long(x):
    return len(x["text"]) > 12000

# ==============================
# SHORT CHAIN 
# ==============================
short_prompt = ChatPromptTemplate.from_messages([
    ("system", system_article_message),
    ("human", human_article_prompt)])

short_chain = short_prompt | llm

# ==============================
# LONG PIPELINE 
# ==============================

# STEP 1: Compression
compress_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Compress the transcript into key ideas. Remove redundancy but preserve meaning."),
    ("human", "{text}")])

compress_chain = compress_prompt | llm

# STEP 2: Article generation
article_prompt = ChatPromptTemplate.from_messages([
    ("system", system_article_message),
    ("human", human_article_prompt)])

article_chain = article_prompt | llm

# LONG CHAIN: compress → article
long_chain = (
    compress_chain
    | RunnableLambda(lambda x: {"text": x.content})
    | article_chain)

# ==============================
#  RUNNABLE ROUTER
# ==============================
router = RunnableBranch(
    (lambda x: is_long(x), long_chain),
    short_chain)

# ==============================
#  PIPELINE FUNCTION
# ==============================
def generate_article(transcript):

    result = router.invoke({"text": transcript})
    return result.content

# ==============================
#  VECTOR STORE FROM ARTICLE
# ==============================
def build_vectorstore(article):

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_text(article)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return Chroma.from_texts(texts=chunks, embedding=embeddings)

# ==============================
#  STREAMLIT UI
# ==============================
st.markdown("<div class='title'> YouTube AI Article Generator</div>", unsafe_allow_html=True)
st.markdown("<hr style='margin-top:10px;margin-bottom:20px;'>", unsafe_allow_html=True) 

# ==============================
# SESSION STATE
# ==============================
if "article" not in st.session_state:
    st.session_state.article = None

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

if "question" not in st.session_state:
    st.session_state.question = ""

if "answer" not in st.session_state:
    st.session_state.answer = ""

if "qa_active" not in st.session_state:
    st.session_state.qa_active = True    

# ==============================
#  INPUT SECTION 
# ==============================
with st.container():

    col1, col2, col3 = st.columns([2, 5, 2], vertical_alignment="bottom")
    col1.markdown("🎥 **YouTube URL**")
    url = col2.text_input(" ",placeholder="Paste YouTube link here...")
    generate = col3.button("⚡ Generate", use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ==============================
#  GENERATE BUTTON
# ==============================
if generate and url:

    with st.spinner("Processing video..."):

        transcript = load_transcript(url)
        article = generate_article(transcript)

        st.session_state.article = article

        # build vector DB for Q&A
        st.session_state.vectorstore = build_vectorstore(article)

# ==============================
#  OUTPUT
# ==============================

st.markdown("""
                <style>

                /* Center content like Medium */
                .block-container {
                    max-width: 750px;
                    margin: auto;
                }

                /* Article container */
                .medium-article {
                    font-family: Georgia, 'Times New Roman', serif;
                    font-size: 18px;
                    line-height: 1.8;
                    color: #e5e7eb;
                }

                /* Headings */
                .medium-article h1 {
                    font-size: 36px;
                    margin-top: 30px;
                    margin-bottom: 10px;
                    font-weight: 700;
                }

                .medium-article h2 {
                    font-size: 28px;
                    margin-top: 25px;
                    margin-bottom: 8px;
                    font-weight: 600;
                }

                .medium-article h3 {
                    font-size: 22px;
                    margin-top: 20px;
                }

                /* Paragraphs */
                .medium-article p {
                    margin-bottom: 16px;
                }

                /* Lists */
                .medium-article ul, .medium-article ol {
                    margin-left: 20px;
                    margin-bottom: 16px;
                }

                /* Code blocks */
                .medium-article pre {
                    background: #111827;
                    padding: 15px;
                    border-radius: 10px;
                    overflow-x: auto;
                }

                .medium-article code {
                    background: #1f2937;
                    padding: 3px 6px;
                    border-radius: 6px;
                }

                /* Divider spacing */
                .medium-article hr {
                    margin: 30px 0;
                    border: none;
                    border-top: 1px solid #374151;
                }

                </style>""", unsafe_allow_html=True)


if st.session_state.article:

    st.success("Article Generated Successfully 🚀")

    # Convert markdown → HTML
    html_content = markdown.markdown(st.session_state.article)

    st.markdown(
                f"""
                <div class="medium-article">
                    {html_content}
                </div>
                """,
                unsafe_allow_html=True
            )
        # ==============================
        #  DOWNLOAD BUTTON
        # ==============================
    st.download_button(label="📥 Download Article", data=st.session_state.article, file_name="article.docx")

# ==============================
#  Q&A SECTION
# ==============================

if st.session_state.vectorstore and st.session_state.qa_active:

    st.markdown("## ❓ Ask Questions")
    st.markdown("<div class='qa-box'>", unsafe_allow_html=True)


    # Input box
    question = st.text_input("Ask something from the article:", value=st.session_state.question, key="qa_input")

    # Buttons
    col1, col2, col3 = st.columns(3)

    with col1:
        ask = st.button("🔍 Get Answer")

    with col2:
        ask_another = st.button("➕ Ask Another")

    with col3:
        exit_qa = st.button("❌ Exit Q&A")

    st.markdown("</div>", unsafe_allow_html=True)    

    # ==============================
    #  GET ANSWER (RAG retrieval)
    # ==============================
    if ask and question:
        with st.spinner("Thinking..."):

            retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})

            docs = retriever.invoke(question)

            st.session_state.retrieved_docs = docs
            st.session_state.question = question

            context = "\n\n".join([doc.page_content for doc in docs])

            prompt = f"""
                        You are a helpful assistant.

                        Answer the question using ONLY the context below.
                        Do not add outside knowledge.

                        Context:
                        {context}

                        Question:
                        {question}

                        Give a clear, structured, and concise answer.
                        """

            response = llm.invoke(prompt)

            st.session_state.answer = response.content

    # ==============================
    #  SHOW ANSWER
    # ==============================
    if st.session_state.answer:
        st.markdown("### 🤖 Answer")
        st.markdown(
            f"""
            <div style="
                background:#111827;
                padding:20px;
                border-radius:12px;
                border-left:4px solid #3b82f6;
                color:#e5e7eb;">
                {st.session_state.answer}
            </div>
            """, unsafe_allow_html=True)

    # ==============================
    #  ASK ANOTHER 
    # ==============================
    if ask_another:
        st.session_state.question = ""
        st.session_state.answer = ""
        st.rerun()


    # ==============================
    #  EXIT Q&A
    # ==============================
    if exit_qa:
        st.session_state.qa_active = False
        st.session_state.question = ""
        st.session_state.answer = ""
        st.rerun()


# # ==============================
# #  RE-ENTER Q&A (OPTIONAL)
# # ==============================
# if st.session_state.get("qa_active", False) is False:

#     st.info("Q&A is closed")

#     if st.button("🔁 Start Q&A Again"):
#         st.session_state.qa_active = True
#         st.rerun() 