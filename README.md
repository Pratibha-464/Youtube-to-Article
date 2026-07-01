# Youtube-to-Article

YouTube to Article Generator with RAG Q&A

Transform any YouTube video into a well-structured, readable article using LangChain Expression Language (LCEL) and Google Gemini. The application intelligently decides whether to generate a full article or first compress long transcripts before article generation, reducing API usage while preserving important information.

After generating the article, users can interact with it through an integrated Retrieval-Augmented Generation (RAG) question-answering system that retrieves relevant content from the article and produces accurate, context-aware answers.


Features
  Convert any YouTube video into a structured blog article.
  Smart transcript processing using RunnableBranch.
  Short transcripts: Direct article generation (1 LLM call).
  Long transcripts: Transcript compression followed by article generation (2 LLM calls).
  Optimized for low API cost, low RPM, low TPM, and low RPD.
  Built using LangChain Expression Language (LCEL).
  RAG-based question answering using ChromaDB and HuggingFace Embeddings.
  Context-aware answers generated only from the article content.
  One-time vector database creation for efficient retrieval.
  Download generated articles.
  Interactive Streamlit interface with a clean and user-friendly design.

Tech Stack
  Python
  Streamlit
  LangChain (LCEL)
  Google Gemini 2.5 Flash Lite
  ChromaDB
  HuggingFace Embeddings 
  YouTube Transcript Loader
  Recursive Character Text Splitter
