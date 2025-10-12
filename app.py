import streamlit as st
import requests
import threading
from newspaper import Article
from typing import Optional
from dotenv import load_dotenv

from summarizer import SummarizerModels, summarize_text
from rag import rag_answer,_warmup_mistral
threading.Thread(target=_warmup_mistral, daemon=True).start()
# Page configuration
st.set_page_config(
    page_title="NewsIQ",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)
# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .summary-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #667eea;
        margin: 1rem 0;
        font-size: 18px;
        font-weight: 500;
        line-height: 1.6;
    }
    .rag-section {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .stButton > button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 0.5rem 2rem;
        font-weight: bold;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'article_text' not in st.session_state:
    st.session_state.article_text = None
if 'article_url' not in st.session_state:
    st.session_state.article_url = None
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False
if 'rag_initialized' not in st.session_state:
    st.session_state.rag_initialized = False
if 'embedding_model' not in st.session_state:
    st.session_state.embedding_model = None
if 'rag_pipeline' not in st.session_state:
    st.session_state.rag_pipeline = None

def get_article_text(url: str) -> Optional[str]:
    """Extract text from news article URL"""
    try:
        article = Article(url)
        article.download()
        article.parse()
        return article.text
    except Exception as e:
        st.error(f"Error extracting article text: {str(e)}")
        return None


load_dotenv()

def main():
    st.markdown('<h1 class="main-header">📰 NewsIQ</h1>', unsafe_allow_html=True)
    main_page()

def main_page():
    st.markdown("### Enter a news article URL ")
    
    # URL input
    url = st.text_input(
        "Article URL",
        placeholder="https://example.com/news-article",
        help="Paste the URL of the news article you want to summarize"
    )
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        brief_btn = st.button("Generate Brief Summary", use_container_width=True)
    
    with col2:
        oneline_btn = st.button(" Generate One-Line Summary", use_container_width=True)
    
    # Process URL and generate summaries
    if brief_btn or oneline_btn:
        if not url:
            st.error("Please enter a valid URL")
            return
        
        # Load models if not already loaded
        if not st.session_state.models_loaded:
            models_loader = SummarizerModels()
            models = models_loader.load()
            st.session_state.models = models
            st.session_state.models_loaded = True
        else:
            models = st.session_state.models
        
        # Extract article text
        with st.spinner("Extracting article content..."):
            article_text = get_article_text(url)
        
        if article_text is None:
            return
        
        st.session_state.article_text = article_text
        st.session_state.article_url = url
        
        # Generate summaries
        if brief_btn:
            with st.spinner("Generating brief summary..."):
                brief_summary = summarize_text(article_text, "brief", models)
            
            st.markdown("###  Brief Summary")
            st.markdown(f'<div class="summary-box" style="font-size: 18px; font-weight: 500; line-height: 1.6; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 15px; box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);">{brief_summary}</div>', unsafe_allow_html=True)
        
        if oneline_btn:
            with st.spinner("Generating one-line summary..."):
                oneline_summary = summarize_text(article_text, "one-line", models)
            
            st.markdown("### One-Line Summary")
            st.markdown(f'<div class="summary-box" style="font-size: 20px; font-weight: 600; line-height: 1.5; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 15px; box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);">{oneline_summary}</div>', unsafe_allow_html=True)
    
    # RAG Section
    st.markdown("---")
    st.markdown("### Ask Questions About the Article")
    
    if st.session_state.article_text is None:
        st.info("💡 First load an article above to ask questions about it.")
    else:
        st.markdown(f"**Current Article:** {st.session_state.article_url}")
        
        # RAG input
        question = st.text_input(
            "Ask a question about the article",
            placeholder="What is the main topic discussed in this article?",
            help="Ask any question about the content of the loaded article"
        )
        
        if st.button("🔍 Get Answer", use_container_width=True):
            if not question:
                st.error("Please enter a question")
            else:
                with st.spinner("Retrieving and generating answer with Mistral 7B..."):
                    try:
                        answer = rag_answer(st.session_state.article_text, question)
                        st.markdown("### 🔍 RAG Answer")
                        st.markdown(f'<div class="summary-box" style="font-size: 18px; font-weight: 500; line-height: 1.6; padding: 2rem; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 15px; box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);">{answer}</div>', unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"RAG error: {e}")
if __name__ == "__main__":
    main()
