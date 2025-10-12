# 📰 NewsIQ

A powerful Streamlit application that provides AI-powered summarization of news articles with both brief and one-line summary options, plus RAG (Retrieval-Augmented Generation) functionality for question-answering.

## ✨ Features

### Current Features
- **📝 Brief Summary**: Detailed summaries (80-128 words) using `Rythmbounvy/bart_base_cnn_20k`
- **⚡ One-Line Summary**: Concise summaries (10-30 words) using `facebook/bart-large-xsum`
- **📄 Article Extraction**: Automatic text extraction from news article URLs using Newspaper3k
- **🎨 Modern UI**: Beautiful, responsive single-page interface with gradient styling
- **🤖 RAG Questions**: Ask questions about article content using Mistral 7B via Ollama
- **🔍 Semantic Search**: Vector-based document retrieval with ChromaDB
- **💬 Conversational AI**: Context-aware question answering with relevant context

## 📸 Screenshots

### Main Interface
![NewsIQ Main Interface](images/ui.png)

### Brief Summary Example
![Brief Summary](images/brief.png)

### One Line Summary Example
![Brief Summary](images/oneline.png)

### RAG Question-Answering
![RAG Q&A](images/rag.png)


## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- Internet connection (for model downloads)
- **Ollama** (for RAG functionality)

### Installation

1. **Install Ollama** (Required for RAG functionality)
   ```bash
   # Install Ollama from https://ollama.ai
   # Then pull the Mistral model:
   ollama pull mistral:7b-instruct-q4_K_M
   ```

2. **Start Ollama service**
   ```bash
   ollama serve
   ```

3. **Clone or download the project**
   ```bash
   cd mini
   ```

4. **Create virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

5. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

6. **Run the application**
   ```bash
   streamlit run app.py
   ```

7. **Open your browser**
   - The app will automatically open at `http://localhost:8501`
   - If it doesn't open automatically, copy the URL from the terminal

## 📖 Usage Guide

### Single-Page Interface
The application provides all functionality on one page for convenience:

1. **Article Summarization**
   - Enter a news article URL in the input field
   - Click either:
     - **📝 Generate Brief Summary** for detailed summaries (80-128 words)
     - **⚡ Generate One-Line Summary** for concise summaries (10-30 words)
   - View the generated summary in a styled box

2. **RAG Question-Answering**
   - After loading an article, scroll down to the RAG section
   - Ask questions about the article content in the question input field
   - Click **🔍 Get Answer** to get AI-powered responses
   - Answers are generated using Mistral 7B with relevant context from the article

### Features Overview
- **Automatic Article Extraction**: Uses Newspaper3k to extract clean text from URLs
- **Dual Summarization**: Choose between brief or one-line summaries
- **Context-Aware Q&A**: Ask specific questions about article content
- **Vector Search**: RAG uses semantic search to find relevant text chunks
- **Modern UI**: Beautiful gradient styling with responsive design

## 🛠️ Technical Details

### Models Used
- **Brief Summary**: `Rythmbounvy/bart_base_cnn_20k`
  - Optimized for news article summarization
  - Generates 40-128 word summaries
  - Fine-tuned on CNN/DailyMail dataset

- **One-Line Summary**: `facebook/bart-large-xsum`
  - State-of-the-art abstractive summarization
  - Generates 10-30 word summaries
  - Pre-trained on XSum dataset

### Dependencies
- **Streamlit**: Web application framework
- **Transformers**: Hugging Face model library
- **PyTorch**: Deep learning framework
- **Newspaper3k**: Article text extraction
- **LangChain**: RAG pipeline and text processing
- **ChromaDB**: Vector database for embeddings
- **Sentence Transformers**: Text embeddings
- **Requests**: HTTP library for web requests
- **Ollama**: Local LLM inference (external service)

### Performance Notes
- Models are cached after first load for faster subsequent use
- Article extraction may take 5-10 seconds depending on URL
- Summary generation typically takes 10-30 seconds
- RAG answers take 5-15 seconds depending on question complexity
- First run will download models (~1-2GB total)
- Ollama model (mistral:7b-instruct-q4_K_M) requires ~4GB RAM

## 🔧 Configuration

### Model Parameters
The summarization models use the following parameters:

**Brief Summary:**
- Min length: 80 words
- Max length: 128 words
- Temperature: 0.6
- Top-p: 0.9
- Repetition penalty: 1.2
- Length penalty: 0.6

**One-Line Summary:**
- Min length: 10 words
- Max length: 30 words
- Temperature: 0.7
- Top-p: 0.9
- Repetition penalty: 1.2
- Length penalty: 1.0

## 🚧 Future Development

### Planned Enhancements
- **Conversation History**: Save and manage previous Q&A sessions
- **Source Citations**: Show which parts of the article were used for answers
- **Batch Processing**: Process multiple articles at once
- **Export Features**: Save summaries and Q&A to PDF/Word
- **Custom Models**: Interface for fine-tuning and using custom models
- **API Endpoints**: REST API for programmatic access
- **Advanced RAG**: Support for multiple document types and formats

## 🐛 Troubleshooting

### Common Issues

**Model Loading Errors:**
- Ensure stable internet connection
- Check available disk space (models require ~2GB)
- Try restarting the application

**Article Extraction Failures:**
- Verify the URL is accessible
- Some news sites may block automated access
- Try a different article URL

**RAG Not Working:**
- Ensure Ollama is running: `ollama serve`
- Check if Mistral model is installed: `ollama list`
- Install model if missing: `ollama pull mistral:7b-instruct-q4_K_M`
- Verify Ollama is accessible at `http://localhost:11434`

**Memory Issues:**
- Close other applications to free up RAM
- Ollama requires ~4GB RAM for Mistral 7B
- Consider using a smaller model if memory is limited
- Restart the application if memory usage is high

## 📄 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## 📞 Support

For questions or support, please open an issue in the project repository.
