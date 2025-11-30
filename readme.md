# YouTube Video Chat

A Python application that allows you to chat with YouTube videos using AI. The application extracts transcripts from YouTube videos, processes them using RAG (Retrieval-Augmented Generation), and enables interactive Q&A sessions powered by Google's Gemini AI.

## Features

- **Multi-format URL Support**: Works with both `youtube.com` and `youtu.be` URL formats
- **Multi-language Transcripts**: Automatically detects and fetches available transcripts in English, Hindi, or any other available language
- **Intelligent Text Processing**: Splits long transcripts into manageable chunks for better processing
- **Vector-based Search**: Uses FAISS for efficient similarity search across video content
- **AI-powered Responses**: Leverages Google's Gemini 2.5 Flash model for accurate, context-aware answers
- **RAG Architecture**: Implements Retrieval-Augmented Generation for precise responses based on video content

## Prerequisites

- Python 3.8 or higher
- Google AI API key (for Gemini integration)
- Internet connection for YouTube transcript fetching

## Installation

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd YT_Vid_Chat
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv ytrag
   source ytrag/bin/activate  # On Windows: ytrag\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r req.txt
   ```

4. **Set up environment variables**:
   Create a `.env` file in the project root and add your Google AI API key:
   ```
   GOOGLE_API_KEY=your_google_ai_api_key_here
   ```

## Usage

1. **Run the application**:
   ```bash
   python main.py
   ```

2. **Enter a YouTube URL** when prompted:
   - Standard format: `https://www.youtube.com/watch?v=VIDEO_ID`
   - Short format: `https://youtu.be/VIDEO_ID`

3. **Ask questions** about the video content and get AI-powered responses based on the transcript.

## How It Works

### 1. Document Ingestion
- Extracts video ID from YouTube URL
- Fetches transcript using YouTube Transcript API
- Handles multiple languages (English → Hindi → Any available)

### 2. Text Processing
- Splits transcript into chunks (1000 characters with 200 character overlap)
- Creates document objects for vector processing

### 3. Vector Store Creation
- Generates embeddings using Google's text-embedding-004 model
- Stores in FAISS vector database for efficient retrieval

### 4. Question Answering
- Retrieves most relevant transcript segments (top 3)
- Constructs context-aware prompts
- Generates responses using Gemini 2.5 Flash model

## Architecture

```
YouTube URL → Transcript Extraction → Text Splitting → Vector Embeddings → FAISS Store
                                                                              ↓
User Question → Similarity Search → Context Retrieval → Prompt Generation → AI Response
```

## Dependencies

- **langchain**: Core framework for LLM applications
- **langchain-google-genai**: Google AI integration
- **faiss-cpu**: Vector similarity search
- **youtube-transcript-api**: YouTube transcript extraction
- **python-dotenv**: Environment variable management

## Error Handling

The application includes robust error handling for:
- Invalid YouTube URLs
- Videos without transcripts
- Network connectivity issues
- API rate limiting
- Unsupported video formats

## Limitations

- Requires videos to have available transcripts (auto-generated or manual)
- Quality depends on transcript accuracy
- Response accuracy limited to video content only
- Requires active internet connection

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is open source. Please check the license file for details.

## Troubleshooting

### Common Issues

1. **ModuleNotFoundError**: Ensure all dependencies are installed in the virtual environment
2. **API Key Issues**: Verify your Google AI API key is correctly set in the `.env` file
3. **No Transcripts Available**: Try different videos or check if transcripts are disabled
4. **Network Errors**: Check internet connection and firewall settings

### Support

For issues and questions, please create an issue in the repository or contact the maintainers.