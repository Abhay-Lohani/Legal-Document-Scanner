# Legal Document Simplifier

A Streamlit web application that simplifies complex legal documents into plain English using AI-powered text summarization.

## Features

- **Text Input**: Paste legal documents directly into a large text area
- **PDF Upload**: Upload PDF files and extract text automatically
- **Smart Chunking**: Automatically splits long documents into manageable chunks (300-500 words)
- **AI Simplification**: Uses Hugging Face's `distilbart-cnn-12-6` model for text summarization
- **Progress Tracking**: Real-time progress indicators during processing
- **Download Results**: Save simplified documents as text files
- **Statistics**: View word count reduction and processing metrics

## Installation

1. **Install Python dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

   Or install manually:

   ```bash
   pip install streamlit transformers sentencepiece PyMuPDF nltk torch
   ```

2. **Run the application:**

   ```bash
   streamlit run app.py
   ```

3. **Open your browser** and navigate to the URL shown in the terminal (usually `http://localhost:8501`)

## Usage

1. **Choose Input Method:**

   - **Text Input**: Paste your legal document directly into the text area
   - **PDF Upload**: Upload a PDF file containing the legal document

2. **Process Document:**

   - Click the "Simplify Document" button
   - Watch the progress as the document is split into chunks and processed

3. **View Results:**
   - The simplified document appears below the input
   - Download the result as a text file
   - View statistics showing word count reduction

## Technical Details

- **Model**: Uses `sshleifer/distilbart-cnn-12-6` for text summarization
- **Chunking**: Splits documents into 400-word chunks using NLTK sentence tokenization
- **Processing**: Each chunk is simplified with a maximum length of 150 words and minimum of 50 words
- **UI**: Clean, centered layout with custom CSS styling

## Requirements

- Python 3.7+
- Internet connection (for downloading the AI model on first run)
- Sufficient RAM for model loading (recommended: 4GB+)

## Troubleshooting

- **Model Download**: The first run may take longer as it downloads the AI model
- **Memory Issues**: If you encounter memory errors, try processing shorter documents
- **PDF Issues**: Ensure PDF files are not password-protected and contain extractable text

## License

This project is open source and available under the MIT License.
