import streamlit as st
import fitz  # PyMuPDF
import re
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model, TaskType
import nltk
from nltk.tokenize import sent_tokenize
import os
import json
import torch
import requests
from datasets import Dataset
import tempfile
import zipfile

# Downloading required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    try:
        nltk.download('punkt')
    except Exception as e:
        st.error(f"Failed to download NLTK data: {e}")

def check_internet():
    """Check if internet connection is available"""
    try:
        requests.get("https://huggingface.co", timeout=3)
        return True
    except:
        return False

# Page configuration
st.set_page_config(
    page_title="Legal Document Simplifier",
    page_icon="⚖️",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #1f77b4;
        font-size: 2.5rem;
        margin-bottom: 2rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .stTextArea textarea {
        font-size: 14px;
        line-height: 1.5;
    }
    .stButton button {
        width: 100%;
        height: 3rem;
        font-size: 1.1rem;
        font-weight: bold;
    }
    .result-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .offline-warning {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    .training-section {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_summarizer():
    """Load the summarization pipeline once and cache it"""
    try:
        # Checking if model is already cached locally
        model_name = "sshleifer/distilbart-cnn-12-6"
        
        # Trying to load from cache first
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, local_files_only=True)
            return pipeline("summarization", model=model, tokenizer=tokenizer)
        except:
            # If not cached, downloading
            if not check_internet():
                st.error("No internet connection detected. The model needs to be downloaded first.")
                st.info("To use offline: 1) Connect to internet, 2) Run the app once, 3) Disconnect and run again.")
                return None
            
            return pipeline("summarization", model=model_name)
            
    except Exception as e:
        st.error(f"Failed to load model: {str(e)}")
        return None

def extract_text_from_pdf(pdf_file):
    """Extract text from uploaded PDF file"""
    try:
        doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text
    except Exception as e:
        st.error(f"Error reading PDF: {str(e)}")
        return None

def split_text_into_chunks(text, max_words=400):
    """Split text into chunks of specified word count"""
    # Cleaning the text
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Split into sentences first
    sentences = sent_tokenize(text)
    
    chunks = []
    current_chunk = []
    current_word_count = 0
    
    for sentence in sentences:
        sentence_words = len(sentence.split())
        
        if current_word_count + sentence_words <= max_words:
            current_chunk.append(sentence)
            current_word_count += sentence_words
        else:
            if current_chunk:
                chunks.append(' '.join(current_chunk))
            current_chunk = [sentence]
            current_word_count = sentence_words
    
    # Adding last chunk if it exists
    if current_chunk:
        chunks.append(' '.join(current_chunk))
    
    return chunks

def simplify_chunk(summarizer, chunk, max_length=150, min_length=50):
    """Simplify a single chunk using the summarization model"""
    try:
        # Ensuring chunk is not too long for the model
        if len(chunk.split()) > 1024:
            chunk = ' '.join(chunk.split()[:1024])
        
        result = summarizer(chunk, 
                          max_length=max_length, 
                          min_length=min_length, 
                          do_sample=False)
        return result[0]['summary_text']
    except Exception as e:
        st.error(f"Error processing chunk: {str(e)}")
        return chunk

def prepare_training_data(uploaded_file):
    """Prepare training data from uploaded JSON file"""
    try:
        data = json.load(uploaded_file)
        if isinstance(data, list):
            # List of dictionaries
            complex_texts = [item.get('complex', item.get('input', '')) for item in data]
            simple_texts = [item.get('simple', item.get('output', '')) for item in data]
        elif isinstance(data, dict):
            # Single dictionary or nested structure
            if 'data' in data:
                data = data['data']
            complex_texts = [item.get('complex', item.get('input', '')) for item in data]
            simple_texts = [item.get('simple', item.get('output', '')) for item in data]
        else:
            st.error("Invalid JSON format. Expected list of dictionaries or object with 'data' key.")
            return None
        
        # Filtering out empty entries
        valid_pairs = [(c, s) for c, s in zip(complex_texts, simple_texts) if c.strip() and s.strip()]
        
        if not valid_pairs:
            st.error("No valid training pairs found in the uploaded file.")
            return None
        
        return valid_pairs
    except Exception as e:
        st.error(f"Error processing training data: {str(e)}")
        return None

def train_model(training_data, epochs=3, learning_rate=5e-5):
    """Train the model using LoRA fine-tuning"""
    try:
        # Loading base model and tokenizer
        model_name = "sshleifer/distilbart-cnn-12-6"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        
        # Adding padding token if not present
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Prepare LoRA configuration
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM,
            inference_mode=False,
            r=16,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj"]
        )
        
        # Apply LoRA to model
        model = get_peft_model(model, lora_config)
        
        # Prepare dataset
        complex_texts, simple_texts = zip(*training_data)
        
        # Validate data
        if len(complex_texts) == 0 or len(simple_texts) == 0:
            raise ValueError("No valid training data found")
        
        # Filter out empty or very short texts
        valid_pairs = []
        for complex_text, simple_text in zip(complex_texts, simple_texts):
            if (isinstance(complex_text, str) and isinstance(simple_text, str) and
                len(complex_text.strip()) > 10 and len(simple_text.strip()) > 5):
                valid_pairs.append((complex_text.strip(), simple_text.strip()))
        
        if len(valid_pairs) == 0:
            raise ValueError("No valid training pairs found after filtering")
        
        complex_texts, simple_texts = zip(*valid_pairs)
        
        # Tokenize data
        def tokenize_function(examples):
            # Ensure inputs are strings and handle any non-string data
            complex_texts = [str(text) if text is not None else "" for text in examples["complex"]]
            simple_texts = [str(text) if text is not None else "" for text in examples["simple"]]
            
            # Tokenize inputs
            inputs = tokenizer(
                complex_texts, 
                truncation=True, 
                padding="max_length", 
                max_length=512,
                return_tensors=None
            )
            
            # Tokenize targets
            targets = tokenizer(
                simple_texts, 
                truncation=True, 
                padding="max_length", 
                max_length=128,
                return_tensors=None
            )
            
            # Set labels
            inputs["labels"] = targets["input_ids"]
            return inputs
        
        # Create dataset
        dataset_dict = {"complex": complex_texts, "simple": simple_texts}
        dataset = Dataset.from_dict(dataset_dict)
        
        # Print sample data
        st.write(f"Sample complex text: {complex_texts[0][:100]}...")
        st.write(f"Sample simple text: {simple_texts[0][:100]}...")
        
        tokenized_dataset = dataset.map(tokenize_function, batched=True, batch_size=8)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir="./legal_simplifier_model",
            num_train_epochs=epochs,
            per_device_train_batch_size=1,  # Very small batch size
            gradient_accumulation_steps=16,  # Increased for effective batch size
            learning_rate=learning_rate,
            warmup_steps=10,
            logging_steps=1,
            save_steps=50,
            save_strategy="epoch",
            load_best_model_at_end=False,
            remove_unused_columns=False,
            report_to=None,  # Disable wandb logging
            dataloader_pin_memory=False,  # Reduce memory usage
            fp16=False,  # Disable mixed precision
        )
        
        # Initialize trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset,
        )
        
        # Train the model
        trainer.train()
        
        # Save the model
        trainer.save_model()
        tokenizer.save_pretrained("./legal_simplifier_model")
        
        return True
        
    except Exception as e:
        st.error(f"Training failed: {str(e)}")
        return False

def main():
    # Header
    st.markdown('<h1 class="main-header">Legal Document Simplifier</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Transform complex legal documents into plain English</p>', unsafe_allow_html=True)
    
    # Initialize the summarizer
    with st.spinner("Loading AI model..."):
        summarizer = load_summarizer()
    
    if summarizer is None:
        st.warning("Model loading failed. Please check your internet connection or ensure the model is downloaded.")
        return
    
    # Create tabs for different functionalities
    tab1, tab2 = st.tabs(["Simplify Documents", "Train Model"])
    
    with tab1:
        # Input section
        st.markdown("### Document Input")
        
        # Input method selection
        input_method = st.radio(
            "Choose input method:",
            ["Text Input", "PDF Upload"],
            horizontal=True
        )
        
        document_text = ""
        
        if input_method == "Text Input":
            document_text = st.text_area(
                "Enter your legal document text:",
                height=300,
                placeholder="Paste your legal document here..."
            )
        else:
            uploaded_file = st.file_uploader(
                "Upload a PDF file:",
                type=['pdf'],
                help="Upload a PDF file containing the legal document"
            )
            
            if uploaded_file is not None:
                with st.spinner("Extracting text from PDF..."):
                    document_text = extract_text_from_pdf(uploaded_file)
                
                if document_text:
                    st.success("PDF text extracted successfully!")
                    st.text_area(
                        "Extracted text (you can edit if needed):",
                        value=document_text,
                        height=200
                    )
        
        # Process button
        if st.button("Simplify Document", type="primary"):
            if not document_text.strip():
                st.error("Please provide some text to simplify.")
                return
            
            # Split text into chunks
            with st.spinner("Splitting document into manageable chunks..."):
                chunks = split_text_into_chunks(document_text)
                st.info(f"Document split into {len(chunks)} chunks")
            
            # Process each chunk
            simplified_chunks = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, chunk in enumerate(chunks):
                status_text.text(f"Processing chunk {i+1}/{len(chunks)}...")
                
                simplified_chunk = simplify_chunk(summarizer, chunk)
                simplified_chunks.append(simplified_chunk)
                
                progress_bar.progress((i + 1) / len(chunks))
            
            # Combine simplified chunks
            final_result = " ".join(simplified_chunks)
            
            # Display results
            st.markdown("### Simplified Document")
            st.markdown('<div class="result-box">', unsafe_allow_html=True)
            st.write(final_result)
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Download option
            st.download_button(
                label="Download Simplified Document",
                data=final_result,
                file_name="simplified_legal_document.txt",
                mime="text/plain"
            )
            
            # Statistics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Original Words", len(document_text.split()))
            with col2:
                st.metric("Simplified Words", len(final_result.split()))
            with col3:
                reduction = round((1 - len(final_result.split()) / len(document_text.split())) * 100, 1)
                st.metric("Reduction", f"{reduction}%")
    
    with tab2:
        st.markdown("### Train Your Own Model")
        st.markdown("""
        <div class="training-section">
        <h4>Training Instructions:</h4>
        <ul>
        <li>Upload a JSON file with training data</li>
        <li>Each entry should have 'complex' and 'simple' fields</li>
        <li>Minimum 50 examples recommended</li>
        <li>Training takes 10-30 minutes depending on data size</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)
        
        # Training data upload
        uploaded_training_data = st.file_uploader(
            "Upload training data (JSON format):",
            type=['json'],
            help="Upload a JSON file with complex/simple text pairs"
        )
        
        if uploaded_training_data is not None:
            training_data = prepare_training_data(uploaded_training_data)
            
            if training_data:
                st.success(f"Loaded {len(training_data)} training examples")
                
                # Show sample data
                with st.expander("View Sample Training Data"):
                    for i, (complex_text, simple_text) in enumerate(training_data[:3]):
                        st.write(f"**Example {i+1}:**")
                        st.write(f"**Complex:** {complex_text[:100]}...")
                        st.write(f"**Simple:** {simple_text[:100]}...")
                        st.write("---")
                
                # Training parameters
                col1, col2 = st.columns(2)
                with col1:
                    epochs = st.slider("Training Epochs", 1, 10, 3)
                with col2:
                    learning_rate = st.selectbox(
                        "Learning Rate",
                        [1e-5, 2e-5, 5e-5, 1e-4],
                        index=2
                    )
                
                # Start training
                if st.button("Start Training", type="primary"):
                    with st.spinner("Training model... This may take 10-30 minutes."):
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        # Train the actual model
                        success = train_model(training_data, epochs, learning_rate)
                        
                        if success:
                            st.success("Model training completed successfully!")
                            st.info("The trained model has been saved and can now be used for inference.")
                        else:
                            st.error("Training failed. Please check the error messages above.")
            else:
                st.error("Failed to load training data. Please check the file format.")

if __name__ == "__main__":
    main() 