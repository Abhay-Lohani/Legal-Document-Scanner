# Installation Guide

## Quick Start

### Option 1: One-Command Installation (Recommended)

```bash
# Download and extract the project
# Then run:
python run.py
```

This will automatically:

- Install all required packages
- Download NLTK data
- Launch the app in your browser

### Option 2: Manual Installation

1. **Install Python 3.7+** if not already installed
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the app:**
   ```bash
   python run.py
   ```

## System Requirements

- **Python**: 3.7 or higher
- **RAM**: 4GB minimum (8GB recommended)
- **Storage**: 2GB free space for models
- **Internet**: Required for first run (model download)

## First Run

The first time you run the app:

1. It will download the AI model (~500MB)
2. Download NLTK sentence tokenizer data
3. This may take 5-10 minutes depending on your internet speed

## Offline Usage

After the first run:

- All models are cached locally
- The app can run completely offline
- No internet connection required

## Troubleshooting

### Common Issues

**"Module not found" errors:**

```bash
pip install -r requirements.txt
```

**Memory errors:**

- Close other applications
- Try processing shorter documents
- Restart the app

**Model download fails:**

- Check internet connection
- Try running again
- Clear cache: `rm -rf ~/.cache/huggingface`

**Port already in use:**

```bash
python run.py --port 8502
```

## Advanced Usage

### Install only dependencies:

```bash
python run.py --install
```

### Download only NLTK data:

```bash
python run.py --download
```

### Run on different port:

```bash
python run.py --port 8502
```

## File Structure

```
legal-document-simplifier/
├── app.py                 # Main application
├── run.py                 # Easy run script
├── requirements.txt       # Python dependencies
├── setup.py              # Package setup
├── README.md             # Project documentation
├── INSTALL.md            # This file
├── sample_training_data.json  # Sample training data
└── .gitignore            # Git ignore file
```

## Support

If you encounter issues:

1. Check this installation guide
2. Review the README.md file
3. Ensure you have Python 3.7+
4. Try running with `python run.py --install` first
