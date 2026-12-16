# Handwritten Notes to Digital Text Converter

A web application that converts photos or scans of handwritten notes into editable digital text. Users can upload an image, choose between EasyOCR or TrOCR recognition with optional OpenCV thresholding, edit the extracted text, and download it as a text file.

## Live Demo
https://handwritten-notes-to-digital-text-converter-uywjtxsphdpvvpomuk.streamlit.app/

## Screenshot
![Handwritten Notes to Digital Text Converter](assets/screenshot.jpg)

## Tech Stack
- Language: Python 3.10+
- Interface: Streamlit
- Image Processing: OpenCV, NumPy, Pillow
- OCR Engines: EasyOCR, Hugging Face Transformers (microsoft/trocr-base-handwritten), PyTorch

## Getting Started
1. Clone the repository:
   ```bash
   git clone https://github.com/israrkhan032997-cyber/Handwritten-Notes-To-Digital-Text-Converter.git
   cd Handwritten-Notes-To-Digital-Text-Converter
   ```
2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # macOS / Linux
   source venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the application:
   ```bash
   streamlit run app.py
   ```
   Internet access is required on the first run to download the OCR models locally.

## Environment Variables
None required. All OCR models run locally without API keys.
