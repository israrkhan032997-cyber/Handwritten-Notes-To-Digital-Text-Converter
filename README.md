# Handwritten Notes to Digital Text Converter

Upload a handwritten image, extract its text with EasyOCR, copy it, download it, or find it saved in `outputs/text_files/`.

**Stack:** Python 3.10+, OpenCV, EasyOCR, NumPy, Streamlit

## Run
```bash
cd project_root
python -m venv venv
venv\Scripts\activate          # Windows (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
Internet is needed on the first run to download the EasyOCR model (about 100 MB).

## Workflow
Load image → grayscale → resize → noise reduction → thresholding → EasyOCR → clean text → save → display

## Modules
| Module | Location |
|---|---|
| Image preprocessing | `utils/image_utils.py` |
| OCR, text cleaning, output handling | `utils/ocr_utils.py` |
| User interface | `app.py` |

## Dataset
Download the IAM handwriting dataset from Kaggle, pick 5–10 clear images and put them in `dataset/input_images/`.
Type the correct text of each into `dataset/output_text/<image name>.txt` to compare accuracy.
Logs are written to `outputs/logs/app.log`.

## Limitations
EasyOCR is mainly trained on printed text. For handwriting choose **TrOCR** in the sidebar: a free pretrained model that runs locally (large first-run download, slower on CPU). It is an addition to the required tech stack. No engine is error free, so check the text. English only.
