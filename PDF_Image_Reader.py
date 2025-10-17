import os
import easyocr
from pdf2image import convert_from_path
import numpy as np
from PIL import Image

reader = easyocr.Reader(['en', 'hi'])

def ocr_from_image(image_path):
    print(f"Performing OCR on image: {image_path}")
    results = reader.readtext(image_path)

    for(bbox, text, prob) in results:
        print(f"Detected text: {text}, Confidence: {prob :.2f}")

    return results

def ocr_from_pdf(pdf_path):
    print(f"\n -- Processing PDF : {pdf_path} -- \n")

    try: 
        images = convert_from_path(pdf_path)
    except Exception as e:
        print(f"Error converting PDF : {e}")

    all_results = {}

    for i, image in enumerate(images):
        print(f"-- Processing Page {i+1} --")
        image_np = np.array(image)
        results = reader.readtext(image_np)
        all_results[i+1] = results 

        for(bbox, text, prob) in results : 
            print(f'Detected text : {text} (Confidence : {prob: .2f})')

    return all_results

path = "/Users/paramparikh/Documents/Aimcat/AIMCAT 2018/aimcat2.pdf"
ext = os.path.splitext(path)[1].lower()
print(f"Verifying file at path: {path}")

if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
    print(f"Extracting data from image file")
    ocr_from_image(path)
elif ext == '.pdf':
    print(f"Extracting data from PDF file")
    ocr_from_pdf(path)
else:
    print("Unsupported file format. Please provide an image or PDF file.")
