import os
import easyocr
from pdf2image import convert_from_path
import numpy as np
from langchain_openai import ChatOpenAI
from langchain.chains.summarize import load_summarize_chain 
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from dotenv import load_dotenv
load_dotenv()   



reader = easyocr.Reader(['en', 'hi'])

def ocr_from_image(image_path):
    print(f"Extracting text from Image")
    results = reader.readtext(image_path, detail = 0) # readtext returns list of tuples (bounding box, text, probability), adding detail=0 returns only text list
    return results

def ocr_from_pdf(pdf_path):
    print(f"\n -- Processing PDF -- \n")

    try: 
        images = convert_from_path(pdf_path) # Convert PDF to list of images, as easyocr works on images
    except Exception as e:
        print(f"Error converting PDF : {e}")

    all_results = {}

    for i, image in enumerate(images):
        print(f"-- Processing Page {i+1} --")
        image_np = np.array(image)
        results = reader.readtext(image_np, detail = 0)
        all_results[i+1] = results 
    return all_results

path = "/Users/paramparikh/Downloads/Maximizer - DILR 3.pdf"
ext = os.path.splitext(path)[1].lower()
print(f"Verifying file at path: {path}")

if ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
    print(f"Extracting data from image file")
    text_results = ocr_from_image(path)
elif ext == '.pdf':
    text_results = ocr_from_pdf(path)
else:
    print("Unsupported file format. Please provide an image or PDF file.")

text = " ".join(text_results[1])

llm = ChatOpenAI(model_name = "gpt-3.5-turbo", temperature = 0.2) # initialize the LLM
splliter = RecursiveCharacterTextSplitter(chunk_size = 50, chunk_overlap = 10) # initialize text splitter logic
docs = splliter.create_documents(texts = [text]) # executes the splitting logic
chain = load_summarize_chain(llm, chain_type = "map_reduce") # initialize the summarization chain with map reduce strategy for large text to fit in context window 
summary = chain.invoke({"input_documents" : docs}) # execute the chain

print(f"{ summary['output_text']}")
