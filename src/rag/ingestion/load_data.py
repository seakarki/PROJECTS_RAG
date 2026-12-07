import pandas as pd
import os, sys, glob,json,hashlib
from pathlib import Path
from docling.document_converter import DocumentConverter
# Initialize once
converter = DocumentConverter()

# from docling.document_converter import (
#     DocumentConverter,
#     PdfFormatOption
# )

# from docling.datamodel.base_models import InputFormat
# from docling.datamodel.pipeline_options import (
#     PdfPipelineOptions,
#     EasyOcrOptions
# )

# pipeline_options = PdfPipelineOptions()

# pipeline_options.do_ocr = True
# pipeline_options.ocr_options = EasyOcrOptions()

# converter = DocumentConverter(
#     format_options={
#         InputFormat.PDF: PdfFormatOption(
#             pipeline_options=pipeline_options
#         )
#     }
# )

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
print(f"\nBase directory: {BASE_DIR}\n")


##########  load all the pdf ###########################################
pdf_dir = Path(BASE_DIR /'data')

######################################################################################

###########################################

# file.read(1024 * 1024) reads 1 MB.
# b"" indicates the end of the file.

def calculate_file_hash(file_path: Path ) -> str:
    """Calculate SHA-256 hash of a PDF file."""
    if not file_path.exists():
        raise FileNotFoundError(f'file path not exists {file_path}')

    if not file_path.is_file():
        raise ValueError(f'path is not a file {file_path}')

    sha256 = hashlib.sha256()
    with file_path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 *1024),b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def validate_extracted_text(text:str) -> bool:
    "Check Wheather the extracted text is validate or not"

    if not text:
        return False
    text = text.strip()

    if len(text) < 50:
        return False
    return True

def delete_removed_documents(pdf_dir:Path,vector_store):
    """Delete documents from Qdrant that no longer exist locally."""
    # Get all files currently in the local data folder
    local_sources= {
     str(file.resolve())   for file in pdf_dir.rglob("*") if file.is_file() and file.suffix.lower() in {".pdf",".txt"}
    }
    # Get all document sources stored in Qdrant
    stored_sources = vector_store.get_all_document_sources()

    # Find files that exist in Qdrant but not locally
    removed_sources = stored_sources - local_sources

    for source in removed_sources:
        old_hash = vector_store.get_document_hash(source)

        if old_hash:
            vector_store.delete_document(old_hash)
            print(f"Removed deleted document: {source}")
        if not removed_sources:
            print("No removed documents found.")

def load_documents(pdf_dir:Path,vector_store) -> list[dict]:
    "Load the pdf from the folder using docling"
    if not pdf_dir.exists():
        raise FileNotFoundError(f'Folder PDF  doesnot exist: {pdf_dir}')

    file_list = [file for file in pdf_dir.rglob('*') if file.is_file() and file.suffix.lower() in {'.pdf','.txt'}]
    documents = []
    # Remember processed PDF hashes
    processed_hash = set()

    for file  in file_list:
        try:
            # step 1 calulcate pdf hash
            file_hash = calculate_file_hash(file)

            source = str(file.resolve())

            # Check whether this exact PDF version already exists
            if vector_store.document_exists(file_hash):
                print(f"Already exists in Qdrant. Skipping: {file.name}")
                continue

            # Step 2: Check for duplicates
            if file_hash in processed_hash:
                print(f"Duplicate skipped: {file.name}")
                continue

            # Step 3: Remember this hash
            processed_hash.add(file_hash)

            # Find the previous version of this PDF
            old_hash = vector_store.get_document_hash(source)

            if old_hash:
                print(f"Updated PDF detected: {file.name}")

                # # Delete chunks belonging to the previous version
                # vector_store.delete_document(old_hash)

            # Handle TXT files
            if file.suffix.lower() == '.txt':
                text = file.read_text(encoding='utf-8')
                if not validate_extracted_text(text):
                    print(f"Invalid or empty TXT file: {file.name}")
                    continue
                documents.append({
                    'content':text,
                    'metadata':{
                        'source':str(file.resolve()),
                        'name':file.name,
                        'page':1,
                        'file_hash':file_hash,
                        'old_hash':old_hash
                    }
                })
                print(f"TXT loaded: {file.name}")
                continue


            results = converter.convert(str(file))
            # markdown = results.document.export_to_markdown()
            docs = results.document
            page_content = {}
            for item, level in docs.iterate_items():
                page_no = item.prov[0].page_no if item.prov[0] else None
                if page_no is None:
                    continue
                text = item.text if hasattr(item,"text") else ""
                if text:
                    page_content.setdefault(page_no,[]).append(text)
            for page_no ,text in page_content.items():
                page_text = "\n".join(text)

                # print(f"\nPage: {page_no}")
                # print(f"Characters: {len(page_text)}")
                # print(page_text[:300])

                if not validate_extracted_text(page_text):
                    print(f'Poor Extraction file {file.name}, page {page_no}')
                    continue
                documents.append({
                    'content':page_text,
                    'metadata':{
                        'source':str(file.resolve()),
                        'name':str(file),
                        'page':page_no,
                        'file_hash':file_hash,
                        'old_hash':old_hash

                    }
                })
                print('Pdf Loaded Success!!!')
        except Exception as e:
            print(f'Failed: {file.name}: {e}')


    return documents










#############TEST #########################
# result = load_pdf(pdf_dir)
# print(json.dumps(result,indent = 4,ensure_ascii=False))
###########################################
