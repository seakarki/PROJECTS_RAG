from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pathlib import Path
import sys

# BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
# # print(f"\nBase directory: {BASE_DIR}\n")

# ##########  load all the pdf ###########################################
# pdf_dir = Path(BASE_DIR /'data')

def chunk_documents(documents:list[Document])-> list[Document]:
    "Chunk the documents"
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size =  500,chunk_overlap = 100,
        length_function=len,
        separators=[
            "\n\n",  # Paragraph
            "\n",    # New line
            ". ",    # Sentence
            " ",     # Word
            ""       # Individual characters
        ]
    )
    chunks = text_splitter.split_documents(documents)
    return chunks















##############################################
# Step 1: Load PDFs
# result = load_pdf(pdf_dir)
# Step 2: Convert dictionaries into Documents
# docs = [Document(page_content=item['content'],
#                  metadata =item['metadata']) for item in result]
############################################################################################

# Step 3: Chunk documents
# chunks = chunk_documents(docs)

# Step 4: Inspect chunks
# print(f'Total documents: {len(docs)}')
# print(f'Total Chunks: {len(chunks)}')

# for i , chunk in enumerate(chunks):
#     print(f'\nChunk: {i}')
#     print(f"Content length: {len(chunk.page_content)}")
#     print(f"Metadata: {chunk.metadata}")
#     print(f"Content: {chunk.page_content}")

############################################################################################
