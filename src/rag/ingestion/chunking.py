from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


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
