import os
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (DirectoryLoader, PyPDFLoader, TextLoader, Docx2txtLoader)

class Chunker:
    def __init__(self):
        pass
    def recursiveoverlap(self,documents):

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100
        )

        chunks = text_splitter.split_documents(documents)
        print("chunking created...")
        return chunks
