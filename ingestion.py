import os
from pathlib import Path
import pandas as pd
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from app_config import (
    DATA_RAW,
    INDEX_DIR,
    EMBEDDING_MODEL,
    OPENAI_API_KEY,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

def load_civic_dataframe() -> pd.DataFrame:
    df = pd.read_csv(DATA_RAW)
    cols = [c for c in df.columns if c.lower() in [
        "inspector",
        "district",
        "subdistrict",
        "permit_type",
        "facility_rating_status",
        "inspection_type",
        "dba",
        "street_address",
        "analysis_neighborhood",
        "supervisor_district",
        "inspection_date",
        "permit_number",
        "violation_count",
        "violation_codes"
    ]]
    if cols:
        df = df[cols]
    df = df.dropna(how="all")
    return df

def df_to_documents(df: pd.DataFrame):
    from langchain.schema import Document
    docs=[]
    for idx,row in df.iterrows():
        text_parts=[f"{col}: {row[col]}" for col in df.columns if pd.notna(row[col])]
        page_content="\n".join(text_parts)
        metadata={"source_row": int(idx)}
        docs.append(Document(page_content=page_content, metadata=metadata))
    return docs

def chunk_documents(docs):
    splitter=RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n","\n",". "," "],
    )
    return splitter.split_documents(docs)

def build_or_load_vectorstore():
    INDEX_DIR.mkdir(parents=True,exist_ok=True)
    index_path=INDEX_DIR/"faiss_index"

    if index_path.exists():
        embeddings=OpenAIEmbeddings(api_key=OPENAI_API_KEY, model=EMBEDDING_MODEL)
        vs=FAISS.load_local(str(index_path),embeddings,allow_dangerous_deserialization=True)
        return vs

    df=load_civic_dataframe()
    docs=df_to_documents(df)
    chunks=chunk_documents(docs)

    embeddings=OpenAIEmbeddings(api_key=OPENAI_API_KEY, model=EMBEDDING_MODEL)
    vs=FAISS.from_documents(chunks,embeddings)
    vs.save_local(str(index_path))
    return vs

if __name__=="__main__":
    vs=build_or_load_vectorstore()
    print("Vector store built with", vs.index.ntotal, "documents")
