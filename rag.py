import os
import time
from pinecone import Pinecone, ServerlessSpec
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import PyPDFDirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
import logging
from pathlib import Path
from dotenv import load_dotenv


def get_pinecone_client() -> Pinecone:
    load_dotenv()
    return Pinecone(api_key=os.environ.get("PINECONE_API_KEY"))


def get_vector_store(index_name="nalvar"):
    pinecone = get_pinecone_client()
    open_api_key = os.environ.get("OPENAI_API_KEY")

    index = pinecone.Index(index_name)

    # model_name = "BAAI/bge-large-en-v1.5"
    # model_kwargs = {"device": "cpu"}
    # encode_kwargs = {"normalize_beddings": True}
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large", api_key=open_api_key)


    return PineconeVectorStore(index=index, embedding=embeddings)

def initialize_vector_store(data_source : str, index_name : str, is_directory : bool = False):

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    pinecone = get_pinecone_client()
    open_api_key = os.environ.get("OPENAI_API_KEY")


    existing_indices = [index["name"] for index in pinecone.list_indexes()]
    # if existing_indices:
    #     pinecone.delete_index(name=index_name, timeout=1)

    if index_name not in existing_indices:
        pinecone.create_index(
            name=index_name,
            dimension=3072,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws",region="us-east-1")
        )

        while not pinecone.describe_index(index_name).status["ready"]:
            time.sleep(1)



    index = pinecone.Index(index_name)

    # model_name = "BAAI/bge-large-en-v1.5"
    # model_kwargs= {"device":"cpu"}
    # encode_kwargs = {"normalize_embeddings": True}

    embeddings = OpenAIEmbeddings(model="text-embedding-3-large", api_key=open_api_key)

    vector_store = PineconeVectorStore(index=index, embedding=embeddings)


    data_path = Path(data_source)
    if is_directory:
        loader = PyPDFDirectoryLoader(data_path)
    else:
        loader = PyPDFLoader(str(data_path))
    documents = loader.load()
    pdf_count = len(set(doc.metadata["source"] for doc in documents))
    logger.info(f"Loaded {pdf_count} PDF(s) with {len(documents)} page(s)")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=3000,chunk_overlap=400, separators=["\n\n", "\n", " ", ""],add_start_index=True)

    splits = text_splitter.split_documents(documents=documents)
    logger.info(f"Created {len(splits)} splits")


    vector_store.add_documents(splits)
    logger.info("Added documents to vector store")

    return vector_store


def list_vectors(index_name : str, include_text : bool = False):
    pinecone = get_pinecone_client()
    index = pinecone.Index(index_name)

    results = index.list_paginated(prefix="", limit=100)
    all_ids = [v.id for v in results.vectors]

    while results.pagination and results.pagination.next:
        results = index.list_paginated(prefix="", limit=100, pagination_token=results.pagination.next)
        all_ids.extend(v.id for v in results.vectors)

    if not all_ids:
        print(f"No vectors found in index '{index_name}'.")
        return

    print(f"Found {len(all_ids)} vector(s) in index '{index_name}'.\n")

    batch_size = 100
    for i in range(0, len(all_ids), batch_size):
        batch = all_ids[i:i + batch_size]
        fetched = index.fetch(ids=batch)
        for vec_id, vector in fetched.vectors.items():
            metadata = vector.metadata or {}
            print(f"  ID: {vec_id}")
            for key, value in metadata.items():
                if key == "text" and not include_text:
                    continue
                print(f"    {key}: {value}")
            print()


def delete_vector_store(index_name : str):
    pinecone = get_pinecone_client()

    existing_indices = [index["name"] for index in pinecone.list_indexes()]

    if index_name not in existing_indices:
        print(f"Index '{index_name}' does not exist.")
    else:
        pinecone.delete_index(index_name)
        print(f"Index '{index_name}' deleted successfully.")

