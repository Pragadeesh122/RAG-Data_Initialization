import os
import time
from pinecone import Pinecone, ServerlessSpec
from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
import logging
from dotenv import load_dotenv


def get_vector_store():
    load_dotenv()
    pinecone_api_key = os.environ.get("PINECONE_API_KEY")
    pinecone = Pinecone(api_key=pinecone_api_key)
    open_api_key = os.environ.get("OPEN_API_KEY")
    
    index_name = "nalvar"
    index = pinecone.Index(index_name)
    
    # model_name = "BAAI/bge-large-en-v1.5"
    # model_kwargs = {"device": "cpu"}
    # encode_kwargs = {"normalize_beddings": True}
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large", api_key=open_api_key)

    
    return PineconeVectorStore(index=index, embedding=embeddings)

def initialize_vector_store():

    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    load_dotenv()

    pinecone_api_key = os.environ.get("PINECONE_API_KEY")

    pinecone = Pinecone(api_key=pinecone_api_key)
    open_api_key = os.environ.get("OPEN_API_KEY")


    index_name = "nalvar"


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


    pdf_directory = "./nalvar_data"
    loader = PyPDFDirectoryLoader(pdf_directory)
    documents = loader.load()
    logger.info(f"Loaded {len(documents)} PDFs")

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=3000,chunk_overlap=400, separators=["\n\n", "\n", " ", ""],add_start_index=True)

    splits = text_splitter.split_documents(documents=documents)
    logger.info(f"Created {len(splits)} splits")


    vector_store.add_documents(splits)
    logger.info("Added documents to vector store")

    return vector_store


