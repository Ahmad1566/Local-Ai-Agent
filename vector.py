from langchain_ollama import OllamaEmbeddings
# Store and retrieve vector embeddings in a Chroma database
from langchain_chroma import Chroma
# Create Document objects from text and pass them to the vector store
from langchain_core.documents import Document
# Import the os module for environment variable management
import os
# Pandas is a library that we can use to easily read CSV files
import pandas as pd
# use the csv file to create a dataframe  // All the relevent data we bring in csv file
df = pd.read_csv("realistic_restaurant_reviews.csv")
# print the column names of the dataframe to verify they were read correctly
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

# specify location where we wanna store the vector database/embeddings
db_location = "./chrome_langchain_db"
# Check if the database already exists
add_documents = not os.path.exists(db_location)

# add the documents to the vector database if it doesn't exist we prepare all our data by converting it into document
if add_documents:
    documents = []
    ids = []
    # Loop through the dataframe and create Document objects for each review row by row
    for i, row in df.iterrows():
        document = Document(
            page_content=row["Title"] + " " + row["Review"],
            metadata={"rating": row["Rating"], "date": row["Date"]},
            id=str(i)
        )
        ids.append(str(i))
        documents.append(document)
# add this to the vector store
vector_store = Chroma(
    collection_name="restaurant_reviews",
    persist_directory=db_location,
    embedding_function=embeddings
)
# Persist the documents to the vector store if they were added
if add_documents:
    vector_store.add_documents(documents=documents, ids=ids)
# COnnecting LLM to vector database
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)