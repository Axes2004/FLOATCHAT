import xarray as xr
import pandas as pd
from langchain_community.llms import Ollama
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- Step 1: Data Loading & Filtering ---
DS_PATH = "nodc_D1901290_249.nc"
ds = xr.open_dataset(DS_PATH)
df = ds.to_dataframe().reset_index()

# Find temperature and salinity columns dynamically
temp_cols = [c for c in df.columns if "temp" in c.lower()]
sal_cols  = [c for c in df.columns if "sal" in c.lower()]
if not temp_cols or not sal_cols:
    raise ValueError("Could not detect temperature or salinity fields")

temp_col, sal_col = temp_cols[0], sal_cols[0]

# Filter data early to save memory
df = df.dropna(subset=[temp_col, sal_col]).head(100) # Limiting to 100 rows for efficiency

# --- Step 2: Lighter Model and Embedding Setup ---
# Use a lightweight embedding model
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Use a lightweight LLM
llm = ChatOllama(model="phi3")

# --- Step 3: Efficient Vector Store Creation ---
def create_documents(df, temp_col, sal_col):
    """
    Generator function to yield documents one by one.
    This is more memory-efficient than building a large list.
    """
    for _, row in df.iterrows():
        yield f"ARGO float at ({row.get('LATITUDE', 'NA')}, {row.get('LONGITUDE', 'NA')}), " \
              f"depth {row.get('DEPTH', 'NA')}m recorded temperature {row[temp_col]} and " \
              f"salinity {row[sal_col]}."

documents = list(create_documents(df, temp_col, sal_col))
vectorstore = DocArrayInMemorySearch.from_texts(documents, embeddings)
retriever = vectorstore.as_retriever()

# --- Step 4: Define RAG Chain ---
prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the question based only on the following context:
    {context}

    Question: {question}
    """
)

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt_template
    | llm
    | StrOutputParser()
)

# --- Step 5: Run Query ---
user_query = ("Are there any mention of Indian Ocean coordinates")
answer = rag_chain.invoke(user_query)

print("🤖 Chatbot reply:", answer)