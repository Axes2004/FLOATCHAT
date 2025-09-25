import xarray as xr
from langchain.chains import RetrievalQA
from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma

# --- Step 1: Load dataset ---
ds = xr.open_dataset("nodc_D1901290_249.nc")  # change filename if needed

print("\n📌 Dataset variables:")
print(list(ds.variables))

print("\n📌 Dataset data variables:")
print(list(ds.data_vars))

print("\n📌 Dataset coordinates:")
print(list(ds.coords))

# --- Step 2: Convert to DataFrame ---
df = ds.to_dataframe().reset_index()
print("\n✅ Converted NetCDF to DataFrame with columns:", df.columns.tolist())

# --- Step 3: Detect temperature & salinity columns automatically ---
temp_vars = [c for c in df.columns if "temp" in c.lower()]
sal_vars = [c for c in df.columns if "sal" in c.lower()]

print("\n🔎 Detected temperature variables:", temp_vars)
print("🔎 Detected salinity variables:", sal_vars)

if temp_vars and sal_vars:
    temp_col = temp_vars[0]
    sal_col = sal_vars[0]
    df = df.dropna(subset=[temp_col, sal_col])
    print(f"\n✅ Using {temp_col} and {sal_col} for cleaning")
else:
    raise ValueError("❌ Could not detect temperature/salinity fields in dataset")

# --- Step 4: Save to Parquet ---
df.to_parquet("argo.parquet", engine="pyarrow", index=False)
print("\n🎉 Done! NetCDF cleaned & saved to argo.parquet")


# --- Step 5: Setup Embeddings & ChromaDB ---
embeddings = OllamaEmbeddings(model="llama3")

chroma_db = Chroma(
    collection_name="argo_data",
    embedding_function=embeddings,
    persist_directory="chroma_store"
)

# --- Step 6: Insert Sample Data into Chroma ---
documents = []
for _, row in df.head(5).iterrows():  # limit to 5 rows for demo
    doc = f"""
    ARGO float at ({row.get('LATITUDE', 'NA')}, {row.get('LONGITUDE', 'NA')}),
    depth {row.get('DEPTH', 'NA')}m recorded temperature {row[temp_col]}
    and salinity {row[sal_col]}.
    """
    documents.append(doc)

chroma_db.add_texts(documents)
print("\n✅ Inserted ARGO rows into ChromaDB")


# --- Step 7: LLaMA-3 Chatbot (via Ollama) ---
llm = ChatOllama(model="llama3")

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=chroma_db.as_retriever(search_kwargs={"k": 3}),
    chain_type="stuff"
)

# --- Step 8: Ask a Question ---
user_query = "Tell me about ARGO floats with warm waters"
answer = qa_chain.run(user_query)

print("\n🤖 Chatbot:", answer)
