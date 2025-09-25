import ast
import streamlit as st
import plotly.express as px
import pandas as pd
import tempfile
import playsound
from gtts import gTTS
import xarray as xr

# Use Google's langdetect instead of indicnlp
from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma

# Load data
DS_PATH = "nodc_D1901290_249.nc"
ds = xr.open_dataset(DS_PATH)
df = ds.to_dataframe().reset_index()

temp_col = next(c for c in df.columns if "temp" in c.lower())
sal_col = next(c for c in df.columns if "sal" in c.lower())
df = df.dropna(subset=[temp_col, sal_col]).head(100)


# Create documents
def create_docs(df):
    for _, r in df.iterrows():
        doc = (f"ARGO float at ({r.get('LATITUDE', 'NA')}, {r.get('LONGITUDE', 'NA')}), "
               f"depth {r.get('DEPTH', 'NA')}m recorded temperature {r[temp_col]} and "
               f"salinity {r[sal_col]}.")
        yield doc, (r.get('LATITUDE'), r.get('LONGITUDE'))


documents, locations = zip(*list(create_docs(df)))

# Setup embeddings and vectorstore
embeddings = OllamaEmbeddings(model="nomic-embed-text")
vectorstore = Chroma(
    collection_name="argo_collection",
    embedding_function=embeddings,
    persist_directory="chroma_store"
)
vectorstore.add_texts(documents)

retriever = vectorstore.as_retriever()
llm = ChatOllama(model="phi3")


# Language detection using Google's langdetect
def detect_language(text):
    try:
        return detect(text)
    except LangDetectException:
        return "en"


# AST parser for query understanding
def parse_query_to_keywords(query):
    keywords = []
    try:
        tree = ast.parse(query, mode="eval")
    except Exception:
        return query.lower().split()

    def visit(node):
        if isinstance(node, ast.Compare):
            left = node.left.id if isinstance(node.left, ast.Name) else None
            ops = [type(op).__name__ for op in node.ops]
            comparators = []
            for cmp in node.comparators:
                if isinstance(cmp, ast.Constant):
                    comparators.append(str(cmp.value))
            if left and ops and comparators:
                keywords.append(f"{left} {ops[0]} {comparators[0]}")
        elif isinstance(node, ast.BoolOp):
            for v in node.values:
                visit(v)
        elif isinstance(node, ast.Name):
            keywords.append(node.id.lower())
        elif isinstance(node, ast.Constant):
            keywords.append(str(node.value))

    visit(tree.body)
    return keywords if keywords else query.lower().split()


# Generate response
def generate_reply(keywords, lang):
    query_str = " ".join(keywords)
    retrieved = retriever.get_relevant_documents(query_str)
    context = " ".join([doc.page_content for doc in retrieved[:5]])
    prompt = f"Answer based on context:\n{context}\nQuestion: {query_str}"
    response = llm.invoke(prompt)

    # Text to speech
    lang_tts = lang if lang in ['hi', 'en', 'ta', 'te', 'kn', 'ml', 'gu', 'bn', 'mr'] else "en"
    tts = gTTS(text=response, lang=lang_tts)
    with tempfile.NamedTemporaryFile(delete=True, suffix=".mp3") as fp:
        tts.save(fp.name)
        playsound.playsound(fp.name)

    return response


# Streamlit UI
st.title("Marine Chatbot with AST Parsing & Multilingual Support")

user_text = st.text_input("Enter your query:")

if user_text:
    language = detect_language(user_text)
    keywords = parse_query_to_keywords(user_text)
    answer = generate_reply(keywords, language)
    st.markdown(f"🤖 Chatbot: {answer}")
