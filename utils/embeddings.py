from langchain_google_genai import GoogleGenerativeAIEmbeddings
from config import EMBEDDING_DIM, GOOGLE_API_KEY
from utils.error_handler import handle_errors


@handle_errors(reraise=True)
def getEmbeddings():
    embedding_model = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-001",
        google_api_key=GOOGLE_API_KEY,
        output_dimensionality=EMBEDDING_DIM,
    )
    return embedding_model
