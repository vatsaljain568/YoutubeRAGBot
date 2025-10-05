from operator import itemgetter
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace, HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.prompts import PromptTemplate
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.schema.runnable import RunnableParallel, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()


def get_transcript(video_url: str):
    """Fetch transcript text from a YouTube video."""
    if "youtu.be" in video_url:
        video_id = video_url.split("/")[-1].split("?")[0]
    else:
        video_id = video_url.split("v=")[-1].split("&")[0]

    try:
        ytt_api = YouTubeTranscriptApi()
        transcript_list = ytt_api.fetch(video_id, languages=['en'])
        transcript = " ".join(chunk.text for chunk in transcript_list)
        return transcript
    except TranscriptsDisabled:
        return None


def build_rag_chain(transcript: str):
    """Create a RAG chain from transcript text."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    embedding = HuggingFaceEmbeddings(
        model_name='sentence-transformers/all-MiniLM-L6-v2'
)
    vector_store = Chroma.from_documents(chunks, embedding)

    retriever = vector_store.as_retriever(
        search_type="similarity", 
        search_kwargs={"k": 3}
)

    llm = HuggingFaceEndpoint(
        repo_id="deepseek-ai/DeepSeek-V3.2-Exp", 
        task="text-generation"
)
    model = ChatHuggingFace(llm=llm, temperature=0.2)

    prompt = PromptTemplate(
        template="""
        You are a helpful assistant.
        Answer ONLY from the provided transcript context.
        If the context is insufficient, just say you don't know.

        {context}
        Question: {question}
        """,
        input_variables=['context', 'question']
    )

    def format_docs(retrieved_docs):
        if not retrieved_docs:
            return "No relevant transcript context found."
        return " ".join(doc.page_content for doc in retrieved_docs)

    parallel_chain = RunnableParallel({
        'context': itemgetter("question") | retriever | RunnableLambda(format_docs),
        'question': itemgetter("question")
    })

    parser = StrOutputParser()
    chain = parallel_chain | prompt | model | parser
    return chain


def ask_question(chain, question: str):
    """Ask a question using the provided chain."""
    return chain.invoke({'question': question})