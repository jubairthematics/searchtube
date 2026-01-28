from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from tools.youtube_tool import get_youtube_transcript

load_dotenv()
llm = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

splitters = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap=200)
chunks = splitters.create_documents([get_youtube_transcript()])

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(chunks, embeddings)

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k":4})

prompt = PromptTemplate(
    template="""
    You are a helpful assisstant.
    Answer ONLY from the provided transcript context.
    If the context is insufficient, just say you don't know.

    {context}
    Question: {question}
    """,
    input_variables= ['context','question']
)

question = ''
retrived_docs = retriever.invoke(question)

def format_docs(retrived_docs):
  context_text = "\n\n".join(i.page_content for i in retrived_docs)
  return context_text

parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()
})

main_chain = parallel_chain | prompt | llm | parser
print(main_chain.invoke('is this hit or flop ?'))