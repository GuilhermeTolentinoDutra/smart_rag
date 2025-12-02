from langchain.chains import retrieval_qa
from langchain_openai import OpenAI


from .config import settings


def build_retrieval_chain(vector_store):
    llm = OpenAI(model=settings.model_name, temperature=0)
    retriever = vector_store.as_retriever(search_kwargs={"k": settings.top_k})
    qa = retrieval_qa.from_chain_type(
        llm=llm, retriever=retriever, return_source_documents=True
    )
    return qa
