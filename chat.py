from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.history_aware_retriever import create_history_aware_retriever
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_community.vectorstores import FAISS
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI

_session_histories: dict[str, InMemoryChatMessageHistory] = {}
_session_analysis_summary: dict[str, str] = {}


def _get_session_history(session_id: str) -> InMemoryChatMessageHistory:
    if session_id not in _session_histories:
        _session_histories[session_id] = InMemoryChatMessageHistory()
    return _session_histories[session_id]


def set_session_analysis_summary(session_id: str, summary: str) -> None:
    _session_analysis_summary[session_id] = summary


def build_chat_chain(vectorstore: FAISS) -> RunnableWithMessageHistory:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    contextualize_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "Rewrite the latest user question as a standalone question, using the chat "
                "history for context. Return only the rewritten question.",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_prompt)

    qa_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a career coach explaining a job-fit analysis you already produced.\n\n"
                "Most recent analysis for this session:\n{analysis_summary}\n\n"
                "Use it plus the retrieved evidence below to answer the candidate's question.\n\n"
                "Retrieved evidence:\n{context}",
            ),
            MessagesPlaceholder("chat_history"),
            ("human", "{input}"),
        ]
    )
    qa_chain = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(history_aware_retriever, qa_chain)

    return RunnableWithMessageHistory(
        rag_chain,
        _get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
        output_messages_key="answer",
    )


def chat(chain: RunnableWithMessageHistory, session_id: str, message: str) -> str:
    analysis_summary = _session_analysis_summary.get(session_id, "(no analysis run yet for this session)")
    result = chain.invoke(
        {"input": message, "analysis_summary": analysis_summary},
        config={"configurable": {"session_id": session_id}},
    )
    return result["answer"]
