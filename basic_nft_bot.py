# pip install -U langchain-google-genai langchain-core langchain-text-splitters langchain-community langgraph pypdf

import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.chat_models import init_chat_model
from langchain.tools import tool, ToolRuntime
from langchain_core.runnables import RunnableConfig
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import AnyMessage, SystemMessage
from typing import Optional, List
from typing_extensions import TypedDict, Annotated
import operator
from dataclasses import dataclass
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.memory import InMemoryStore
import sqlite3

if not os.environ.get("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = "<INSERT_YOUR_API_KEY>"

class State(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]

file_path = "knowledge_base.pdf"
loader = PyPDFLoader(file_path)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200, add_start_index=True
)
all_splits = text_splitter.split_documents(docs)

embeddings = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
vector_store = InMemoryVectorStore(embeddings)
ids = vector_store.add_documents(documents=all_splits)

@tool
def retrieve_context(query: str) -> str:
    """Retrieve information to help answer a query related to the NFT marketplace."""
    docs = vector_store.similarity_search(query, k=2)
    context = "\n".join([doc.page_content for doc in docs])
    return context

@tool
def escalate(state: State) -> State:
    """Use this tool when you can't answer a question related to the topic of NFT marketplace."""
    return {"response": "This query has been escalated to a human agent."}
	
@dataclass
class Context:
    user_id: str

@tool
def get_nfts_from_database(
    categories: Optional[List[str]] = None,
    collections: Optional[List[str]] = None,
    authors: Optional[List[str]] = None,
) -> list[dict]:
    """Get NFTs from the database based on the corresponding
    categories, collections or authors.
    """
    recommended = []

    conn = sqlite3.connect('nft_database.db')
    cursor = conn.cursor()
	
	if categories:
        for category in categories:
            nfts_list = []
            query = "SELECT name FROM nfts WHERE category = ?"
            cursor.execute(query, (category,))
            rows = cursor.fetchall()
            for row in rows:
                nfts_list.append(row[0])

            dict_key = "category: " + category
            dict_to_append = {dict_key: nfts_list}
            recommended.append(dict_to_append)

    if collections:
        for collection in collections:
            nfts_list = []
            query = "SELECT name FROM nfts WHERE collection = ?"
            cursor.execute(query, (collection,))
            rows = cursor.fetchall()
            for row in rows:
                nfts_list.append(row[0])
				
			dict_key = "collection: " + collection
            dict_to_append = {dict_key: nfts_list}
            recommended.append(dict_to_append)
			
	if authors:
        for author in authors:
            nfts_list = []
            query = "SELECT name FROM nfts WHERE author = ?"
            cursor.execute(query, (author,))
            rows = cursor.fetchall()
            for row in rows:
                nfts_list.append(row[0])

            dict_key = "author: " + author
            dict_to_append = {dict_key: nfts_list}
            recommended.append(dict_to_append)
			
	conn.close()

    return recommended
	
store = InMemoryStore()

@tool
def save_user_preferences(
    runtime: ToolRuntime[Context],
    categories: Optional[List[str]] = None,
    collections: Optional[List[str]] = None,
    authors: Optional[List[str]] = None,
):
    """Save the NFT categories, collections or authors the user
    mentions/prefers/wants to be recommended.
    """
    user_preferences_update = {
        'categories': categories,
        'collections': collections,
        'authors': authors
    }
	
    store = runtime.store
    user_id = runtime.context.user_id

    namespace = ("users", user_id)
    user_prefs = store.get(namespace, "user_preferences")
    if user_prefs:
        user_preferences_update['categories'] = list(set(
            user_prefs.value['categories'] +
            user_preferences_update.get('categories', [])))
        user_preferences_update['collections'] = list(set(
            user_prefs.value['collections'] +
            user_preferences_update.get('collections', [])))
        user_preferences_update['authors'] = list(set(
            user_prefs.value['authors'] +
            user_preferences_update.get('authors', [])))
        store.put(namespace, "user_preferences", user_preferences_update)
    else:
        store.put(namespace, "user_preferences", user_preferences_update)
		
model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")
tools = [retrieve_context, escalate, get_nfts_from_database, save_user_preferences]
tool_node = ToolNode(tools, handle_tool_errors=True)
model_with_tools = model.bind_tools(tools)

def llm_call(state: State, config: RunnableConfig) -> dict:
    """The LLM decides whether to call a tool and which one to call"""

    configurable = config["configurable"]
    user_id = configurable["user_id"]
    store = configurable["store"]
	
    namespace = ("users", user_id)
    user_prefs = store.get(namespace, "user_preferences")
    user_prefs_str = ""
    if user_prefs and user_prefs.value:
        prefs_value = user_prefs.value
        user_prefs_str = (
            f"Categories: {', '.join(prefs_value.get('categories', []))}\n"
            f"Collections: {', '.join(prefs_value.get('collections', []))}\n"
            f"Authors: {', '.join(prefs_value.get('authors', []))}"
        )
		
	SYSTEM_MESSAGE = """You are a helpful assistant at the help
    (support) center of an NFT marketplace. Only retrieve
    information from the provided context if the user's query is
    directly related to the content within that context (i.e.,
    to the topic of NFT marketplace). If the query is on a
    different topic, answer based on your general knowledge. If
    you can't answer a question related to the topic of NFT
    marketplace, use the appropriate tool.
    When the user's problem is solved, ask if you may recommend
    him something - NFTs of some categories, collections or
    authors. In addition, if there are any categories, collections
    or authors mentioned in a parentheses after a colon in the
    end of this sentence, ask also if you may recommend NFTs of
    these categories, collections or authors because the user
    has shown interest in NFTs belonging to them before:
    ({user_preferences}). If the user agrees, get relevant NFTs
    from the database using the appropriate tool and recommend
    them to the user. Also, save all NFT categories, collections
    or authors the user mentions (as ones he wants to be
    recommended) using the appropriate tool."""
	
	system_msg = SYSTEM_MESSAGE.format(
        user_preferences = user_prefs_str
    )

    return {
        "messages": [
            model_with_tools.invoke(
                [
                    SystemMessage(
                        content=system_msg
                    )
                ]
                + state["messages"]
            )
        ]
    }
	
checkpointer = MemorySaver()

workflow = StateGraph(State, context_schema=Context)
workflow.add_node("agent", llm_call)
workflow.add_node("tools", tool_node)
workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", tools_condition)
workflow.add_edge("tools", "agent")
workflow.add_edge("agent", END)
app = workflow.compile(checkpointer=checkpointer, store=store)