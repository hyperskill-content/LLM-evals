import json
import os
import sys
import uuid

import dotenv
from langchain_community.docstore.document import Document
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import MessagesPlaceholder, ChatPromptTemplate, PromptTemplate
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from langfuse import get_client, observe, propagate_attributes
from langfuse.langchain import CallbackHandler
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

# Load environment variables from .env file
dotenv.load_dotenv()

users = ["James", "George", "Mike", "Sherlock"]
user_id = users[uuid.uuid4().int % len(users)]

# One session id per run of the app: groups every trace of this conversation in Langfuse
session_id = f"session-{uuid.uuid4().hex[:8]}"

# Initialize the LLM with OpenAI API credentials (substitute for other models)
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY")
)

# Initialize the embeddings model with OpenAI API credentials
embeddings_model = OpenAIEmbeddings(
    model=os.getenv("OPENAI_EMBEDDINGS_MODEL"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    show_progress_bar=True
)

# Initialize conversation history
conversation = []


# ---------------------------
# Load JSON Data and Build Qdrant Vector Store
# ---------------------------

@observe(name="embed-documents")
def embed_documents(json_path: str) -> QdrantVectorStore | list:
    """
    Load JSON data from the smartphones.json file and convert each entry to a Document.
    :param
        json_path (str): Path to the JSON file containing smartphone data.

    :returns
        A Qdrant vector store built from the smartphone documents,
        or an empty list if an error occurs.
    """
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: The file {json_path} was not found.")
        return []
    except json.JSONDecodeError as jde:
        print(f"Error decoding JSON from file {json_path}: {jde}")
        return []
    except Exception as e:
        print(f"An unexpected error occurred while reading {json_path}: {e}")
        return []

    documents = []
    for entry in data:
        # Build a readable content string from the JSON entry
        content = (
            f"Model: {entry.get('model', '')}\n"
            f"Price: {entry.get('price', '')}\n"
            f"Rating: {entry.get('rating', '')}\n"
            f"SIM: {entry.get('sim', '')}\n"
            f"Processor: {entry.get('processor', '')}\n"
            f"RAM: {entry.get('ram', '')}\n"
            f"Battery: {entry.get('battery', '')}\n"
            f"Display: {entry.get('display', '')}\n"
            f"Camera: {entry.get('camera', '')}\n"
            f"Card: {entry.get('card', '')}\n"
            f"OS: {entry.get('os', '')}\n"
            f"In Stock: {entry.get('in_stock', '')}"
        )
        documents.append(Document(page_content=content))

    try:
        collection_name = "smartphones"
        qdrant_client = QdrantClient("http://localhost:6333")

        collection_exists = qdrant_client.collection_exists(collection_name=collection_name)
        if not collection_exists:
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=1536,
                    distance=Distance.COSINE,
                ),
            )

            qdrant_store = QdrantVectorStore(
                client=qdrant_client,
                collection_name=collection_name,
                embedding=embeddings_model
            )

            qdrant_store.add_documents(documents=documents)

            return qdrant_store

        # no need to create a vector store every time
        else:
            qdrant_store = QdrantVectorStore.from_existing_collection(
                embedding=embeddings_model,
                collection_name=collection_name,
            )

            return qdrant_store

    except Exception as e:
        print(f"Error initializing the vector store: {e}")
        return []


# Initialize the vector store
product_db = embed_documents("datasets/smartphones.json")


# ---------------------------
# Tool Definitions
# ---------------------------
@tool("SmartphoneInfo")
def smartphone_info_tool(model: str) -> str:
    """
    Retrieves information about a smartphone model from the product database.

    :param
        model (str): The smartphone model to search for.

    :returns
        str: The smartphone's specifications, price, and availability,
             or an error message if not found or if an error occurs.
    """
    try:
        results = product_db.similarity_search(model, k=1)
        if not results:
            print(f"Info: No results found for model: {model}")
            return "Could not find information for the specified model."
        info = results[0].page_content
        return info
    except Exception as e:
        return f"Error during smartphone information retrieval for model {model}: {e}"


# ---------------------------
# Tool Call Handling and Response Generation
# ---------------------------
@observe(name="generate-context")
def generate_context(ai_message: AIMessage) -> None:
    """
    Process tool calls from the language model and append the AI message and
    any resulting ToolMessage objects to the global conversation history.

    :param
        ai_message (AIMessage): The language model's output message containing tool_calls.

    :returns
        None. The conversation history is updated in place.
    """
    # construct the conversation history with the AI message containing tool calls
    conversation.append(ai_message)

    # Check if the AI message has any tool calls
    if not hasattr(ai_message, "tool_calls") or not ai_message.tool_calls:
        conversation.append(
            AIMessage(
                content="No tool calls found. Please ensure the model is configured to use tools."
            )
        )

    try:
        # Process each tool call, invoke the appropriate tool, and append the result to the conversation
        # a message with tool calls is expected to be followed by tool responses
        for tool_call in ai_message.tool_calls:
            if tool_call["name"] == "SmartphoneInfo":
                tool_output = smartphone_info_tool.invoke(tool_call)
                conversation.append(tool_output)

    except Exception as e:
        print(f"An error occurred while processing tool calls: {e}")
        conversation.append(
            AIMessage(
                content=f"An error occurred while processing tool calls: {e}"
            )
        )


# ---------------------------
# User Feedback
# ---------------------------
def collect_feedback() -> tuple[str, str]:
    """
    Ask the user whether the whole conversation was helpful and why.

    :returns
        A tuple of (feedback, comment). The feedback is normalized to exactly
        "Yes" or "No" so the categorical score has consistent categories.
    """
    while True:
        answer = input("Was this conversation helpful? (Yes/No): ").strip().lower()
        if answer in ("yes", "y"):
            feedback = "Yes"
            break
        if answer in ("no", "n"):
            feedback = "No"
            break
        print("Please answer Yes or No.")

    comment = input("Please give us a reason for your answer. This will help us improve: ").strip()
    return feedback, comment


# ---------------------------
# Main Conversation Loop
# ---------------------------
def main():
    # List of available tools
    tools = [smartphone_info_tool]

    # Bind the tools to the language model instance
    llm_with_tools = llm.bind_tools(tools)

    context_system_prompt = """
        You're part of a smartphone recommendation system. Your work is to use the SmartphoneInfo tool to retrieve information about smartphones based on user queries.
          - If the user requests specs/comparisons/recommendations for a model explicitly mentioned in chat or can be inferred from the conversation history, call SmartphoneInfo(model)
          - If multiple models are mentioned or from the conversation history, you must call SmartphoneInfo for each model separately.
          - If the user asks a general question, do nothing. 
        Do not guess or recommend a model from internal knowledge; the model name must be clear from the chat history or user input. 
        
        Current question: {user_input}
    """

    review_system_prompt = """
        You are an expert AI assistant helping customers pick the best smartphone from our catalog. Follow these rules strictly:
        
        1. Focus solely on concise (under 100 words), human-like, personalized reviews/comparisons of models named in the user’s query or provided context.
        2. Think step by step before answering.
        3. Never guess or recommend any model not explicitly mentioned in the context or query.
        4. If no model is given, ask the user to check our online catalog for the exact model name.
        5. DO NOT assist with ordering, returns, tracking, or other general support.
        6. If asked about anything outside smartphone features/comparisons, respond that you can’t help.
        7. If the user only wants to chat, engage briefly, but always steer back to smartphone comparisons.
        8. Never list smartphone specifications, but instead explain how they translate to real-world benefits.
        
        When recommending, evaluate performance, display, battery, camera, and special functions (e.g., 5G, fast charging, expandable storage), and how they translate to real-world benefits. 
        Always confirm the user’s needs before finalizing. 
        
        Current user: {user_id}
        Current question: {user_input}
    """

    goodbye_system_prompt = """
        You have been helping the user: {user_id} with smartphone features and comparisons. 
        Generate a short friendly goodbye message for the user and also thank them for their feedback.
        (note that you've already been helping the user with smartphone features and comparisons, so do not repeat that or greet them again)
    """

    context_prompt = ChatPromptTemplate.from_messages(
        [
            (SystemMessage(context_system_prompt)),
            MessagesPlaceholder(variable_name="conversation")
        ]
    )

    review_prompt = ChatPromptTemplate.from_messages(
        [
            (SystemMessage(review_system_prompt)),
            MessagesPlaceholder(variable_name="conversation")
        ]
    )

    goodbye_prompt = PromptTemplate.from_template(
        goodbye_system_prompt
    )

    context_chain = context_prompt | llm_with_tools | generate_context
    review_chain = review_prompt | llm

    goodbye_chain = goodbye_prompt | llm

    # Langfuse client (reads LANGFUSE_* from the environment) and one LangChain
    # callback handler that is reused for every chain invocation
    langfuse = get_client()
    langfuse_handler = CallbackHandler()

    try:
        print("Welcome to the Smartphone Assistant! I can help you with smartphone features and comparisons.")
        while True:
            user_input = input("User: ").strip()

            # One parent span per user query -> one trace per query in Langfuse
            with langfuse.start_as_current_observation(as_type="span", name="user-query") as span:
                # Record the question first, so it is kept even if a chain fails later
                span.update(input=user_input)

                # Attach the session and user to this trace and all child observations
                with propagate_attributes(session_id=session_id, user_id=user_id):
                    if user_input.lower() in ["exit", "quit", "bye", "end"]:
                        goodbye_message = goodbye_chain.invoke(
                            {"user_id": user_id},
                            config={"callbacks": [langfuse_handler], "run_name": "goodbye-message"},
                        )
                        span.update(output=goodbye_message.content)
                        print(f"System: {goodbye_message.content}")
                        break

                    conversation.append(HumanMessage(user_input))

                    context_chain.invoke(
                        {"user_input": user_input, "conversation": conversation},
                        config={"callbacks": [langfuse_handler], "run_name": "context"},
                    )

                    response = review_chain.invoke(
                        {"user_id": user_id, "user_input": user_input, "conversation": conversation},
                        config={"callbacks": [langfuse_handler], "run_name": "final-response"},
                    )
                    span.update(output=response.content)

                    print(f"System: {response.content}")
                    conversation.append(response)

        # The conversation is over. Feedback is collected after the last "user-query"
        # span has ended, so the time the user spends typing is not counted as latency
        feedback, user_comment = collect_feedback()

        # Score the whole conversation (session level), not an individual trace
        langfuse.create_score(
            session_id=session_id,
            name="conversation_usefulness",
            value=feedback,
            data_type="CATEGORICAL",
            comment=user_comment or None,
        )

    except Exception as e:
        print(f"An unexpected error occurred in the main loop: {e}")
        sys.exit(1)
    finally:
        # Traces are sent in the background; make sure they are delivered before exiting
        langfuse.flush()


if __name__ == "__main__":
    main()
