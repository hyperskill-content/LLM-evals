"""
Model-based evaluation (LLM-as-a-judge) of the smartphone assistant with Ragas.

Fetches the "user-query" traces from Langfuse, scores each answer with Ragas
faithfulness and answer relevancy, and pushes the scores back onto the traces.
"""
import json
import os
from typing import Any, Dict, Optional

import dotenv

dotenv.load_dotenv()
from langfuse import Evaluation, EvaluatorInputs, get_client
from langfuse.api import ObservationsView, TraceWithFullDetails
from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, Faithfulness

EXIT_COMMANDS = ["exit", "quit", "bye", "end"]
FAITHFULNESS_SCORE = "ragas_faithfulness"
ANSWER_RELEVANCY_SCORE = "ragas_answer_relevancy"

langfuse = get_client()

# Judge model and embeddings, from the same provider as the app
openai_client = AsyncOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.environ["OPENAI_API_KEY"]
)
# Faithfulness splits the answer into statements, which can exceed Ragas' default 1024 output tokens
ragas_llm = llm_factory(os.environ["OPENAI_MODEL"], client=openai_client, max_tokens=4096)
ragas_embeddings = OpenAIEmbeddings(client=openai_client, model=os.environ["OPENAI_EMBEDDINGS_MODEL"])

faithfulness = Faithfulness(llm=ragas_llm)
answer_relevancy = AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings)


# ---------------------------
# Trace Mapper
# ---------------------------
async def get_retrieved_contexts(trace_id: str) -> list[str]:
    """
    Collect what the SmartphoneInfo tool returned within a trace.

    The trace only holds the question and the final answer, so the context
    the answer was generated from is read from the trace's tool observations.

    :param
        trace_id (str): The ID of the trace.

    :returns
        list[str]: The content of each SmartphoneInfo tool call.
    """
    observations = await langfuse.async_api.observations.get_many(
        trace_id=trace_id,
        name="SmartphoneInfo",
        fields="core,io"
    )

    contexts = []
    for observation in observations.data:
        output = observation.output
        # The tool output is a serialized ToolMessage: {"content": "...", ...}
        if isinstance(output, str):
            try:
                output = json.loads(output)
            except json.JSONDecodeError:
                pass
        content = output.get("content") if isinstance(output, dict) else output
        if content:
            contexts.append(str(content))

    return contexts


async def get_existing_scores(trace_id: str) -> set[str]:
    """
    Names of the scores a trace already has (the trace itself only lists their IDs).

    :param
        trace_id (str): The ID of the trace.

    :returns
        set[str]: The score names, e.g. {"ragas_faithfulness"}.
    """
    scores = await langfuse.async_api.scores.get_many(trace_id=trace_id, limit=100)
    return {score.name for score in scores.data}


async def trace_mapper(
        *,
        item: TraceWithFullDetails | ObservationsView,
        **kwargs: Dict[str, Any]
) -> EvaluatorInputs:
    """
    Extract the user question, the final answer and the retrieved contexts from a trace
    (the evaluation runs with scope="traces", so the item is always a trace).

    The names of the scores the trace already has are passed along, so that
    a rerun doesn't add the same score twice.
    """
    existing_scores = await get_existing_scores(item.id)
    # The contexts are only needed by faithfulness: skip the extra request once it's scored
    contexts = [] if FAITHFULNESS_SCORE in existing_scores else await get_retrieved_contexts(item.id)

    return EvaluatorInputs(
        input=item.input,
        output=item.output,
        metadata={"retrieved_contexts": contexts, "existing_scores": existing_scores}
    )


# ---------------------------
# Evaluators
# ---------------------------
def is_goodbye(user_input) -> bool:
    """Exit commands only produce a goodbye message, which isn't worth evaluating."""
    return str(user_input).strip().lower() in EXIT_COMMANDS


def is_scored(metadata: Optional[Dict[str, Any]], score_name: str) -> bool:
    """Whether a previous run already gave this score to the trace."""
    return score_name in (metadata or {}).get("existing_scores", set())


async def faithfulness_evaluator(
        *,
        input: Any,
        output: Any,
        expected_output: Any,
        metadata: Optional[Dict[str, Any]],
        **kwargs: Dict[str, Any]
) -> Evaluation | list[Evaluation]:
    """
    Ragas faithfulness: share of the answer's claims supported by the retrieved contexts.
    """
    contexts = (metadata or {}).get("retrieved_contexts", [])
    # Without retrieved context there is nothing for the answer to be faithful to
    if is_scored(metadata, FAITHFULNESS_SCORE) or is_goodbye(input) or not output or not contexts:
        return []

    result = await faithfulness.ascore(
        user_input=str(input),
        response=str(output),
        retrieved_contexts=contexts
    )
    return Evaluation(name=FAITHFULNESS_SCORE, value=result.value, comment=result.reason)


async def answer_relevancy_evaluator(
        *,
        input: Any,
        output: Any,
        expected_output: Any,
        metadata: Optional[Dict[str, Any]],
        **kwargs: Dict[str, Any]
) -> Evaluation | list[Evaluation]:
    """
    Ragas answer relevancy: how well the answer addresses the user's question.
    """
    if is_scored(metadata, ANSWER_RELEVANCY_SCORE) or is_goodbye(input) or not output:
        return []

    result = await answer_relevancy.ascore(user_input=str(input), response=str(output))
    return Evaluation(name=ANSWER_RELEVANCY_SCORE, value=result.value, comment=result.reason)


# ---------------------------
# Batched Evaluation
# ---------------------------
def main():
    try:
        result = langfuse.run_batched_evaluation(
            scope="traces",
            # One "user-query" trace per question asked to the assistant
            filter=json.dumps([{"type": "string", "column": "name", "operator": "=", "value": "user-query"}]),
            fetch_trace_fields="core,io",
            mapper=trace_mapper,
            evaluators=[faithfulness_evaluator, answer_relevancy_evaluator],
            max_concurrency=3
        )
        print(result)
    finally:
        # Send pending scores before the process exits
        langfuse.flush()


if __name__ == "__main__":
    main()
