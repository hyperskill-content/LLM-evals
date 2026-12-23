"""
Model-based evaluation of the smartphone assistant with Ragas.

Fetches the `user-query` traces from Langfuse, scores each one with Ragas metrics
(LLM-as-a-judge) and pushes the scores back to Langfuse.

Usage:
    uv run python eval.py                  # evaluate every user-query trace
    uv run python eval.py --since-hours 24 # only traces from the last 24 hours
    uv run python eval.py --max-items 5    # stop after 5 traces (useful for testing)
"""
import argparse
import json
import os
from datetime import datetime, timedelta, timezone

import dotenv
from langfuse import Evaluation, EvaluatorInputs, get_client
from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, Faithfulness

# Load environment variables from .env file
dotenv.load_dotenv()

# Name of the root span that main.py creates for every user query
ROOT_OBSERVATION_NAME = "user-query"

# Inputs that end the conversation in main.py: those traces only hold a goodbye message
EXIT_COMMANDS = ["exit", "quit", "bye", "end"]

langfuse = get_client()

# ---------------------------
# Judge Model and Ragas Metrics
# ---------------------------
# The judge uses the same OpenAI-compatible provider as the application
openai_client = AsyncOpenAI(
    base_url=os.getenv("OPENAI_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
)

evaluator_llm = llm_factory(os.getenv("OPENAI_MODEL"), provider="openai", client=openai_client)
evaluator_embeddings = OpenAIEmbeddings(client=openai_client, model=os.getenv("OPENAI_EMBEDDINGS_MODEL"))

# Faithfulness: are the statements in the response supported by the retrieved context?
faithfulness_metric = Faithfulness(llm=evaluator_llm)

# Answer relevancy: does the response address the user's question?
answer_relevancy_metric = AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings)


# ---------------------------
# Mapper: Langfuse Observation -> Evaluator Inputs
# ---------------------------
def get_retrieved_contexts(trace_id: str) -> list[str]:
    """
    Collect the documents that the SmartphoneInfo tool retrieved within a trace.

    The root `user-query` span only stores the question and the final answer, which is
    not enough for faithfulness. The retrieved context lives in the tool observations
    of the same trace, so they are fetched separately.

    :param
        trace_id (str): The trace to read the tool observations from.

    :returns
        The text content of every tool output in the trace.
    """
    tool_observations = langfuse.api.observations.get_many(
        trace_id=trace_id,
        type="TOOL",
        fields="core,basic,io",
    ).data

    contexts = []
    for observation in tool_observations:
        output = observation.output
        # The tool output is stored as a serialized ToolMessage: keep only its content
        if isinstance(output, str):
            try:
                output = json.loads(output)
            except json.JSONDecodeError:
                pass
        if isinstance(output, dict):
            output = output.get("content", "")
        if output:
            contexts.append(str(output))

    return contexts


def trace_mapper(*, item, **kwargs) -> EvaluatorInputs:
    """
    Extract the fields to evaluate from a `user-query` root observation.

    :param
        item: The root observation of a trace, with its input and output.

    :returns
        EvaluatorInputs with the user question, the final answer and the retrieved contexts.
    """
    return EvaluatorInputs(
        input=str(item.input or ""),
        output=str(item.output or ""),
        metadata={"retrieved_contexts": get_retrieved_contexts(item.trace_id)},
    )


# ---------------------------
# Evaluators
# ---------------------------
def is_evaluable(user_input: str, response: str) -> bool:
    """Skip goodbye traces and traces that failed before producing an answer."""
    return bool(user_input and response) and user_input.strip().lower() not in EXIT_COMMANDS


async def faithfulness_evaluator(*, input, output, metadata, **kwargs) -> list[Evaluation]:
    """
    Score how well the response is grounded in the retrieved contexts (0 to 1).

    Traces without any retrieved context are skipped: with nothing to check the
    statements against, a faithfulness score would not be meaningful.
    """
    retrieved_contexts = (metadata or {}).get("retrieved_contexts", [])
    if not is_evaluable(input, output) or not retrieved_contexts:
        return []

    result = await faithfulness_metric.ascore(
        user_input=input,
        response=output,
        retrieved_contexts=retrieved_contexts,
    )
    return [
        Evaluation(
            name="ragas_faithfulness",
            value=float(result.value),
            comment=f"Checked against {len(retrieved_contexts)} retrieved context(s)",
        )
    ]


async def answer_relevancy_evaluator(*, input, output, **kwargs) -> list[Evaluation]:
    """Score how directly the response addresses the user's question (0 to 1)."""
    if not is_evaluable(input, output):
        return []

    result = await answer_relevancy_metric.ascore(user_input=input, response=output)
    return [Evaluation(name="ragas_answer_relevancy", value=float(result.value))]


# ---------------------------
# Batch Evaluation
# ---------------------------
def build_filter(since_hours: float | None) -> str:
    """Select the `user-query` root observations, optionally limited to recent ones."""
    conditions = [
        {"type": "string", "column": "name", "operator": "=", "value": ROOT_OBSERVATION_NAME},
    ]
    if since_hours is not None:
        start_time = datetime.now(timezone.utc) - timedelta(hours=since_hours)
        conditions.append(
            {"type": "datetime", "column": "startTime", "operator": ">=", "value": start_time.isoformat()}
        )
    return json.dumps(conditions)


def main():
    parser = argparse.ArgumentParser(description="Evaluate Langfuse traces with Ragas.")
    parser.add_argument("--since-hours", type=float, default=None, help="Only evaluate traces from the last N hours")
    parser.add_argument("--max-items", type=int, default=None, help="Maximum number of traces to evaluate")
    args = parser.parse_args()

    try:
        result = langfuse.run_batched_evaluation(
            mapper=trace_mapper,
            evaluators=[faithfulness_evaluator, answer_relevancy_evaluator],
            filter=build_filter(args.since_hours),
            fields="core,basic,io",
            max_items=args.max_items,
            metadata={"evaluation_framework": "ragas"},
        )

        print(f"Traces processed: {result.total_items_processed}")
        print(f"Traces failed: {result.total_items_failed}")
        print(f"Scores created: {result.total_scores_created}")
    finally:
        # Scores are sent in the background; make sure they are delivered before exiting
        langfuse.flush()


if __name__ == "__main__":
    main()
