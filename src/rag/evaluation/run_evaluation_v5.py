
import asyncio
import os

from ragas.metrics.collections import (
    FactualCorrectness,
    Faithfulness,
    ContextPrecision,
    ContextRecall,
    AnswerRelevancy
)

from rag.evaluation.evaluator import (
    evaluator_llm,
    evaluator_embeddings
)

from rag.ingestion.embedding_model import EmbeddingService
from rag.ingestion.vector_store import VectorStore

from rag.retrieval.retriever import Retriever
from rag.retrieval.bm25_retriever import BM25Retriever
from rag.retrieval.rrf import RRFFusion
from rag.retrieval.reranker import Reranker
from rag.retrieval.llm_service import LLMService, build_prompt


# --------------------------------
# 1. Evaluation configurations
# --------------------------------

retrieval_configs = [
    {"name": "baseline", "hybrid": False, "rerank": False},
    {"name": "reranking", "hybrid": False, "rerank": True},
    {"name": "hybrid", "hybrid": True, "rerank": False},
    {"name": "hybrid_reranking", "hybrid": True, "rerank": True}
]


# --------------------------------
# 2. Evaluation dataset
# --------------------------------

evaluation_samples = [
    {
        "question": "Which Dubai hotel has a waterpark?",
        "reference": (
            "The Lost City Hotel has an onsite waterpark "
            "and aquarium."
        ),
        "sources": None,
        "relevant_chunks": [
            # TODO: Replace None with the actual page number.
            {"source": "Dubai Brochure.pdf", "page": None}
        ]
    },
    {
        "question": "Which Las Vegas hotel offers live entertainment?",
        "reference": (
            "The Volcano Hotel offers live entertainment "
            "and an extensive pool area."
        ),
        "sources": None,
        "relevant_chunks": [
            # TODO: Replace None with the actual page number.
            {"source": "Las Vegas Brochure.pdf", "page": None}
        ]
    },
    {
        "question": "Which hotel has an aquarium?",
        "reference": (
            "The Lost City Hotel in Dubai has an onsite aquarium."
        ),
        "sources": None,
        "relevant_chunks": [
            # TODO: Replace None with the actual page number.
            {"source": "Dubai Brochure.pdf", "page": None}
        ]
    }
]


# --------------------------------
# 3. Retrieval evaluation metrics
# --------------------------------

def get_chunk_key(chunk):
    """Identify a chunk using its source filename and page."""

    metadata = chunk.get("metadata", {})
    source = metadata.get("source")
    page = metadata.get("page")

    if source is None or page is None:
        return None

    return (
        os.path.basename(str(source)),
        str(page)
    )


def calculate_retrieval_metrics(
    retrieved_chunks,
    relevant_chunks,
    k=5
):
    """
    Calculate page-level Precision@K, Recall@K and MRR.

    Ground truth is defined using source filename and page.
    """

    # Ignore incomplete ground-truth entries
    relevant_keys = {
        (
            os.path.basename(item["source"]),
            str(item["page"])
        )
        for item in relevant_chunks
        if item.get("source") and item.get("page") is not None
    }

    # Cannot calculate metrics without ground truth
    if not relevant_keys:
        return {
            "precision_at_k": None,
            "recall_at_k": None,
            "mrr": None
        }

    top_chunks = retrieved_chunks[:k]

    retrieved_keys = [
        get_chunk_key(chunk)
        for chunk in top_chunks
    ]

    # Count unique relevant pages retrieved
    relevant_hits = {
        key for key in retrieved_keys
        if key in relevant_keys
    }

    precision = len(relevant_hits) / k

    recall = len(relevant_hits) / len(relevant_keys)

    # Find the rank of the first relevant result
    reciprocal_rank = 0.0

    for rank, key in enumerate(retrieved_keys, start=1):
        if key in relevant_keys:
            reciprocal_rank = 1 / rank
            break

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "mrr": reciprocal_rank
    }


# --------------------------------
# 4. Initialize RAG components
# --------------------------------

embedding_service = EmbeddingService()
vector_store = VectorStore()

retriever = Retriever(
    vector_store=vector_store,
    embedding_service=embedding_service
)

bm25_retriever = BM25Retriever(
    vector_store=vector_store
)

bm25_retriever.build_index()

rrf = RRFFusion(k=60)
reranker = Reranker()
llm_service = LLMService()


# --------------------------------
# 5. Initialize RAGAS metrics
# --------------------------------

faithfulness_metric = Faithfulness(llm=evaluator_llm)

factual_metric = FactualCorrectness(llm=evaluator_llm)

context_precision_metric = ContextPrecision(llm=evaluator_llm)

context_recall_metric = ContextRecall(llm=evaluator_llm)

answer_relevancy_metric = AnswerRelevancy(
    llm=evaluator_llm,
    embeddings=evaluator_embeddings
)


# --------------------------------
# 6. Evaluate one question
# --------------------------------

async def evaluate_question(item, config):

    question = item["question"]
    reference = item["reference"]
    sources = item.get("sources")

    print("\n" + "=" * 60)
    print("QUESTION:", question)
    print("CONFIGURATION:", config["name"])

    # Step 1: Vector retrieval
    vector_results = retriever.retrieve(
        query=question,
        top_k=5,
        score_threshold=0.3,
        sources=sources
    )

    # Step 2: Hybrid retrieval when enabled
    if config["hybrid"]:

        bm25_results = bm25_retriever.retrieve(
            query=question,
            top_k=5,
            sources=sources
        )

        retrieved_chunks = rrf.fuse(
            vector_results=vector_results,
            bm25_results=bm25_results,
            top_k=5
        )

    else:
        retrieved_chunks = vector_results

    # Step 3: Reranking when enabled
    if config["rerank"]:

        final_chunks = reranker.rerank(
            query=question,
            retrieved_chunks=retrieved_chunks,
            top_n=3
        )

    else:
        final_chunks = retrieved_chunks

    # Step 4: Calculate retrieval metrics
    retrieval_scores = calculate_retrieval_metrics(
        retrieved_chunks=final_chunks,
        relevant_chunks=item["relevant_chunks"],
        k=5
    )

    print("\nRETRIEVAL METRICS:")
    print("Precision@5:", retrieval_scores["precision_at_k"])
    print("Recall@5:", retrieval_scores["recall_at_k"])
    print("MRR:", retrieval_scores["mrr"])

    # Step 5: Prepare contexts
    contexts = [
        chunk["content"]
        for chunk in final_chunks
        if chunk.get("content")
    ]

    print("\nRetrieved chunks:", len(contexts))
    print("Contexts:", contexts)

    # Step 6: Generate answer
    if contexts:

        prompt = build_prompt(
            query=question,
            retrieved_chunks=final_chunks
        )

        answer = llm_service.generate(prompt)

    else:
        answer = "I don't know based on the provided documents."

    print("\nGENERATED ANSWER:")
    print(answer)

    # Step 7: Evaluate RAGAS metrics
    faithfulness_score = None
    context_precision_score = None
    context_recall_score = None

    if contexts:

        faithfulness_result = await faithfulness_metric.ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts
        )

        faithfulness_score = faithfulness_result.value

        precision_result = await context_precision_metric.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts
        )

        context_precision_score = precision_result.value

        recall_result = await context_recall_metric.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts
        )

        context_recall_score = recall_result.value

    factual_result = await factual_metric.ascore(
        response=answer,
        reference=reference
    )

    factual_score = factual_result.value

    answer_relevancy_result = await answer_relevancy_metric.ascore(
        response=answer,
        user_input=question
    )

    answer_relevancy_score = answer_relevancy_result.value

    return {
        "question": question,
        "reference": reference,
        "answer": answer,

        "precision_at_k": retrieval_scores["precision_at_k"],
        "recall_at_k": retrieval_scores["recall_at_k"],
        "mrr": retrieval_scores["mrr"],

        "faithfulness": faithfulness_score,
        "factual_correctness": factual_score,
        "context_precision": context_precision_score,
        "context_recall": context_recall_score,
        "answer_relevancy": answer_relevancy_score,

        "config": config["name"]
    }


# --------------------------------
# 8. Run evaluation
# --------------------------------

async def run_evaluation():

    try:

        results = []

        for config in retrieval_configs:

            print("\n" + "#" * 60)
            print("RUNNING:", config["name"].upper())
            print("#" * 60)

            batch_results = await asyncio.gather(
                *[
                    evaluate_question(item, config)
                    for item in evaluation_samples
                ]
            )

            results.extend(batch_results)

        # --------------------------------
        # 9. Individual results
        # --------------------------------

        for result in results:

            print("\n" + "=" * 60)
            print("QUESTION:", result["question"])
            print("CONFIGURATION:", result["config"])

            print("\nREFERENCE:")
            print(result["reference"])

            print("\nGENERATED ANSWER:")
            print(result["answer"])

            print("\nRETRIEVAL METRICS:")
            print("Precision@5:", result["precision_at_k"])
            print("Recall@5:", result["recall_at_k"])
            print("MRR:", result["mrr"])

            print("\nRAGAS METRICS:")
            print("Faithfulness:", result["faithfulness"])
            print("Factual Correctness:", result["factual_correctness"])
            print("Context Precision:", result["context_precision"])
            print("Context Recall:", result["context_recall"])
            print("Answer Relevancy:", result["answer_relevancy"])

        # --------------------------------
        # 10. Average scores
        # --------------------------------

        print("\n" + "=" * 60)
        print("FINAL EVALUATION SUMMARY")
        print("=" * 60)

        metrics = [
            "precision_at_k",
            "recall_at_k",
            "mrr",
            "faithfulness",
            "factual_correctness",
            "context_precision",
            "context_recall",
            "answer_relevancy"
        ]

        for config in retrieval_configs:

            config_results = [
                result
                for result in results
                if result["config"] == config["name"]
            ]

            print(f"\nAVERAGE SCORES: {config['name'].upper()}")

            for metric in metrics:

                scores = [
                    result[metric]
                    for result in config_results
                    if result[metric] is not None
                ]

                if scores:
                    average = sum(scores) / len(scores)
                    print(f"{metric}: {average:.4f}")
                else:
                    print(f"{metric}: N/A (no ground truth available)")

    finally:
        vector_store.client.close()


if __name__ == "__main__":
    asyncio.run(run_evaluation())
