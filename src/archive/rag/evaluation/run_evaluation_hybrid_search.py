
import asyncio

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
        )
    },
    {
        "question": "Which Las Vegas hotel offers live entertainment?",
        "reference": (
            "The Volcano Hotel offers live entertainment "
            "and an extensive pool area."
        )
    },
    {
        "question": "Which hotel has an aquarium?",
        "reference": (
            "The Lost City Hotel in Dubai has an onsite aquarium."
        )
    }
]


# --------------------------------
# 3. Initialize RAG components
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

# Build BM25 index once
bm25_retriever.build_index()

rrf = RRFFusion(k=60)

reranker = Reranker()

llm_service = LLMService()


# --------------------------------
# 4. Initialize RAGAS metrics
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
# 5. Evaluate one question
# --------------------------------

async def evaluate_question(item, config):

    question = item["question"]
    reference = item["reference"]

    print("\n" + "=" * 60)
    print("QUESTION:", question)
    print("CONFIGURATION:", config["name"])

    # Step 1: Vector retrieval
    vector_results = retriever.retrieve(
        query=question,
        top_k=5,
        score_threshold=0.3
    )

    # Step 2: Hybrid retrieval when enabled
    if config["hybrid"]:

        bm25_results = bm25_retriever.retrieve(
            query=question,
            top_k=5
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

    # Step 4: Prepare contexts
    contexts = [
        chunk["content"]
        for chunk in final_chunks
        if chunk.get("content")
    ]

    print("Retrieved chunks:", len(contexts))
    print("Contexts:", contexts)

    # Step 5: Generate answer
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

    # Step 6: Evaluate metrics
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
        "faithfulness": faithfulness_score,
        "factual_correctness": factual_score,
        "context_precision": context_precision_score,
        "context_recall": context_recall_score,
        "answer_relevancy": answer_relevancy_score,
        "config": config["name"]
    }


# --------------------------------
# 6. Run evaluation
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
        # 7. Individual results
        # --------------------------------

        for result in results:

            print("\n" + "=" * 60)
            print("QUESTION:", result["question"])
            print("CONFIGURATION:", result["config"])

            print("\nREFERENCE:")
            print(result["reference"])

            print("\nGENERATED ANSWER:")
            print(result["answer"])

            print("\nMETRICS:")
            print("Faithfulness:", result["faithfulness"])
            print("Factual Correctness:", result["factual_correctness"])
            print("Context Precision:", result["context_precision"])
            print("Context Recall:", result["context_recall"])
            print("Answer Relevancy:", result["answer_relevancy"])

        # --------------------------------
        # 8. Average scores
        # --------------------------------

        print("\n" + "=" * 60)
        print("FINAL EVALUATION SUMMARY")
        print("=" * 60)

        metrics = [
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

                average = sum(scores) / len(scores) if scores else 0

                print(f"{metric}: {average:.4f}")

    finally:
        vector_store.client.close()


if __name__ == "__main__":
    asyncio.run(run_evaluation())
    vector_store.client.close()
