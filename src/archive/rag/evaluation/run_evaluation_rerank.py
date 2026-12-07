from ragas.metrics.collections import FactualCorrectness, Faithfulness,  ContextPrecision, ContextRecall, AnswerRelevancy
from rag.evaluation.evaluator import evaluator_llm,evaluator_embeddings

from openai import AsyncOpenAI
from ragas.embeddings.base import embedding_factory
from rag.ingestion.embedding_model import EmbeddingService
from rag.ingestion.vector_store import VectorStore
from rag.retrieval.retriever import Retriever
from rag.rag_pipeline import RAGPipeline
from rag.retrieval.llm_service import LLMService
from rag.retrieval.reranker import Reranker
from rag.retrieval.llm_service import build_prompt



import asyncio,os
from dotenv import load_dotenv
load_dotenv()

embedding_client  = AsyncOpenAI(api_key=os.getenv('openi_api_key'))
evaluator_embeddings = embedding_factory(provider='openai',client=embedding_client,
                                         model='text-embedding-3-small')

retrieval_configs = [
    {"name": "baseline", "top_k": 5, "rerank": False},
    {"name": "reranking", "top_k": 5, "rerank": True}
]
# --------------------------------
# 1. Evaluation dataset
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
# 2. Initialize RAG components
# --------------------------------
embedding_service = EmbeddingService()
vector_store = VectorStore()

retriever = Retriever(vector_store=vector_store,embedding_service=embedding_service)
llm_service  = LLMService()
reranker = Reranker()
rag_pipeline = RAGPipeline(retriever,llm_service,reranker)

# --------------------------------
# 3. Initialize RAGAS metrics
# --------------------------------

faithfulness_metric = Faithfulness(llm = evaluator_llm)
factual_metric = FactualCorrectness(llm=evaluator_llm)
context_precision_metric = ContextPrecision(llm = evaluator_llm)
context_recall_metric = ContextRecall(llm=evaluator_llm)
answer_relevancy = AnswerRelevancy(llm=evaluator_llm,embeddings=evaluator_embeddings)




async def evaluate_question(item, config):

    question = item["question"]
    reference = item["reference"]

    top_k = config["top_k"]
    use_reranking = config["rerank"]

    print("\n" + "=" * 60)
    print("QUESTION:", question)
    print("CONFIGURATION:", config["name"])

    # 1. Retrieve candidate chunks from Qdrant
    retrieved_chunks = retriever.retrieve(
        query=question,
        top_k=top_k,
        score_threshold=0.3
    )

    # 2. Apply reranking when enabled
    if use_reranking:
        final_chunks = reranker.rerank(
            query=question,
            retrieved_chunks=retrieved_chunks,
            top_n=3
        )
    else:
        final_chunks = retrieved_chunks

    contexts = [
        chunk["content"]
        for chunk in final_chunks
        if chunk.get("content")
    ]

    print("Length of Retrieved chunks:", len(contexts))
    print("Retrieved chunks:", contexts)

    # 3. Generate answer using the same contexts
    if contexts:
        prompt = build_prompt(
            query=question,
            retrieved_chunks=final_chunks
        )
        answer = llm_service.generate(prompt)
    else:
        answer = "I don't know based on the provided documents."

    # 4. Evaluate metrics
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

    answer_relevancy_result = await answer_relevancy.ascore(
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


async def run_evaluation():

    try:
        results = []
        for config in retrieval_configs:

            print(f"\n{'#' * 60}")
            print(f"RUNNING: {config['name'].upper()}")
            print(f"{'#' * 60}")

            batch_results = await asyncio.gather(
                *[
                    evaluate_question(item, config)
                    for item in evaluation_samples
                ]
            )
            results.extend(batch_results)


        # Print results in question order
        for r in results:

            print("\n" + "=" * 60)
            print("QUESTION:", r["question"])

            print("\nREFERENCE ANSWER:")
            print(r["reference"])

            print("\nGENERATED ANSWER:")
            print(r["answer"])

            print("\nINDIVIDUAL SCORES:")
            print("Faithfulness:", r["faithfulness"])
            print("Factual Correctness:", r["factual_correctness"])
            print("Context Precision:", r["context_precision"])
            print("Context Recall:", r["context_recall"])
            print("answer_relevancy:", r["answer_relevancy"])

        print("\n" + "=" * 60)
        print("FINAL EVALUATION SUMMARY")

        for config in retrieval_configs:

            config_results = [
                r for r in results
                if r["config"] == config["name"]
            ]

            print(f"\nAVERAGE SCORES: {config['name'].upper()}")

            for metric in [
                "faithfulness",
                "factual_correctness",
                "context_precision",
                "context_recall",
                "answer_relevancy"]:

                scores = [r[metric] for r in config_results if r[metric] is not None]
                average = sum(scores) / len(scores) if scores else 0
                print(f"{metric}: {average:.4f}")

    finally:
        vector_store.client.close()

if __name__=="__main__":
    asyncio.run(run_evaluation())
