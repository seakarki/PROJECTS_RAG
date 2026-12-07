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


import asyncio,os
from dotenv import load_dotenv
load_dotenv()

embedding_client  = AsyncOpenAI(api_key=os.getenv('openi_api_key'))
evaluator_embeddings = embedding_factory(provider='openai',client=embedding_client,
                                         model='text-embedding-3-small')

top_k_values = [3, 5, 10]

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


async def evaluate_question(item,top_k):

    question = item["question"]
    reference = item["reference"]

    print("\n" + "=" * 60)
    print("QUESTION:", question)

    # 1. Retrieve relevant context
    retrieved_chunks = retriever.retrieve(
        query=question,
        top_k=3
    )

    contexts = [
        chunk["content"]
        for chunk in retrieved_chunks
        if chunk.get("content")
    ]

    print("Length of Retrieved chunks:", len(contexts))
    print("Retrieved chunks:", contexts)


    # 2. Generate answer
    result = rag_pipeline.run(question)
    answer = result["answer"]

    # Initialize scores
    faithfulness_score = None
    context_precision_score = None
    context_recall_score = None

    # 3. Evaluate retrieval and faithfulness
    if contexts:

        faithfulness_result = await faithfulness_metric.ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts
        )

        faithfulness_score = faithfulness_result.value

        # Context Precision
        precision_result = await context_precision_metric.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts
        )

        context_precision_score = precision_result.value

        # Context Recall
        recall_result = await context_recall_metric.ascore(
            user_input=question,
            reference=reference,
            retrieved_contexts=contexts
        )

        context_recall_score = recall_result.value

    else:
        print("No context found. Skipping context metrics.")

    # 4. Evaluate Factual Correctness
    factual_result = await factual_metric.ascore(
        response=answer,
        reference=reference
    )
    factual_score = factual_result.value

    # answer_relevancy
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
        "answer_relevancy":answer_relevancy_score,
        "top_k":top_k
    }



async def run_evaluation():

    try:
        results = []
        for top_k in top_k_values:
            print(f"\n{'#' * 60}")
            print(f"RUNNING EVALUATION WITH TOP_K = {top_k}")
            print(f"{'#' * 60}")
            batch_results = await asyncio.gather(
            *[
                evaluate_question(item, top_k)
                for item in evaluation_samples
            ])

            results.extend(batch_results)

        # # Run all questions concurrently
        # results = await asyncio.gather(
        #     *[
        #         evaluate_question(item,top_k)
        #         for item in evaluation_samples
        #     ]
        # )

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

        # Calculate average scores after all questions finish
        faithfulness_scores = [r['faithfulness'] for r in results if r['faithfulness'] is not None]
        context_precision_score = [r['context_precision'] for r in results if r['context_precision'] is not None]
        context_recall_score = [r['context_recall'] for r in results if r['context_recall'] is not None]
        factual_scores = [r["factual_correctness"] for r in results]
        answer_relevancy_score = [r["answer_relevancy"] for r in results]


        print("\n" + "=" * 60)
        print("FINAL EVALUATION SUMMARY")
        # if faithfulness_scores:
        #     print('Average Faithfulness:',round(sum(faithfulness_scores) / len(faithfulness_scores),3))

        # if factual_scores:
        #     print('Average factual_correctness:',round(sum(factual_scores)/len(factual_scores),3))

        # if answer_relevancy_score:
        #     print('Average answer_relevancy:',round(sum(answer_relevancy_score)/len(answer_relevancy_score),3))

        # if context_precision_score:
        #     print('Average context_precision:',round(sum(context_precision_score)/len(context_precision_score),3))

        # if context_recall_score:
        #     print('Average context_recall:',round(sum(context_recall_score)/len(context_recall_score),3))

        for top_k in top_k_values:

            top_k_results = [
                r for r in results
                if r["top_k"] == top_k
            ]

            print(f"\nAVERAGE SCORES FOR TOP_K = {top_k}")

            for metric in [
                "faithfulness",
                "factual_correctness",
                "context_precision",
                "context_recall",
                "answer_relevancy"
            ]:

                scores = [
                    r[metric]
                    for r in top_k_results
                    if r[metric] is not None
                ]

                average = sum(scores) / len(scores) if scores else 0

                print(f"{metric}: {average:.4f}")

    finally:
        vector_store.client.close()


if __name__ == "__main__":
    asyncio.run(run_evaluation())











# async def run_evaluation():

#     try:
#         results = []

#         for item in evaluation_samples:
#             question = item['question']
#             reference = item['reference']

#             print("\n" + "=" * 60)
#             print("QUESTION:", question)

#             # Retrieve context directly from Qdrant
#             retrieved_context = retriever.retrieve(query = question,top_k=5)
#             contexts = [chunk['content'] for chunk in retrieved_context if chunk.get('content')]
#             print("Retrieved chunks:", len(contexts))

#             # Generate answer using existing RAG pipeline
#             result = rag_pipeline.run(query= question)
#             answer = result["answer"]

#             print("\nANSWER:")
#             print(answer)

#             # Faithfulness evaluation
#             faithfulness_score = None

#             if contexts:
#                 faithfulness_result = (
#                     await faithfulness_metric.ascore(
#                         user_input=question,
#                         response=answer,
#                         retrieved_contexts=contexts
#                     )
#                 )
#                 faithfulness_score = faithfulness_result.value

#             else:
#                 print("No context found. Skipping Faithfulness.")


#             # Factual correctness evaluation
#             factual_result = await factual_metric.ascore(response= answer,
#                                                         reference=reference)
#             factual_score = factual_result.value

#             print("\nEVALUATION RESULTS:")

#             print("Faithfulness:",round(faithfulness_score,3) if faithfulness_score is not None else 'N/A' )

#             print("factual_score:",round(factual_score,3) if factual_score is not None else 'N/A' )

#             results.append({
#                 'question':question,
#                 'faithfulness':faithfulness_score,
#                 'factual_correctness':factual_score
#             })


#             # --------------------------------
#             # 5. Calculate average scores
#             # --------------------------------
#             print("\n" + "=" * 60)
#             print("FINAL EVALUATION SUMMARY")

            # faithfulness_scores = [r['faithfulness'] for r in results if r['faithfulness'] is not None]
            # factual_scores = [r["factual_correctness"] for r in results]

            # if faithfulness_scores:
            #     print('Average Faithfulness:',round(sum(faithfulness_scores) / len(faithfulness_scores),3))

            # if factual_scores:
            #     print('Average Faithfulness:',round(sum(factual_scores)/len(factual_scores),3))

#     finally:
#         vector_store.close()

# if __name__ == "__main__":
#     asyncio.run(run_evaluation())
"""
Faithfulness -c

Checks whether the generated answer is supported by retrieved context.



Current step
Factual Correctness

Checks whether the generated answer agrees with the reference answer.



Next
Context Precision

Checks whether the retrieved chunks are relevant to the question.

Example: If you ask about a Dubai hotel's waterpark, are the top retrieved chunks actually about that waterpark?



Context Recall

Checks whether your retriever found all the information needed to answer the question.

Example: If the answer requires three facts, did retrieval find chunks containing all three?



Answer Relevancy

Checks whether the generated answer actually addresses the user's question.
"""
