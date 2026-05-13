from datasets import Dataset

from ragas import evaluate
from langchain_google_vertexai import ChatVertexAI
from langchain_google_vertexai import VertexAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper

from ragas.llms import LangchainLLMWrapper

# from ragas.metrics.collections import (
#     faithfulness,
#     answer_relevancy,
#     context_precision,
#     context_recall
# )
from ragas.metrics import (

    Faithfulness,

    AnswerRelevancy,

    ContextPrecision,

    ContextRecall
)

from app.generation.gemini_generator import GeminiGenerator


# INITIALIZE GENERATOR
generator = GeminiGenerator(
    vector_db="qdrant"
)


# TEST QUESTIONS + GROUND TRUTH
evaluation_data = [

    {
        "question": "What was IFC's total disbursement in FY24?",

        "ground_truth":
        "IFC disbursed $19.1 billion in FY24."
    },

    {
        "question": "What was IFC's net income in FY24?",

        "ground_truth":
        "IFC's net income was $1.5 billion in FY24."
    },

    {
        "question": "What was IFC's total commitments in FY24?",

        "ground_truth":
        "IFC committed $56.1 billion in FY24."
    }
]


questions = []
answers = []
contexts = []
ground_truths = []


# GENERATE ANSWERS
for item in evaluation_data:

    question = item["question"]

    ground_truth = item["ground_truth"]

    print(f"\nProcessing Question:\n{question}")

    answer, retrieved_docs = generator.generate_response(
        question
    )

    retrieved_contexts = [
        doc.page_content
        for doc in retrieved_docs
    ]

    questions.append(question)

    answers.append(answer)

    contexts.append(retrieved_contexts)

    ground_truths.append(ground_truth)


# CREATE DATASET
dataset = Dataset.from_dict({

    "question": questions,

    "answer": answers,

    "contexts": contexts,

    "ground_truth": ground_truths
})


# RUN RAGAS EVALUATION
evaluator_llm = LangchainLLMWrapper(

    ChatVertexAI(
        model_name="gemini-2.0-flash"
    )
)
evaluator_embeddings = LangchainEmbeddingsWrapper(

    VertexAIEmbeddings(
        model_name="text-embedding-005"
    )
)
result = evaluate(

    dataset=dataset,

    # metrics=[

    #     faithfulness(),
    #     answer_relevancy(),
    #     context_precision(),
    #     context_recall()
    # ],
    metrics=[

    Faithfulness(),

    AnswerRelevancy(),

    ContextPrecision(),

    ContextRecall()
    ],

    llm=evaluator_llm,
    embeddings=evaluator_embeddings
)


# PRINT RESULTS
print("\n=========== RAGAS RESULTS ===========\n")

print(result)