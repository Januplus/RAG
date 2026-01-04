from embedder import user_query
from vectorstore import user_query_to_vector
from llm_query import llm_to_user_query

def run(query: str):
    embedding = user_query(query)
    context = user_query_to_vector(embedding,namespace="hr_policy")
    response = llm_to_user_query(query, context)
    print(response)
    


if __name__ == "__main__":
    query = "What kind of leave you have."
    run(query)