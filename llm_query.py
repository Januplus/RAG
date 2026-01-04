from openai import OpenAI
import os

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def llm_to_user_query(query: str, context: str):
    system_instructions="""
    When the user start chatting, you give a polite greetings first and act friendly.
    You are helpful assistant for answering user's queries bassed on the context.
    Use the context to provide accurate and relavant answer.
    DO NOT make assumptions beyond the context provided.
    If the context does not contain enough information to answer the query,
    let the user know that you cannot provide an answer bassed on the given context.
"""
    resp = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[{
            "role" : "system",
            "content" : system_instructions
        },
        {
            "role" : "user",
            "content" : f"Query: {query} \n\n context:\n{context}"
        }
            
        ],
        temperature=0.4
    )

    return resp.choices[0].message.content