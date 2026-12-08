from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()


embedding_model=OpenAIEmbeddings()

vectorstores=Chroma(
   persist_directory= "chroma_db",
   embedding_function=embedding_model

)

llm=ChatMistralAI(model="mistral-small-latest")

retriever=vectorstores.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":4,
        "fetch_k":10,
        "lambda_mult":0.5
    }
)

prompts=ChatPromptTemplate.from_messages([
    ("system","""
     You are a PDF QA assistant.

Answer questions only using the content retrieved from the PDF.

- If the answer is found in the PDF, provide the answer clearly.
- If the answer is not found in the PDF, reply:
  "The answer is not available in the provided PDF."
- Do not use outside knowledge or make assumptions.
- Keep answers concise and based only on the PDF context.


   """),
   ("human",
    """
    Context:
    {context}

    Question:
    {question}
    """)
])

print("Rag system created")
print("press 0 to exit ")

while True:
    query=input("you: ")
    if query=="0":
        break
    docs=retriever.invoke(query)
    context="\n\n".join([d.page_content for d in docs])

    final_prompt=prompts.invoke({
        "context":context,
        "question":query
    })

    response=llm.invoke(final_prompt)

    print(f"\n AI: {response.content}")
    

    


