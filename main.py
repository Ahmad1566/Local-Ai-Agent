from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever

# mentioned the model u wanna use
model = OllamaLLM(model="llama3.2")
# what we want the model actually do explain in template
template = """
You are an exeprt in answering questions about a pizza restaurant

Here are some relevant reviews: {reviews}

Here is the question to answer: {question}
"""
# Able to pass in a review variable and a question variable to the template
prompt = ChatPromptTemplate.from_template(template)
# Pipe prompt into the model to form a runnable chain
chain = prompt | model
# Main loop for user interaction
while True:
    print("\n\n-------------------------------")
    question = input("Ask your question (q to quit): ")
    print("\n\n")
    if question == "q":
        break
# Before invoking the chain, we need to retrieve relevant reviews from the vector database based on the user's question
    reviews = retriever.invoke(question)
    result = chain.invoke({"reviews": reviews, "question": question})
    print(result)

