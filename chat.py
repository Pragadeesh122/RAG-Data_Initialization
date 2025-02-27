import os
import asyncio
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, HumanMessageChunk,AIMessageChunk
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM
from rag import get_vector_store



load_dotenv()
messages = []
gemini_api_key = os.environ['GOOGLE_API_KEY']

vector_store = get_vector_store()

essential_oils = ["Ocimum Canum Basil Oil","Ocimum Sanctum","Citronella","Turmeric Leaf Oil","GingerGrass Sukkanari","Eucalyptus Oil","LemonGrass Oil","Palmarosa Oil","Ginger Grass Oil Sofia","Citridora","Davana"]

async def main():

    query = input("*****Ask Your questions! Happy to help******** :")

    if query.lower() == "exit":
        return "exit"
    

    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash-exp", api_key=gemini_api_key)

    refine_prompt = f"""Given this question: '{query}'
    And this list of essential oils: {essential_oils}
    Which essential oil(s) is the question about? Return just the name(s) of the oil(s).
    If no specific oil is mentioned, return 'none'."""

    identification_oil = llm.invoke([HumanMessage(content=refine_prompt)])
    identified_oil = identification_oil.content
 

    if identified_oil:
        print(f"Technical_datasheet/Technical Data Sheet - {identified_oil}.pdf")
        results = vector_store.similarity_search(query,k=5, filter={
            "source": f"Technical_datasheet/Technical Data Sheet - {identified_oil}.pdf"
        })
    else:
        results = vector_store.similarity_search(query,k=5)
    

    print(results)
    
    for res in results:
        print(f"* {res.page_content}  [{res.metadata.get('source')}]")


    prompt = f"""Based on the following technical information about essential oils:

        {results}

        Please answer this question: {query}
        Provide a clear and complete answer focusing only on relevant information."""
    
    messages.append(HumanMessage(content=prompt))
    response = llm.invoke(messages)
    messages.append(AIMessage(content=response.content))
    print('\n\n')
    print("*************************Gemini Response***************************")
    print(response.content, end="", flush=True)
    print("\n")

if __name__ == "__main__":
    while True:   
        value = asyncio.run(main())
        if value == "exit":
            break;