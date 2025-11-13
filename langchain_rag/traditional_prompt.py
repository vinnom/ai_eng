from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


def traditional_prompt():
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    question = "qual é a política de home office da nossa empresa?"
    prompt = ChatPromptTemplate.from_template(
        f"responda a seguinte pergunte: {question}"
    )
    chain = prompt | llm
    response = chain.invoke({"question": question})
    print(response.content)
