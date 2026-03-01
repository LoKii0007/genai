from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()


#chat
llm = ChatOllama(
    model="granite4"
)

# res = llm.invoke("move combos of king in tekken7")

# print(res)

#groq
# llmGroq = ChatGroq(model_name="openai/gpt-oss-120b")
# groqRes = llmGroq.invoke("kya be laude")
# print(groqRes)

#agent

# def get_weather(city:str) -> str :
#     """Get weather for a given city"""
#     return f"its always sunny in {city}!"

# agent = create_agent(
#     model = llm,
#     tools=[get_weather],
#     system_prompt= "You are a helpfull assistant"
# )

# response = agent.invoke({
#     "messages": [
#         {
#             "role": "user",
#             "content": "what is the weather in sf"
#         }
#     ]
# })

# print(response["messages"][-1].content)

prompt = """
from the below news articcle , extract revenue and eps in JSON format containing the following keys: 'revenue_actual', 'revenue_expected', 'eps_actual', 'eps_expected'. 
Only return the valid JSON. No preamble
Article 
======
{article}
"""

pt = PromptTemplate.from_template(prompt)

chain = pt | llm

article_text= """
GlobalTech Inc. reported actual revenue for Q3 amounting to $500 million, surpassing market analysts' expectations by $50 million. This growth is attributed to increased sales        
across its product lines and strategic expansions in emerging markets.
"""

chain_res = chain.invoke({"article":article_text})
print(chain_res.content)