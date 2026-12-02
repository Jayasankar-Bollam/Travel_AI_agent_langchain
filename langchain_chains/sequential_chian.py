import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# 1. Initialize Model
model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    temperature=0.7,
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# 2. Initialize Output Parser
parser = StrOutputParser()

# 3. First Prompt
prompt1 = PromptTemplate(
    template="Generate a short and interesting story idea about {topic}.",
    input_variables=["topic"]
)

# 4. Second Prompt
prompt2 = PromptTemplate(
    template="Generate a creative title for this story idea:\n{story}",
    input_variables=["story"]
)

# 5. Create Individual Chains
chain = prompt1 | model | parser | prompt2 | model | parser



# 6. Create Sequential Chain
#final_chain = chain1 | (lambda story: {"story": story}) | chain2

# 7. Execute Chain
result = chain.invoke({"topic": "Artificial Intelligence"})

#print("\nGenerated Story Title:")
print(result)

chain.get_graph().print_ascii()