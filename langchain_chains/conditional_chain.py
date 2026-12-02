import os

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnableBranch, RunnableLambda

from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

# 1. Initialize Model
model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    temperature=0.7,
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

parser = StrOutputParser()

# 2. Define Pydantic Schema
class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Give the sentiment of the feedback"
    )

parser2 = PydanticOutputParser(pydantic_object=Feedback)

# 3. Classification Prompt
prompt1 = PromptTemplate(
    template="""
    Classify the sentiment of the following feedback
    into positive or negative.

    Feedback: {feedback}

    {format_instruction}
    """,
    input_variables=["feedback"],
    partial_variables={
        "format_instruction": parser2.get_format_instructions()
    }
)

# 4. Classification Chain
classifier_chain = prompt1 | model | parser2

# 5. Positive Feedback Prompt
prompt2 = PromptTemplate(
    template="Write an appropriate response to this positive feedback: {feedback}",
    input_variables=["feedback"]
)

# 6. Negative Feedback Prompt
prompt3 = PromptTemplate(
    template="Write an appropriate response to this negative feedback: {feedback}",
    input_variables=["feedback"]
)

# 7. Conditional Branch
branch_chain = RunnableBranch(
    (
        lambda x: x.sentiment == "positive",
        prompt2 | model | parser
    ),
    (
        lambda x: x.sentiment == "negative",
        prompt3 | model | parser
    ),
    RunnableLambda(lambda x: "Could not find sentiment")
)

# 8. Final Chain
chain = classifier_chain | branch_chain

# 9. Execute
result = chain.invoke({
    "feedback": "This is a beautiful phone"
})

print(result)

# 10. Visualize
chain.get_graph().print_ascii()