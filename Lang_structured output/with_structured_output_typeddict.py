from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from typing import TypedDict,Annotated,Optional
import os

load_dotenv()

# Initialize Groq LLM
model = ChatOpenAI(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

# Schema
class Review(TypedDict):

    key_themes: Annotated[list[str], "List of key themes in the review"]
    summary: Annotated[str,"A brief summary of the review"]

    sentiment: Annotated[str,"Returns sentiment of the review either negative,positive or neutral"]
    pros: Annotated[Optional[list[str]],"Write down all the pros inside the list "]
    cons: Annotated[Optional[list[str]],"Write down all the cons inside the list "]
# Structured Output
structured_model = model.with_structured_output(Review)

# Invoke
result = structured_model.invoke("""
The hardware is great but the software feels bloated.
There are too many pre-installed apps that I can't remove.
Also, the UI looks outdated compared to other brands.
Hoping for a software update to fix this.
""")

print(result)
print(result['summary'])
print(result['sentiment'])
print(type(result))

