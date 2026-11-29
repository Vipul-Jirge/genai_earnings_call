import os

from dotenv import load_dotenv
from groq import Groq

from earnings_rag.paths import ROOT

load_dotenv(ROOT / ".env")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

class GroqLLM:
  def __init__(self):
    self.GROQ_API_KEY = GROQ_API_KEY

  def api_call(self, system_prompt, user_prompt, reasoning_effort="low"):
    client = Groq(api_key=self.GROQ_API_KEY)
    response = client.chat.completions.create(
        model="qwen/qwen3.8-27b", # openai/gpt-oss-120b
        messages=[
          {
            "role": "system",
            "content": system_prompt
          },
          {
            "role": "user",
            "content": user_prompt
          }
        ],
        temperature=0.1,
        max_completion_tokens=2048,
        top_p=0.95,
        reasoning_effort=reasoning_effort,
        stop=None
    )
    return response.choices[0].message.content

if __name__ == "__main__":
    groq_llm = GroqLLM()
    print(groq_llm.api_call(system_prompt="", user_prompt="hi"))