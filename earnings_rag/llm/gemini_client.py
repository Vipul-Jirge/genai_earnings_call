import os

from dotenv import load_dotenv
from google import genai

from earnings_rag.paths import ROOT

load_dotenv(ROOT / ".env")

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

try:
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents="Just say hi"
    )

    print("\nAPI connection successful!")
    print("\nGemini Response:")
    print(response.text)

except Exception as e:
    print("\nGemini API call failed!")
    print(f"Error: {e}")

finally:
    client.close()
