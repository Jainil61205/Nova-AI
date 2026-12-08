
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

print("\nAVAILABLE GEMINI MODELS\n")

try:
    for model in client.models.list():
        print(
            "Model:", model.name,
            "| Input:", model.supported_actions
        )

except Exception as e:
    print("ERROR:", e)
