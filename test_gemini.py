from google import genai

client = genai.Client(vertexai=True)

response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents="Explain RAG in one sentence"
)

print(response.text)