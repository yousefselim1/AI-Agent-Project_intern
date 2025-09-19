# import fitz  # PyMuPDF
# import requests
# from sentence_transformers import SentenceTransformer
# import chromadb
# from chromadb.config import Settings
# import uuid
# import chromadb
# from chromadb.utils import embedding_functions

# # ========== 1. PDF Loader ==========
# def extract_text_from_pdf(pdf_path):
#     doc = fitz.open(pdf_path)
#     text = ""
#     for page in doc:
#         text += page.get_text("text") + "\n"
#     return text

# # تقسيم النص إلى مقاطع
# def chunk_text(text, chunk_size=500):
#     words = text.split()
#     chunks = []
#     for i in range(0, len(words), chunk_size):
#         chunk = " ".join(words[i:i+chunk_size])
#         chunks.append(chunk)
#     return chunks

# # ========== 2. Embeddings + Vector DB ==========


# def create_vector_db(chunks):
#     # استخدم persistent client بدل الطريقة القديمة
#     client = chromadb.PersistentClient(path="./db")

#     # اختر embedder (مثلاً OpenAI أو SentenceTransformers)
#     embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

#     # أنشئ أو استرجع الـ collection
#     collection = client.get_or_create_collection(
#         name="book_chunks",
#         embedding_function=embedder
#     )

#     # ضيف الداتا للـ collection
#     for i, chunk in enumerate(chunks):
#         collection.add(
#             documents=[chunk],
#             ids=[str(i)]
#         )

#     return collection, embedder


# # استرجاع المقاطع
# def retrieve_relevant_chunks(query, collection, embedder, top_k=3):
#     query_emb = embedder.encode([query]).tolist()[0]
#     results = collection.query(query_embeddings=[query_emb], n_results=top_k)
#     return results["documents"][0]

# # ========== 3. اتصال مع LM Studio ==========
# def query_llama(context, user_instruction):
#     url = "http://localhost:1234/v1/chat/completions"  # LM Studio server
#     headers = {"Content-Type": "application/json"}
    
#     data = {
#         "model": "local-model",  # اسم النموذج في LM Studio
#         "messages": [
#             {"role": "system", "content": "أجب دائماً بالإنجليزية الصحيحة المناسبة لمعلمي اللغة الإنجليزية."},
#             {"role": "user", "content": f"Context:\n{context}\n\nTask: {user_instruction}"}
#         ],
#         "temperature": 0.3
#     }
    
#     response = requests.post(url, headers=headers, json=data)
#     return response.json()["choices"][0]["message"]["content"]

# # ========== 4. Main Workflow ==========
# def main():
#     # 1. تحميل كتاب / PDF
#     pdf_path = r"C:\Users\DELL\Desktop\chatbot\elos.pdf"  # ضع هنا اسم الكتاب
#     text = extract_text_from_pdf(pdf_path)
#     chunks = chunk_text(text)
    
#     # 2. بناء قاعدة بيانات
#     collection, embedder = create_vector_db(chunks)
    
#     # 3. استعلام من المعلم
#     teacher_query = "Generate 5 critical thinking questions for students from Chapter 2"
#     relevant_chunks = retrieve_relevant_chunks(teacher_query, collection, embedder)
    
#     # 4. توليد الأسئلة من LLaMA
#     context = "\n".join(relevant_chunks)
#     output = query_llama(context, teacher_query)
    
#     print("\n📘 Generated Questions:\n")
#     print(output)

# if __name__ == "__main__":
#     main()



# import torch
# import torch
# print(torch.__version__)         # should say 2.x (not +cpu)
# print(torch.version.cuda)        # should say 11.8
# print(torch.cuda.is_available()) # should be True
# print(torch.cuda.get_device_name(0)) # should show Quadro M1200




# import ray

# # Connect to the GPU server
# ray.init(address="ray://172.20.44.110:10001")

# @ray.remote
# def say_hello(name):
#     return f"Hello {name}, I’m running on the Ray GPU server!"

# print(ray.get(say_hello.remote("Tarek")))


from openai import OpenAI

client = OpenAI(
  base_url="https://openrouter.ai/api/v1",
  api_key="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",
)

completion = client.chat.completions.create(
  extra_headers={
    "HTTP-Referer": "<YOUR_SITE_URL>", # Optional. Site URL for rankings on openrouter.ai.
    "X-Title": "<YOUR_SITE_NAME>", # Optional. Site title for rankings on openrouter.ai.
  },
  extra_body={},
  model="deepseek/deepseek-r1:free",
  messages=[
    {
      "role": "user",
      "content": "What is the meaning of life?"
    }
  ]
)
print(completion.choices[0].message.content)