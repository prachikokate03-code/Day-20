from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Step 1: Load PDF
loader = PyPDFLoader("sample.pdf")  # Replace with your PDF filename
documents = loader.load()

# Step 2: Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

print("Total Chunks:", len(chunks))

# Step 3: Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 4: Create FAISS vector database
db = FAISS.from_documents(chunks, embeddings)

# Save the database
db.save_local("faiss_index")

print("FAISS database created successfully!")

# Step 5: Load FAISS database
db = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# Step 6: Ask user for a query
query = input("Enter your question: ")

# Step 7: Retrieve Top 3 similar chunks
results = db.similarity_search_with_score(query, k=3)

print("\nTop 3 Results:\n")

for i, (doc, score) in enumerate(results, start=1):
    print(f"Result {i}")
    print(f"Similarity Score: {score}")
    print(doc.page_content)
    print("-" * 60)