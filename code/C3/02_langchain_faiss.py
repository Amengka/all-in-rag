from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

# 1. 示例文本和嵌入模型
texts = [
    "张三是法外狂徒",
    "FAISS是一个用于高效相似性搜索和密集向量聚类的库。",
    "LangChain是一个用于开发由语言模型驱动的应用程序的框架。"
]
docs = [Document(page_content=t) for t in texts]
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

# 2. 创建向量存储并保存到本地
vectorstore = FAISS.from_documents(docs, embeddings)

local_faiss_path = "./faiss_index_store"
vectorstore.save_local(local_faiss_path)

print(f"FAISS index has been saved to {local_faiss_path}")

# 3. 加载索引并执行查询
# 加载时需指定相同的嵌入模型，并允许反序列化
loaded_vectorstore = FAISS.load_local(
    local_faiss_path,
    embeddings,
    allow_dangerous_deserialization=True
)

# 执行相似性搜索
query = "FAISS是做什么的？"
results = loaded_vectorstore.similarity_search(query, k=1)

print(f"\n查询: '{query}'")
print("相似度最高的文档:")
for doc in results:
    print(f"- {doc.page_content}")

# 4. 使用 Retriever 检索，复用上面加载的 FAISS 索引和同一个问题。
# 上面的 similarity_search(query, k=1) 在搜索时传入 k。
# 这里先配置检索器，之后可以用同一套参数查询不同的问题。
retriever = loaded_vectorstore.as_retriever(
    search_type="similarity",  # 使用与上面相同的相似度搜索
    search_kwargs={"k": 1},    # 返回最相关的 1 条文档
)

# 调用 invoke 时才执行检索。两种写法都返回 Document 列表。
retriever_results = retriever.invoke(query)

print(f"\nRetriever 查询: '{query}'")
print("相似度最高的文档:")
for doc in retriever_results:
    print(f"- {doc.page_content}")
