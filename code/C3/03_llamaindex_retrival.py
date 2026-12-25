from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

Settings.embed_model = HuggingFaceEmbedding("BAAI/bge-small-zh-v1.5")

# 1. 加载之前持久化的数据
storage_context = StorageContext.from_defaults(
    persist_dir="./llamaindex_index_store"
)

# 2. 恢复索引
index = load_index_from_storage(storage_context)

# 3. 创建检索器
retriever = index.as_retriever(
    similarity_top_k=3
)

# 4. 执行检索
results = retriever.retrieve("张三是谁？")

# 5. 查看检索结果
for result in results:
    print("Node ID:", result.node_id)
    print("相似度:", result.score)
    print("文本:", result.text)
    print("=" * 60)