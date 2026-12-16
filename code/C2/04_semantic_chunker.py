from langchain_experimental.text_splitter import SemanticChunker
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import TextLoader

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",
    model_kwargs={'device': 'cpu'},
    encode_kwargs={'normalize_embeddings': True}
)

# 初始化 SemanticChunker
text_splitter = SemanticChunker(
    embeddings,
    breakpoint_threshold_type="percentile" # 也可以是 "standard_deviation", "interquartile", "gradient"
)

# text_splitter = SemanticChunker(
#     embeddings,
#     buffer_size=1,
#     breakpoint_threshold_type="percentile",
#     breakpoint_threshold_amount=90,
#     sentence_split_regex=r"(?<=[。！？])\s*(?=\S)" # 中文标点正则
# )

loader = TextLoader("../../data/C2/txt/蜂医.txt", encoding="utf-8")
documents = loader.load()

docs = text_splitter.split_documents(documents)

print(f"文本被切分为 {len(docs)} 个块。\n")
print("--- 前2个块内容示例 ---")
for i, chunk in enumerate(docs[:2]):
    print("=" * 60)
    print(f'块 {i+1} (长度: {len(chunk.page_content)}):\n"{chunk.page_content}"')

# 3.3 语义分块：如何选择断点识别方法（breakpoint_threshold_type）
# percentile（百分位法）：适合百科、博客等多主题文章，按语义距离排名选断点，方便调节切分频率。
# standard_deviation（标准差法）：适合语义变化平稳的长篇报告，只想在明显跳跃处切分时可用。短文用默认值可能不分块。
# interquartile（四分位距法）：适合夹杂少量广告、页脚的网页或 PDF，极端距离对四分位距的影响较小。
# gradient（梯度法）：适合术语重复、子主题相近的专业教材，能捕捉语义距离突然上升的位置，但也容易受噪声干扰。
