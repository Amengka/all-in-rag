from pathlib import Path

from langchain.text_splitter import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader

file_path = Path(__file__).resolve().parents[2] / "docs/chapter2/05_text_chunking.md"
loader = TextLoader(str(file_path), encoding="utf-8")
document = loader.load()[0]

# 第一步：按 Markdown 标题分块。标题保存在 metadata 中，正文保存在 page_content 中。
headers_to_split_on = [
    ("#", "一级标题"),
    ("##", "二级标题"),
    ("###", "三级标题"),
    ("####", "四级标题"),
]
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=True,
)
sections = markdown_splitter.split_text(document.page_content)

print(f"按标题分块后，全文共 {len(sections)} 个块。")
for i, section in enumerate(sections, 1):
    title_path = " > ".join(section.metadata.values())
    print(f"{i}. {title_path}（{len(section.page_content)} 字符）")

# 第二步：沿用 3.2 的递归字符分块器，在每个标题块内部切分。
# split_documents 会让小块继承所属章节的标题信息。
text_splitter = RecursiveCharacterTextSplitter(
    separators=["\n\n", "\n", "。", "，", " ", ""],
    chunk_size=200,
    chunk_overlap=10,
    keep_separator="end",
)
chunks = text_splitter.split_documents(sections)
print(f"\n递归分块后，全文共 {len(chunks)} 个块。")

# 只展示 3.4 节的前三个小块，比较它们的标题路径和正文。
examples = [chunk for chunk in chunks if chunk.metadata.get("三级标题", "").startswith("3.4 ")]
print(f"其中 3.4 节有 {len(examples)} 个小块，以下展示前三个。")
for i, chunk in enumerate(examples[:3], 1):
    print("=" * 60)
    print(f"块 {i}（{len(chunk.page_content)} 字符）")
    print("标题元数据：", chunk.metadata)
    print("正文：", chunk.page_content)
