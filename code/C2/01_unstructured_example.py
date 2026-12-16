from unstructured.partition.auto import partition
from unstructured.partition.pdf import partition_pdf

# PDF文件路径
pdf_path = "../../data/C2/pdf/rag.pdf"

# 使用Unstructured加载并解析PDF文档
# elements = partition(
#     filename=pdf_path,
#     content_type="application/pdf"
# )

# elements = partition_pdf(
#     filename=pdf_path,
#     content_type="application/pdf",
#     strategy="hi_res"
# )
elements = partition_pdf(
    filename=pdf_path,
    content_type="application/pdf",
    strategy="ocr_only"
)

# 打印解析结果
print(f"解析完成: {len(elements)} 个元素, {sum(len(str(e)) for e in elements)} 字符")

# 统计元素类型
from collections import Counter
types = Counter(e.category for e in elements)
print(f"元素类型: {dict(types)}")

# 显示所有元素
print("\n所有元素:")
for i, element in enumerate(elements, 1):
    print(f"Element {i} ({element.category}):")
    print(element)
    print("=" * 60)

# rag.pdf 实测结果（未指定 OCR 语言）
# fast（279 个元素）：直接读取文本层，速度最快，但把第 1 页的一段正文拆成了两个 Title。
# hi_res（224 个元素）：分析页面布局，将同一段保留为一个 NarrativeText，还识别出图片和表格。
# ocr_only（138 个元素）：将页面转成图片再识别，默认使用英文 OCR，导致大量中文乱码。
