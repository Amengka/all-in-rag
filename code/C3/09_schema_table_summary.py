"""09：同一业务中，结构相同的表共享一份 LLM 摘要，再用 Python 填入各表信息。

python 09_schema_table_summary.py --summary-only  # 生成或复用摘要，不执行问答
python 09_schema_table_summary.py                 # 复用摘要并运行与 08 相同的两步问答

生成摘要时只发送业务说明和字段结构。最终问答仍会向 DeepSeek 发送命中表格的内容。
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from llama_index.core import Document, VectorStoreIndex
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.deepseek import DeepSeek


# 1. 路径相对于脚本，方便从项目根目录或 code/C3 运行。
HERE = Path(__file__).resolve().parent
EXCEL_FILE = HERE.parents[1] / "data/C3/excel/movie.xlsx"
CACHE_FILE = HERE / "movie_schema_summaries.json"  # 与 08 的缓存分开
MODEL = "deepseek-chat"
# 同名字段可能有不同的业务含义。这里假定整本 Excel 都是同一类电影资料。
DOMAIN = "电影资料，每行记录一部电影。评分人数表示参与评价的人数。"
PROMPT = """请用不超过 100 字的中文概括这类表的共同用途和支持的查询。
只输出通用摘要，不要写具体表名、年份、行数或电影名，这些信息由程序补充。
仅依据给定字段描述，不要把评分人数当成评分分数。
业务说明：{domain}
字段及类型：{columns}"""


def save_cache(cache):
    """先写临时文件，再替换正式文件。写入中断时仍有上次成功的缓存。"""
    temp = CACHE_FILE.with_suffix(".json.tmp")
    temp.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(CACHE_FILE)


# 2. 08 用表名查缓存。09 用 Schema（字段名和类型）查找共享的业务摘要。
def get_schema_summary(df, cache, llm):
    # 排序后再序列化，单独调整 Excel 列顺序不会产生一份新摘要。
    schema = {
        str(col): str(dtype) 
        for col, dtype in df.dtypes.items()
        }
    columns = json.dumps(schema, ensure_ascii=False, sort_keys=True)
    prompt = PROMPT.format(domain=DOMAIN, columns=columns)

    # 模型、提示词、业务说明或字段结构变化时重新生成。
    # 表名、行数和具体记录不参与计算，否则不同年份就无法共享缓存。
    key = hashlib.sha256(f"{MODEL} | {prompt}".encode("utf-8")).hexdigest()
    schemas = cache["schemas"]
    if key in schemas and schemas[key]["summary"].strip():
        print(f"[复用] Schema {key[:8]}")
        return key, schemas[key]["summary"]

    if llm is None:
        raise RuntimeError("发现未缓存的 Schema，请先设置 DEEPSEEK_API_KEY。")

    print(f"[生成] Schema {key[:8]}，调用 DeepSeek ...", flush=True)
    summary = llm.complete(prompt).text.strip()
    if not summary:
        raise ValueError("模型返回了空摘要，本次结果不会写入缓存。")

    schemas[key] = {"model": MODEL, "columns": schema, "summary": summary}
    save_cache(cache)  # 每生成一种结构就保存一次，中途停止也能复用已完成的部分。
    return key, summary


# 3. 一种 Schema 可以对应多张表。每张表仍有自己的摘要文档和内容文档。
def build_documents(llm):
    if CACHE_FILE.exists():
        cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    else:
        cache = {"schemas": {}, "sheets": {}}

    sheets = {}
    summary_docs, content_docs = [], []
    with pd.ExcelFile(EXCEL_FILE) as xls:
        for sheet in xls.sheet_names:
            df = pd.read_excel(xls, sheet_name=sheet)
            if "评分人数" in df.columns:
                counts = df["评分人数"].astype(str).str.replace("人评价", "", regex=False)
                df["评分人数"] = pd.to_numeric(counts, errors="coerce").astype("Int64")

            # 共享部分只由 Schema 决定。27 张同结构的电影表首次只需生成一次。
            key, common = get_schema_summary(df, cache, llm)

            # 每次都从当前 Excel 重新填入具体信息。增删行只更新模板和正文，不调用 LLM。
            year = sheet.removeprefix("年份_")
            summary = f"工作表：{sheet}。{year}年电影，共 {len(df)} 条记录。{common}"
            print(f"  {summary}")
            sheets[sheet] = {"schema_key": key, "row_count": len(df), "summary": summary}

            # schema_key 用于查找通用摘要，sheet_name 用于取回某一张表，不能混用。
            metadata = {"sheet_name": sheet}
            summary_docs.append(Document(text=summary, metadata=metadata))
            content_docs.append(Document(
                text=df.to_string(index=False, na_rep="未知"), metadata=metadata
            ))

    # JSON 中 schemas 保存可复用的通用摘要，sheets 保存当前各表的最终摘要，方便对照。
    if sheets != cache["sheets"]:
        cache["sheets"] = sheets
        save_cache(cache)
    print(f"本次使用 {len({s['schema_key'] for s in sheets.values()})} 种 Schema。")
    return summary_docs, content_docs


# 4. 保留 v2 的两阶段查询。缓存保存摘要文本，每次问答仍会在本地构建向量索引。
def ask(query, summary_docs, content_docs, llm):
    embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")
    summary_index = VectorStoreIndex(summary_docs, embed_model=embed_model)
    content_index = VectorStoreIndex(content_docs, embed_model=embed_model)

    # 第一步用摘要选表。自动生成的摘要措辞不同，单靠向量排名可能选错年份。
    hits = summary_index.as_retriever(similarity_top_k=1).retrieve(query)
    if not hits:
        return "没有找到对应的工作表。"
    matched = hits[0].node.metadata["sheet_name"]
    print(f"摘要检索 Top 1：{matched}")

    # 单年份问题额外核对表名，避免把相邻年份的电影交给 LLM。
    years = set(re.findall(r"(\d{4})年", query))
    if len(years) > 1:
        raise ValueError("本例每次只查询一个年份。")
    if years:
        expected = "年份_" + years.pop()
        if expected not in {doc.metadata["sheet_name"] for doc in summary_docs}:
            return "没有找到对应年份的工作表。"
        if matched != expected:
            print(f"按问题中的明确年份纠正为 {expected}")
            matched = expected

    print(f"最终选表：{matched}")

    # 第二步用同一表名取回完整内容。LLM 根据实际电影记录回答，不靠摘要猜最值。
    filters = MetadataFilters(filters=[ExactMatchFilter(key="sheet_name", value=matched)])
    retriever = content_index.as_retriever(similarity_top_k=1, filters=filters)
    engine = RetrieverQueryEngine.from_args(retriever, llm=llm)
    return engine.query(query)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-only", action="store_true", help="只生成或读取摘要，跳过建索引和问答")
    args = parser.parse_args()

    load_dotenv()
    key = os.getenv("DEEPSEEK_API_KEY")
    llm = DeepSeek(model=MODEL, api_key=key, temperature=0.1) if key else None
    print(f"摘要缓存：{CACHE_FILE}")
    summaries, contents = build_documents(llm)
    print(f"\n已准备 {len(summaries)} 份摘要。")

    if args.summary_only:
        return
    if llm is None:
        raise RuntimeError("最终问答需要 DEEPSEEK_API_KEY。只查看缓存请加 --summary-only。")

    query = "1994年评分人数最少的电影是哪一部？"
    print(f"问题：{query}")
    print("最终回答：", ask(query, summaries, contents, llm))


if __name__ == "__main__":
    main()
