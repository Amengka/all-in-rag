import torch
from visual_bge.visual_bge.modeling import Visualized_BGE

model = Visualized_BGE(model_name_bge="BAAI/bge-base-en-v1.5",
                      model_weight="../../models/bge/Visualized_base_en_v1.5.pth")
model.eval()

# with torch.no_grad():
#     text_emb = model.encode(text="datawhale开源组织的logo")
#     img_emb_1 = model.encode(image="../../data/C3/imgs/datawhale01.png")
#     multi_emb_1 = model.encode(image="../../data/C3/imgs/datawhale01.png", text="datawhale开源组织的logo")
#     img_emb_2 = model.encode(image="../../data/C3/imgs/datawhale02.png")
#     multi_emb_2 = model.encode(image="../../data/C3/imgs/datawhale02.png", text="datawhale开源组织的logo")

with torch.no_grad():
    text_emb = model.encode(text="blue whale")
    img_emb_1 = model.encode(image="../../data/C3/imgs/datawhale01.png")
    multi_emb_1 = model.encode(image="../../data/C3/imgs/datawhale01.png", text="blue whale")
    img_emb_2 = model.encode(image="../../data/C3/imgs/datawhale02.png")
    multi_emb_2 = model.encode(image="../../data/C3/imgs/datawhale02.png", text="blue whale")

# 计算相似度
sim_1 = img_emb_1 @ img_emb_2.T
sim_2 = img_emb_1 @ multi_emb_1.T
sim_3 = text_emb @ multi_emb_1.T
sim_4 = multi_emb_1 @ multi_emb_2.T

print("=== 相似度计算结果 ===")
print(f"纯图像 vs 纯图像: {sim_1}")
print(f"图文结合1 vs 纯图像: {sim_2}")
print(f"图文结合1 vs 纯文本: {sim_3}")
print(f"图文结合1 vs 图文结合2: {sim_4}")

# 向量信息分析
print("\n=== 嵌入向量信息 ===")
print(f"多模态向量维度: {multi_emb_1.shape}")
print(f"图像向量维度: {img_emb_1.shape}")
print(f"多模态向量示例 (前10个元素): {multi_emb_1[0][:10]}")
print(f"图像向量示例 (前10个元素):   {img_emb_1[0][:10]}")

# 将 5 个向量按行拼成 [5, 768] 的矩阵。相似度矩阵的行和列都按以下顺序排列。
embeddings = torch.cat([
    text_emb,     # 第 1 行 / 列：纯文本
    img_emb_1,    # 第 2 行 / 列：图片 1
    img_emb_2,    # 第 3 行 / 列：图片 2
    multi_emb_1,  # 第 4 行 / 列：图片 1 + 文本
    multi_emb_2,  # 第 5 行 / 列：图片 2 + 文本
], dim=0)

# 模型已将向量归一化，点积就是余弦相似度。[5, 768] @ [768, 5] 得到 [5, 5]。
similarity_matrix = embeddings @ embeddings.T

# Python 索引从 0 开始。例如 [1, 2] 是第 2 行第 3 列，对应图片 1 与图片 2 的相似度。
# sim_1 对应 [1, 2]，sim_2 对应 [1, 3]，sim_3 对应 [0, 3]，sim_4 对应 [3, 4]。
print("\n=== 余弦相似度矩阵 ===")
print("向量矩阵维度：", embeddings.shape)
print("行列顺序：纯文本、图片 1、图片 2、图文 1、图文 2")
print(similarity_matrix)
