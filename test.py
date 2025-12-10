import torch

# 模拟id2score[idx]的数据
id2score_idx = [0.5, 0.6, 0.7]

# --------------------
# 错误写法：多套了一层[]
# --------------------
wrong_tensor = torch.tensor([id2score_idx])  # shape是(1, 3)
wrong_std = torch.std(wrong_tensor)
print(f"错误写法的tensor shape: {wrong_tensor.shape}")
print(f"错误写法的std结果: {wrong_std.item()}")

# --------------------
# 正确写法：直接传入列表
# --------------------
correct_tensor = torch.tensor(id2score_idx)  # shape是(3,)
correct_std = torch.std(correct_tensor)
print(f"\n正确写法的tensor shape: {correct_tensor.shape}")
print(f"正确写法的std结果: {correct_std.item()}")