# GRPO 优势值计算公式详解

## 公式说明

根据论文中的定义，GRPO（Group Relative Policy Optimization）的优势值计算公式为：

$$A_t = A(\mathcal{M}_t, c_t, a_t) = \frac{r_t - \mu_{\text{group}}}{\sigma_{\text{group}} + \epsilon}$$

其中：
- $r_t$ 是动作 $a_t$ 在步骤 $t$ 获得的最终奖励
- $r_t = r_1 + r_{2,t} + \beta r_3 + \gamma r_{4,t}$（由四个不同的奖励组成）
- $\mu_{\text{group}}$ 是采样动作组内奖励的均值
- $\sigma_{\text{group}}$ 是采样动作组内奖励的标准差
- $\epsilon$ 是数值稳定性常数（通常为 $10^{-6}$）

## 核心思想

GRPO 的核心思想是**组内相对比较**：
- 不是使用绝对奖励值，而是将每个响应的奖励与同组内其他响应的平均奖励进行比较
- 通过除以标准差进行归一化，使得优势值具有更好的数值稳定性
- 这样可以减少不同 prompt 之间奖励尺度差异的影响

## 计算步骤

根据代码实现（`verl/trainer/ppo/core_algos.py`），计算过程如下：

1. **计算每个响应的总奖励**：`scores = token_level_rewards.sum(dim=-1)`
   - 每个响应（可能来自不同的 chunk）都有一个总奖励值

2. **按组（index/uid）分组**：将属于同一样本（相同 uid）的所有响应归为一组
   - 在 Mem-alpha 中，一个样本包含多个 chunks
   - 每个 chunk 有 `rollout.n` 个响应
   - 因此，一个组包含：`num_chunks × rollout.n` 个响应

3. **计算组内统计量**：
   - 均值：$\mu_{\text{group}} = \text{mean}(\{r_i | i \in \text{group}\})$
   - 标准差：$\sigma_{\text{group}} = \text{std}(\{r_i | i \in \text{group}\})$
   - 这些统计量是基于**整个样本的所有 chunks 的所有 rollout 响应**计算的

4. **计算优势值**：对每个响应，使用公式计算其优势值
   - 优势值反映该响应相对于整个样本组的表现

## Mem-alpha 中的 Chunk 和 Rollout 概念

在 Mem-alpha 训练中，需要理解以下关键概念：

1. **Sample（样本）**：一个完整的训练样本，包含多个 chunks 和对应的问答对
2. **Chunk（文本块）**：样本被分割成的多个文本块，每个 chunk 需要被处理和记忆
3. **Rollout（采样次数）**：对同一个 chunk，生成 `rollout.n` 个不同的响应
4. **UID（唯一标识符）**：每个样本有唯一的 uid，用于 GRPO 分组

**关键点**：在 GRPO 计算中，**同一个样本（相同 uid）的所有 chunks 的所有 rollout 响应会被分在同一组**进行优势值计算。

## 具体例子

### 场景设置

假设我们有一个训练样本，包含 2 个 chunks，设置 `rollout.n = 4`（即对每个 chunk 生成 4 个不同的响应）。

**示例数据：**
- **Sample ID (uid)**: "sample-001"
- **Chunk 数量**: 2
- **Rollout number**: 4（每个 chunk 生成 4 个响应）
- **数值稳定性常数**: $\epsilon = 10^{-6}$

**Chunk 1 的 4 个响应奖励：**
- Chunk1-响应1: $r_{1,1} = 0.8$
- Chunk1-响应2: $r_{1,2} = 0.6$
- Chunk1-响应3: $r_{1,3} = 0.9$
- Chunk1-响应4: $r_{1,4} = 0.5$

**Chunk 2 的 4 个响应奖励：**
- Chunk2-响应1: $r_{2,1} = 0.7$
- Chunk2-响应2: $r_{2,2} = 0.9$
- Chunk2-响应3: $r_{2,3} = 0.6$
- Chunk2-响应4: $r_{2,4} = 0.8$

### 计算过程

#### 步骤 1: 计算组内统计量

**重要**：在 Mem-alpha 中，同一个样本（相同 uid）的所有 chunks 的所有 rollout 响应会被分在同一组。

所以对于样本 "sample-001"，组内包含所有 8 个响应（2 个 chunks × 4 个 rollout）：

**组内奖励列表**: $[0.8, 0.6, 0.9, 0.5, 0.7, 0.9, 0.6, 0.8]$

**均值计算**:
$$\mu_{\text{group}} = \frac{0.8 + 0.6 + 0.9 + 0.5 + 0.7 + 0.9 + 0.6 + 0.8}{8} = \frac{5.8}{8} = 0.725$$

**标准差计算**:
$$\sigma_{\text{group}} = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(r_i - \mu)^2}$$

首先计算每个响应与均值的差的平方：
- $(0.8 - 0.725)^2 = 0.005625$
- $(0.6 - 0.725)^2 = 0.015625$
- $(0.9 - 0.725)^2 = 0.030625$
- $(0.5 - 0.725)^2 = 0.050625$
- $(0.7 - 0.725)^2 = 0.000625$
- $(0.9 - 0.725)^2 = 0.030625$
- $(0.6 - 0.725)^2 = 0.015625$
- $(0.8 - 0.725)^2 = 0.005625$

方差 = $\frac{0.005625 + 0.015625 + 0.030625 + 0.050625 + 0.000625 + 0.030625 + 0.015625 + 0.005625}{7} = \frac{0.155}{7} \approx 0.0221$

标准差 = $\sqrt{0.0221} \approx 0.1487$

#### 步骤 2: 计算每个响应的优势值

**Chunk 1 的响应：**

- **Chunk1-响应1** ($r_{1,1} = 0.8$):
$$A_{1,1} = \frac{0.8 - 0.725}{0.1487 + 10^{-6}} = \frac{0.075}{0.1487} \approx 0.504$$

- **Chunk1-响应2** ($r_{1,2} = 0.6$):
$$A_{1,2} = \frac{0.6 - 0.725}{0.1487 + 10^{-6}} = \frac{-0.125}{0.1487} \approx -0.841$$

- **Chunk1-响应3** ($r_{1,3} = 0.9$):
$$A_{1,3} = \frac{0.9 - 0.725}{0.1487 + 10^{-6}} = \frac{0.175}{0.1487} \approx 1.177$$

- **Chunk1-响应4** ($r_{1,4} = 0.5$):
$$A_{1,4} = \frac{0.5 - 0.725}{0.1487 + 10^{-6}} = \frac{-0.225}{0.1487} \approx -1.514$$

**Chunk 2 的响应：**

- **Chunk2-响应1** ($r_{2,1} = 0.7$):
$$A_{2,1} = \frac{0.7 - 0.725}{0.1487 + 10^{-6}} = \frac{-0.025}{0.1487} \approx -0.168$$

- **Chunk2-响应2** ($r_{2,2} = 0.9$):
$$A_{2,2} = \frac{0.9 - 0.725}{0.1487 + 10^{-6}} = \frac{0.175}{0.1487} \approx 1.177$$

- **Chunk2-响应3** ($r_{2,3} = 0.6$):
$$A_{2,3} = \frac{0.6 - 0.725}{0.1487 + 10^{-6}} = \frac{-0.125}{0.1487} \approx -0.841$$

- **Chunk2-响应4** ($r_{2,4} = 0.8$):
$$A_{2,4} = \frac{0.8 - 0.725}{0.1487 + 10^{-6}} = \frac{0.075}{0.1487} \approx 0.504$$

### 结果总结

| Chunk | 响应 | 奖励 ($r_t$) | 优势值 ($A_t$) | 解释 |
|-------|------|-------------|---------------|------|
| Chunk 1 | 响应1 | 0.8 | +0.504 | 略高于组内平均，优势值为正 |
| Chunk 1 | 响应2 | 0.6 | -0.841 | 低于组内平均，优势值为负 |
| Chunk 1 | 响应3 | 0.9 | +1.177 | 显著高于组内平均，优势值最大 |
| Chunk 1 | 响应4 | 0.5 | -1.514 | 显著低于组内平均，优势值最小 |
| Chunk 2 | 响应1 | 0.7 | -0.168 | 略低于组内平均，优势值为负 |
| Chunk 2 | 响应2 | 0.9 | +1.177 | 显著高于组内平均，优势值最大 |
| Chunk 2 | 响应3 | 0.6 | -0.841 | 低于组内平均，优势值为负 |
| Chunk 2 | 响应4 | 0.8 | +0.504 | 略高于组内平均，优势值为正 |

**组内统计**：
- 组内均值：$\mu_{\text{group}} = 0.725$
- 组内标准差：$\sigma_{\text{group}} \approx 0.1487$
- 组内响应总数：8（2 chunks × 4 rollouts）

### 关键观察

1. **跨 Chunk 分组**：在 Mem-alpha 中，**同一个样本的所有 chunks 的所有 rollout 响应被分在同一组**。这意味着：
   - Chunk 1 的响应会与 Chunk 2 的响应一起计算组内统计量
   - 优势值是相对于整个样本（所有 chunks）的表现，而不是单个 chunk

2. **相对性**：优势值反映的是响应在整个样本组内的相对表现，而不是绝对奖励值

3. **归一化**：通过除以标准差，优势值被归一化，使得不同样本组之间的优势值具有可比性

4. **训练信号**：
   - 优势值为正：该响应优于样本组内平均，应该增加其生成概率
   - 优势值为负：该响应劣于样本组内平均，应该减少其生成概率

5. **数值稳定性**：$\epsilon$ 项防止分母为 0 的情况

6. **Chunk 间比较**：由于所有 chunks 的响应在同一组内，模型会学习：
   - 在哪些 chunks 上表现更好
   - 如何平衡不同 chunks 的处理质量

## 代码实现对应

在 `verl/trainer/ppo/core_algos.py` 的 `compute_grpo_outcome_advantage` 函数中：

```python
# 1. 计算每个响应的总奖励
scores = token_level_rewards.sum(dim=-1)  # 形状: (batch_size,)
# 注意：batch_size = num_samples × num_chunks_per_sample × rollout.n

# 2. 按组（uid）分组
id2score = defaultdict(list)
for i in range(bsz):
    id2score[index[i]].append(scores[i])  # index[i] 是 uid（样本ID）
    # 在 Mem-alpha 中，同一个样本的所有 chunks 的所有 rollout 响应
    # 都有相同的 uid，因此会被分在同一组

# 3. 计算组内均值和标准差
for idx in id2score:
    if len(id2score[idx]) > 1:
        # 计算该样本（所有 chunks 的所有 rollouts）的均值和标准差
        id2mean[idx] = torch.mean(torch.tensor(id2score[idx]))
        id2std[idx] = torch.std(torch.tensor([id2score[idx]]))

# 4. 计算优势值
for i in range(bsz):
    scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
    # 每个响应的优势值 = (该响应奖励 - 样本组内平均奖励) / (样本组内标准差 + epsilon)
```

**关键代码位置**：
- UID 生成：`verl/trainer/ppo/ray_trainer.py:1158` - 为每个样本生成唯一 uid
- Chunk 处理：`memalpha/llm_agent/generation.py:386` - `run_memory_loop` 处理多个 chunks
- 响应映射：`verl/trainer/ppo/ray_trainer.py:1172` - 使用 `indices_in_batch` 将响应映射回原始样本

## 特殊情况处理

根据代码，当组内只有一个响应时（`len(id2score[idx]) == 1`）：
- $\mu_{\text{group}} = 0.0$
- $\sigma_{\text{group}} = 1.0$

这样优势值就等于原始奖励值，避免了除以 0 的问题。

## 与训练的关系

在 PPO 训练中，优势值用于计算策略梯度：
- 优势值为正：增加该响应的生成概率
- 优势值为负：减少该响应的生成概率

通过这种方式，模型学习生成在组内相对更好的响应，而不是简单地最大化绝对奖励值。

