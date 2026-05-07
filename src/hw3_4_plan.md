HW3-4 (Bonus) — 使用 Rainbow DQN 解 Random Mode GridWorld

1) 目標
   - 在 Random 模式 GridWorld 上實作 Rainbow DQN（或其簡化版本），提升 agent 在高隨機性的環境中的泛化與穩定性。

2) Rainbow 組件（優先順序）
   1. Double DQN (已實作)
   2. Dueling Network (已實作)
   3. Prioritized Experience Replay (需實作)
   4. Multi-step returns (n-step, 可選)
   5. Noisy Nets（取代 epsilon-greedy, 可選）
   6. Distributional (Categorical) DQN（較複雜）

3) 計畫步驟
   - Step A: 實作 Prioritized Replay（sum-tree 或簡化版）並整合至 agent。
   - Step B: 加入 n-step returns 與優化目標計算。
   - Step C:（可選）實作 NoisyNet 以取代 epsilon-greedy。
   - Step D:（可選、較難）實作 Distributional DQN。

4) 優先順序 / 估計工作量
   - A (Prioritized Replay) : 1-2 小時（基礎版）
   - B (n-step) : 0.5-1 小時
   - C (NoisyNet) : 1 小時
   - D (Distributional) : 2-4 小時（若從頭實作）

5) 我可以先做：
   - 優先版本：實作簡化 Prioritized Replay + 整合到現有 agent，並在 Random mode 上跑實驗比較（DQN vs Rainbow-lite）。
