HW3-1 簡短理解報告

1) 任務說明

本次實驗使用一個簡易 GridWorld，目標是讓 agent 從起點移動到終點。Naive DQN 為基本的深度 Q-learning 實作，搭配 Experience Replay 以穩定學習。

2) 重要組件

- DQN network: 輸入為展平的格子狀態，輸出為每個 action 的 Q 值。
- Experience Replay: 將步驟 (s,a,r,s',done) 儲存在 buffer 中，訓練時隨機抽樣小批次以打破時間相關性。
- Target Network: 另一個固定參數的網路，用於計算目標 Q 值，定期用 policy network 的參數更新。

3) 流程要點

- 每一步將 transition 存入 replay buffer；每個訓練步從 buffer 抽取 batch 更新 policy network。
- Double DQN 的改進在於用 policy net 選 action、用 target net 評估該 action 的價值，減少 overestimation。
- Dueling DQN 將 value 與 advantage 分流，讓網路能更快學到 state-value 與 action-specific advantage。

4) 實驗與觀察

- 在 static 模式下，環境較簡單，Naive DQN 可在少量 episode 下學會到達目標。
- 在 random 模式下，狀態與初始位置的隨機性提高，穩定性變差，此時 Double 與 Dueling 常有較穩定或更快的收斂表現。

5) 小結

Naive DQN 與 replay buffer 是強化學習中常見的基礎構成，Double 與 Dueling 作為實務上的改進，能在許多問題上減少偏差或加快學習。
