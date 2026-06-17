# snake-dqn

用 **DQN（Deep Q-Network）** 训练一条蛇自己学会玩贪吃蛇，并在浏览器里实时观看「训练过程」和「训练好的蛇自动游玩」。后端基于 **TensorFlow.js（tfjs-node 原生后端）**。

## ✨ 功能

- **强化学习训练**：11 维状态 → 全连接网络（256×256）→ 3 个动作（左转/直走/右转），经验回放 + 目标网络 + ε-greedy。
- **训练可视化**：`train.ts` 启动浏览器仪表盘，实时显示 Score / Reward / Epsilon / Loss / Memory 五条曲线。
- **模型持久化**：训练中每 50 局 + 结束时自动保存模型到 `./model/`。
- **自动游玩**：`play.ts` 加载训练好的模型，以 ε=0 纯贪婪策略连续自动玩，浏览器 canvas 棋盘实时渲染，带 ⏸ 暂停/继续与速度滑块。

## ⚠️ 环境要求：必须 Node 22

**必须使用 Node 22 LTS，不要用 Node 24。** `@tensorflow/tfjs-node@4.x` 官方只支持 Node 18/20/22；在 Node 23+ 上会连环报错（`util.isNullOrUndefined` 被移除、模型保存时 `Unsupported TypedArray subtype` 等）。

推荐用 [nvm-windows](https://github.com/coreybutler/nvm-windows) 管理版本：

```powershell
nvm install 22
nvm use 22.22.3
node -v        # 应显示 v22.x
```

## 🚀 快速开始

```powershell
# 1. 安装依赖
npm install

# （仅 Windows + 某些环境）若 tfjs-node 原生绑定报 "module could not be found"，
#    把 DLL 复制到对应 napi 目录后即可：
# Copy-Item "node_modules\@tensorflow\tfjs-node\deps\lib\tensorflow.dll" `
#   "node_modules\@tensorflow\tfjs-node\lib\napi-v8\tensorflow.dll" -Force

# 2. 训练（模型自动存到 ./model）
npx tsx train.ts
#    打开 http://localhost:3000 看训练指标曲线，Ctrl+C 停止

# 3. 自动游玩（加载 ./model 让蛇自己玩）
npx tsx play.ts
#    打开 http://localhost:3000/play.html 观看，带暂停/速度控制
```

> 没有模型时直接跑 `play.ts` 会提示先训练。先 `train.ts` 跑够至少 50 局生成 `./model/`。

## 🧩 代码结构

| 文件 | 职责 |
|---|---|
| `game.ts` | 贪吃蛇游戏纯逻辑（网格、移动、碰撞、食物） |
| `state.ts` | 把游戏状态编码成 11 维向量；动作 → 方向 |
| `agent.ts` | `DQNAgent`：网络构建、`act` 决策、`train` 训练、`saveModel`/`loadModel` |
| `train.ts` | 训练主循环；推送指标到仪表盘；定期保存模型 |
| `viz-server.ts` | 训练仪表盘服务器（Express 静态 + WebSocket 单向广播指标） |
| `play.ts` | 自动游玩主循环（加载模型、ε=0、逐帧推送） |
| `play-server.ts` | 游玩服务器（WebSocket 双向：广播帧 + 接收暂停/速度控制） |
| `public/index.html` | 训练指标仪表盘（Chart.js 五图） |
| `public/play.html` | 自动游玩棋盘（canvas 20×20 + 控制） |
| `docs/superpowers/` | 设计 spec 与实现 plan |

## ✅ 测试

```powershell
npm test              # Jest 单测（纯逻辑：viz-server / play-server / agent 非 kernel 部分）
npm run smoke:persist # 模型 saveModel/loadModel 往返冒烟
```

**注意**：涉及 TensorFlow kernel / 模型存取的部分用 **smoke 脚本**验证，不用 Jest。原因：Jest 的 VM 沙箱会让原生 `Float32Array instanceof Float32Array` 失败，导致 `model.save` 在 Jest 里误报 `Unsupported TypedArray subtype`（沙箱问题，非代码 bug）。

## 📝 注意事项

- `./model/` 已被 `.gitignore` 忽略，训练权重不入库。
- 训练与游玩各自独立进程，都用端口 3000（同一时刻只跑其一）。
- 训练速度依赖 CPU；想要更强的蛇就让 `train.ts` 多跑几局，模型会持续覆盖保存。
