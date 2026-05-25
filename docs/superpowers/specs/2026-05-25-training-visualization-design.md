# Training Visualization Design

**Date:** 2026-05-25
**Topic:** 训练过程实时可视化
**Stack:** WebSocket + Express + Chart.js

## 目标

在训练过程中，自动打开浏览器页面，实时展示每轮 (episode) 的训练指标，无需等待训练结束。

## 架构

新增 `viz-server.ts` 模块，职责单一：管理 HTTP + WebSocket 服务。`train.ts` 在每轮训练结束后调用 `pushMetrics(data)`，server 将数据广播给所有已连接的浏览器客户端。

```
train.ts ──每轮调用──▶ viz-server.ts
                           ├─ HTTP :3000  ──▶ 浏览器 (index.html + Chart.js CDN)
                           └─ WS :3000    ──▶ 浏览器 (实时指标推送)
```

## 每轮推送的数据结构

```ts
interface MetricsPayload {
  episode: number
  score: number
  totalReward: number
  epsilon: number
  avgLoss: number      // 该轮所有训练步的平均 loss，无训练时为 0
  memorySize: number   // 当前 memory 缓冲区条数
}
```

## 文件与改动清单

| 文件 | 变更 |
|------|------|
| `viz-server.ts` | 新增。Express 提供 `GET /` 返回 HTML，WebSocket 广播指标并对新连接全量回放历史数据 |
| `public/index.html` | 新增。5 张 Chart.js 折线图 + 1 个信息栏 |
| `agent.ts` | `train()` 返回类型由 `Promise<void>` 改为 `Promise<number \| null>`，返回当轮平均 loss |
| `train.ts` | 启动 viz-server；每步收集 loss；每轮结束调用 `pushMetrics()` |

新增 npm 依赖：`express`、`ws`、`@types/express`、`@types/ws`。

## 浏览器页面布局

- 顶部：信息栏，实时显示最新 Episode / Score / ε
- 主体：2 列 × 3 行，共 5 张折线图
  1. Score per episode
  2. Total Reward per episode
  3. Epsilon（探索率）over episodes
  4. Avg Training Loss per episode
  5. Memory Buffer Size over episodes

Chart.js 通过 CDN 引入，无需打包工具。

## 边界处理

- **训练不等浏览器** — viz-server 启动后立即返回，训练主循环不阻塞。
- **中途打开浏览器** — 新连接建立时，server 将内存中的历史数据全量推送一次，图表从第 1 轮开始渲染。
- **无客户端时** — 广播前检查连接数，无连接跳过，不影响训练性能。
- **loss 缺失** — 记忆不足 BATCH_SIZE 时 `train()` 返回 `null`，汇总时跳过，该轮 avgLoss 记为 0。
- **端口冲突** — server 启动失败时打印错误并继续训练，可视化不影响训练主流程。
