# Training Visualization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a real-time browser dashboard that displays 5 training metrics (Score, Reward, Epsilon, Loss, Memory) updated each episode via WebSocket.

**Architecture:** A new `viz-server.ts` module starts an Express HTTP server and WebSocket server on port 3000. `train.ts` calls `pushMetrics()` after each episode; the server broadcasts to all connected browsers and replays full history to new connections. The browser page renders 5 Chart.js line charts with a dark theme.

**Tech Stack:** Express 4, ws (WebSocket), Chart.js 4 (CDN), Jest + ts-jest

---

### Task 1: Install dependencies and configure Jest

**Files:**
- Modify: `package.json`
- Create: `jest.config.js`

- [ ] **Step 1: Install runtime and dev dependencies**

```bash
npm install express ws
npm install --save-dev @types/express @types/ws jest ts-jest @types/jest
```

Expected: packages added to `node_modules`, `package-lock.json` updated.

- [ ] **Step 2: Add test script to package.json**

In `package.json`, replace:
```json
"test": "echo \"Error: no test specified\" && exit 1"
```
with:
```json
"test": "jest"
```

- [ ] **Step 3: Create jest.config.js**

```js
module.exports = {
  preset: 'ts-jest',
  testEnvironment: 'node',
  testMatch: ['**/tests/**/*.test.ts'],
  testTimeout: 10000,
}
```

- [ ] **Step 4: Verify Jest is wired up**

```bash
npm test
```

Expected: `No tests found, exiting with code 1` — confirms Jest runs.

- [ ] **Step 5: Commit**

```bash
git add package.json package-lock.json jest.config.js
git commit -m "chore: add express, ws, jest test framework"
```

---

### Task 2: Modify agent.ts — return loss and expose memorySize

**Files:**
- Modify: `agent.ts`
- Create: `tests/agent.test.ts`

- [ ] **Step 1: Write failing tests**

Create `tests/agent.test.ts`:

```typescript
import { DQNAgent } from '../agent'

test('train() returns null when memory has fewer than BATCH_SIZE entries', async () => {
  const agent = new DQNAgent()
  // memory starts empty, BATCH_SIZE is 64 — train() returns null without training
  const result = await agent.train()
  expect(result).toBeNull()
})

test('memorySize reflects number of stored experiences', () => {
  const agent = new DQNAgent()
  expect(agent.memorySize).toBe(0)
  agent.remember({
    state: new Array(11).fill(0),
    action: 0,
    reward: 0,
    nextState: new Array(11).fill(0),
    done: false,
  })
  expect(agent.memorySize).toBe(1)
})
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
npm test -- --testPathPattern=agent
```

Expected: FAIL — `train()` return type mismatch, `memorySize` not defined.

- [ ] **Step 3: Modify agent.ts**

Change `train()` signature (line 190):
```typescript
// before
async train(): Promise<void> {

// after
async train(): Promise<number | null> {
```

Change early return (line 192):
```typescript
// before
if (this.memory.length < this.BATCH_SIZE) return

// after
if (this.memory.length < this.BATCH_SIZE) return null
```

Change `model.fit` call (line 234):
```typescript
// before
await this.model.fit(tf.tensor2d(xs), tf.tensor2d(ys), { epochs: 1, verbose: 0 })

// after
const fitHistory = await this.model.fit(tf.tensor2d(xs), tf.tensor2d(ys), { epochs: 1, verbose: 0 })
```

Replace the last two lines of `train()`:
```typescript
// before
        if (this.epsilon > this.EPSILON_MIN) this.epsilon *= this.EPSILON_DECAY
        if (++this.syncCounter % 100 === 0) this.syncTarget()
    }

// after
        if (this.epsilon > this.EPSILON_MIN) this.epsilon *= this.EPSILON_DECAY
        if (++this.syncCounter % 100 === 0) this.syncTarget()
        return fitHistory.history['loss'][0] as number
    }
```

Add getter after `remember()` method (after line 152):
```typescript
    get memorySize(): number {
        return this.memory.length
    }
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
npm test -- --testPathPattern=agent
```

Expected:
```
PASS tests/agent.test.ts
  ✓ train() returns null when memory has fewer than BATCH_SIZE entries
  ✓ memorySize reflects number of stored experiences
```

- [ ] **Step 5: Commit**

```bash
git add agent.ts tests/agent.test.ts
git commit -m "feat: agent.train() returns loss value, expose memorySize getter"
```

---

### Task 3: Create viz-server.ts

**Files:**
- Create: `viz-server.ts`
- Create: `tests/viz-server.test.ts`

- [ ] **Step 1: Write failing tests**

Create `tests/viz-server.test.ts`:

```typescript
import WebSocket from 'ws'
import { startVizServer, pushMetrics, getHistory, closeServer, MetricsPayload } from '../viz-server'

const PORT = 3099

const sample: MetricsPayload = {
  episode: 1, score: 3, totalReward: 30,
  epsilon: 0.9, avgLoss: 0.05, memorySize: 200,
}

afterEach(async () => {
  await closeServer()
})

test('pushMetrics stores payload in history', () => {
  pushMetrics(sample)
  expect(getHistory()).toEqual([sample])
})

test('new WebSocket connection receives full history', (done) => {
  pushMetrics(sample)
  startVizServer(PORT).then(() => {
    const ws = new WebSocket(`ws://localhost:${PORT}`)
    ws.on('message', (data) => {
      const msg = JSON.parse(data.toString())
      expect(msg.type).toBe('history')
      expect(msg.data).toEqual([sample])
      ws.close()
      done()
    })
  })
})

test('pushMetrics broadcasts to connected clients', (done) => {
  startVizServer(PORT).then(() => {
    const ws = new WebSocket(`ws://localhost:${PORT}`)
    ws.on('open', () => pushMetrics(sample))
    ws.on('message', (data) => {
      const msg = JSON.parse(data.toString())
      expect(msg.type).toBe('metrics')
      expect(msg.data).toEqual(sample)
      ws.close()
      done()
    })
  })
})
```

- [ ] **Step 2: Run tests to confirm they fail**

```bash
npm test -- --testPathPattern=viz-server
```

Expected: FAIL — `Cannot find module '../viz-server'`

- [ ] **Step 3: Create viz-server.ts**

```typescript
import express from 'express'
import { WebSocketServer, WebSocket } from 'ws'
import * as http from 'http'
import * as path from 'path'

export interface MetricsPayload {
    episode: number
    score: number
    totalReward: number
    epsilon: number
    avgLoss: number
    memorySize: number
}

const history: MetricsPayload[] = []
const clients = new Set<WebSocket>()
let httpServer: http.Server | null = null
let wss: WebSocketServer | null = null

export function startVizServer(port = 3000): Promise<void> {
    return new Promise((resolve, reject) => {
        const app = express()
        app.use(express.static(path.join(__dirname, 'public')))

        httpServer = http.createServer(app)
        wss = new WebSocketServer({ server: httpServer })

        wss.on('connection', (ws) => {
            clients.add(ws)
            if (history.length > 0) {
                ws.send(JSON.stringify({ type: 'history', data: history }))
            }
            ws.on('close', () => clients.delete(ws))
        })

        httpServer.listen(port, () => {
            console.log(`Viz server at http://localhost:${port}`)
            resolve()
        })

        httpServer.on('error', reject)
    })
}

export function pushMetrics(payload: MetricsPayload): void {
    history.push(payload)
    const msg = JSON.stringify({ type: 'metrics', data: payload })
    for (const ws of clients) {
        if (ws.readyState === WebSocket.OPEN) ws.send(msg)
    }
}

export function getHistory(): MetricsPayload[] {
    return [...history]
}

export function closeServer(): Promise<void> {
    return new Promise((resolve) => {
        history.length = 0
        clients.clear()
        if (httpServer) {
            if (wss) wss.close()
            httpServer.close(() => {
                httpServer = null
                wss = null
                resolve()
            })
        } else {
            resolve()
        }
    })
}
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
npm test -- --testPathPattern=viz-server
```

Expected:
```
PASS tests/viz-server.test.ts
  ✓ pushMetrics stores payload in history
  ✓ new WebSocket connection receives full history
  ✓ pushMetrics broadcasts to connected clients
```

- [ ] **Step 5: Commit**

```bash
git add viz-server.ts tests/viz-server.test.ts
git commit -m "feat: add viz-server with WebSocket broadcast and history replay"
```

---

### Task 4: Create public/index.html

**Files:**
- Create: `public/index.html`

No unit tests — browser UI is validated by manual smoke test in Task 5.

- [ ] **Step 1: Create public/index.html**

```html
<!DOCTYPE html>
<html lang="zh">
<head>
  <meta charset="UTF-8">
  <title>Snake DQN Training</title>
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body { background: #0f0f1a; color: #e0e0e0; font-family: 'Courier New', monospace; }
    #info-bar {
      display: flex; gap: 2.5rem; padding: 0.8rem 2rem;
      background: #16213e; border-bottom: 1px solid #2a2a4a; font-size: 0.95rem;
    }
    #info-bar span { opacity: 0.7; }
    #info-bar b { color: #fff; font-size: 1.1rem; }
    #status { margin-left: auto; }
    #status.connected { color: #4ade80; }
    #status.disconnected { color: #f87171; }
    .charts {
      display: grid; grid-template-columns: 1fr 1fr;
      gap: 1rem; padding: 1rem 2rem;
    }
    .chart-box {
      background: #16213e; border-radius: 8px;
      padding: 1rem; border: 1px solid #2a2a4a;
    }
    canvas { max-height: 220px; width: 100% !important; }
  </style>
</head>
<body>
  <div id="info-bar">
    <span>Episode: <b id="ep">—</b></span>
    <span>Score: <b id="score">—</b></span>
    <span>ε: <b id="eps">—</b></span>
    <span>Memory: <b id="mem">—</b></span>
    <span id="status" class="disconnected">⬤ Connecting...</span>
  </div>
  <div class="charts">
    <div class="chart-box"><canvas id="scoreChart"></canvas></div>
    <div class="chart-box"><canvas id="rewardChart"></canvas></div>
    <div class="chart-box"><canvas id="epsilonChart"></canvas></div>
    <div class="chart-box"><canvas id="lossChart"></canvas></div>
    <div class="chart-box"><canvas id="memoryChart"></canvas></div>
  </div>
  <script>
    Chart.defaults.color = '#aaa'
    Chart.defaults.borderColor = '#2a2a4a'

    function makeChart(id, label, color) {
      return new Chart(document.getElementById(id), {
        type: 'line',
        data: {
          labels: [],
          datasets: [{
            label,
            data: [],
            borderColor: color,
            backgroundColor: color + '22',
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.3,
            fill: true,
          }]
        },
        options: {
          responsive: true,
          animation: false,
          plugins: { legend: { labels: { color: '#ccc' } } },
          scales: {
            x: { ticks: { maxTicksLimit: 8, color: '#888' }, grid: { color: '#2a2a4a' } },
            y: { ticks: { color: '#888' }, grid: { color: '#2a2a4a' } },
          }
        }
      })
    }

    const charts = {
      score:   makeChart('scoreChart',   'Score',        '#4ade80'),
      reward:  makeChart('rewardChart',  'Total Reward', '#60a5fa'),
      epsilon: makeChart('epsilonChart', 'Epsilon',      '#f472b6'),
      loss:    makeChart('lossChart',    'Avg Loss',     '#fb923c'),
      memory:  makeChart('memoryChart',  'Memory Size',  '#a78bfa'),
    }

    function addPoint(d) {
      const ep = String(d.episode)
      const series = [
        ['score',   d.score],
        ['reward',  d.totalReward],
        ['epsilon', d.epsilon],
        ['loss',    d.avgLoss],
        ['memory',  d.memorySize],
      ]
      series.forEach(([key, val]) => {
        const c = charts[key]
        c.data.labels.push(ep)
        c.data.datasets[0].data.push(val)
        c.update('none')
      })

      document.getElementById('ep').textContent    = d.episode
      document.getElementById('score').textContent = d.score
      document.getElementById('eps').textContent   = d.epsilon.toFixed(3)
      document.getElementById('mem').textContent   = d.memorySize
    }

    const statusEl = document.getElementById('status')

    function connect() {
      const ws = new WebSocket(`ws://${location.host}`)
      ws.onopen = () => {
        statusEl.textContent = '⬤ Connected'
        statusEl.className = 'connected'
      }
      ws.onmessage = (e) => {
        const msg = JSON.parse(e.data)
        if (msg.type === 'history') msg.data.forEach(addPoint)
        else if (msg.type === 'metrics') addPoint(msg.data)
      }
      ws.onclose = () => {
        statusEl.textContent = '⬤ Disconnected — retrying in 3s'
        statusEl.className = 'disconnected'
        setTimeout(connect, 3000)
      }
    }

    connect()
  </script>
</body>
</html>
```

- [ ] **Step 2: Commit**

```bash
git add public/index.html
git commit -m "feat: add training dashboard HTML with Chart.js"
```

---

### Task 5: Modify train.ts — integrate visualization and fix double-train bug

**Files:**
- Modify: `train.ts`

- [ ] **Step 1: Replace train.ts content**

```typescript
import { SnakeGame } from './game'
import { DQNAgent } from './agent'
import { encodeState, actionToDirection } from './state'
import { startVizServer, pushMetrics } from './viz-server'

const EPISODES = 1000
const MAX_STEPS = 2000

async function train() {
    const game = new SnakeGame()
    const agent = new DQNAgent()

    await startVizServer().catch(err =>
        console.error(`Viz server failed to start: ${err.message}`)
    )

    for (let ep = 0; ep < EPISODES; ep++) {
        game.start()
        let totalReward = 0
        const losses: number[] = []

        for (let step = 0; step < MAX_STEPS; step++) {
            const state = encodeState(game.snake, game.food, game.direction, game.gridSize)
            const action = agent.act(state)
            const dir = actionToDirection(action, game.direction)

            const prevScore = game.score
            game.step(dir)

            const reward = game.isOver ? -10 : game.score > prevScore ? 10 : 0
            totalReward += reward

            const nextState = encodeState(game.snake, game.food, game.direction, game.gridSize)
            agent.remember({ state, action, reward, nextState, done: game.isOver })

            if (step % 4 === 0) {
                const loss = await agent.train()
                if (loss !== null) losses.push(loss)
            }

            if (game.isOver) break
        }

        const avgLoss = losses.length > 0
            ? losses.reduce((a, b) => a + b, 0) / losses.length
            : 0

        pushMetrics({
            episode: ep + 1,
            score: game.score,
            totalReward,
            epsilon: agent.epsilon,
            avgLoss,
            memorySize: agent.memorySize,
        })

        console.log(
            `Ep ${String(ep + 1).padStart(4)}/${EPISODES} | ` +
            `Score: ${String(game.score).padStart(3)} | ` +
            `Reward: ${String(totalReward).padStart(6)} | ` +
            `ε: ${agent.epsilon.toFixed(3)} | ` +
            `Loss: ${avgLoss.toFixed(4)}`
        )
    }
}

train()
```

Note: also fixes the original bug where `await agent.train()` was called unconditionally every step in addition to every 4 steps.

- [ ] **Step 2: Run full test suite**

```bash
npm test
```

Expected:
```
PASS tests/agent.test.ts
PASS tests/viz-server.test.ts

Test Suites: 2 passed, 2 total
Tests:       4 passed, 4 total
```

- [ ] **Step 3: Smoke test**

```bash
npx tsx train.ts
```

Open `http://localhost:3000` in a browser. Verify:
- Page loads with 5 empty charts and status `⬤ Connected`
- Charts update in real time after each episode
- Console logs now include a `Loss` column
- Refreshing the browser mid-training replays all historical episodes

- [ ] **Step 4: Commit**

```bash
git add train.ts
git commit -m "feat: integrate real-time training visualization, fix double-train bug"
```
