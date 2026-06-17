# Auto-Snake Play Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Load a trained DQN model and watch the snake play itself in the browser on a live 20×20 canvas board with pause/resume and speed controls.

**Architecture:** Switch the TensorFlow backend to `@tensorflow/tfjs-node` so models can be saved/loaded via `file://` and the event loop stays responsive. `train.ts` periodically saves the model to `./model/`. A new `play.ts` loads it, plays greedily (ε=0) in a continuous loop, and broadcasts each frame over a new two-way WebSocket server `play-server.ts` to `public/play.html`, which renders the board and sends pause/speed commands back.

**Tech Stack:** TypeScript, `@tensorflow/tfjs-node`, Express 5, ws, Jest + ts-jest, HTML5 Canvas.

**Reference spec:** `docs/superpowers/specs/2026-06-16-auto-snake-play-design.md`

---

### Task 1: Switch backend to tfjs-node

**Files:**
- Modify: `package.json` (add dependency)
- Modify: `agent.ts:15` (import)

- [ ] **Step 1: Install tfjs-node (matching the existing tfjs 4.x major)**

```bash
npm install @tensorflow/tfjs-node@^4.22.0
```

Expected: native addon builds and installs. On Windows this may require Python + "Visual Studio Build Tools (C++)". If the build fails, STOP and report — the whole feature depends on it.

- [ ] **Step 2: Change the backend import in `agent.ts`**

`agent.ts` line 15 currently:
```typescript
import * as tf from '@tensorflow/tfjs'
```
Change to:
```typescript
import * as tf from '@tensorflow/tfjs-node'
```

- [ ] **Step 3: Verify existing tests still pass on the node backend**

```bash
npm test
```
Expected: `Tests: 5 passed, 5 total` (the 2 agent + 3 viz-server tests). You may see a one-time tfjs-node platform log line — that's fine.

- [ ] **Step 4: Commit**

```bash
git add package.json package-lock.json agent.ts
git commit -m "feat: switch TensorFlow backend to tfjs-node"
```

---

### Task 2: Add model save/load to the agent

**Files:**
- Test: `tests/agent-persist.test.ts` (create)
- Modify: `agent.ts` (add two methods inside `class DQNAgent`)

- [ ] **Step 1: Write the failing test**

Create `tests/agent-persist.test.ts`:
```typescript
import * as fs from 'fs'
import { DQNAgent } from '../agent'

test('saveModel + loadModel round-trips weights (greedy action preserved)', async () => {
  // 项目相对路径，和 train.ts/play.ts 用的 './model' 同一套 file:// 写法，避免 Windows 盘符/反斜杠问题
  const dir = `./tmp-test-model-${Date.now()}`
  const state = new Array(11).fill(0)
  state[7] = 1 // a non-trivial input so the network output is not all-equal

  const a = new DQNAgent()
  a.epsilon = 0
  const actionBefore = a.act(state)
  await a.saveModel(dir)

  const b = new DQNAgent()
  await b.loadModel(dir)
  b.epsilon = 0
  const actionAfter = b.act(state)

  expect(actionAfter).toBe(actionBefore)

  fs.rmSync(dir, { recursive: true, force: true })
})
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
npm test -- tests/agent-persist.test.ts
```
Expected: FAIL — `a.saveModel is not a function` / `b.loadModel is not a function`.

- [ ] **Step 3: Add the methods to `agent.ts`**

Insert these two methods inside `class DQNAgent`, immediately after the `syncTarget()` method (right after the line `this.targetModel.setWeights(this.model.getWeights())` and its closing brace):
```typescript
    /**
     * 把训练好的主网络保存到磁盘（生成 dir/model.json + weights.bin）
     * 使用 tfjs-node 的 file:// IO，便于 play.ts 之后加载。
     */
    async saveModel(dir: string): Promise<void> {
        await this.model.save(`file://${dir}`)
    }

    /**
     * 从磁盘加载已保存的主网络（推理用，无需重新 compile）
     */
    async loadModel(dir: string): Promise<void> {
        this.model = await tf.loadLayersModel(`file://${dir}/model.json`) as tf.Sequential
    }
```

- [ ] **Step 4: Run the test to verify it passes**

```bash
npm test -- tests/agent-persist.test.ts
```
Expected: PASS — 1 test passing.

- [ ] **Step 5: Run the full suite**

```bash
npm test
```
Expected: `Tests: 6 passed, 6 total`.

- [ ] **Step 6: Commit**

```bash
git add agent.ts tests/agent-persist.test.ts
git commit -m "feat: add saveModel/loadModel to DQNAgent"
```

---

### Task 3: Persist the model during training and drop the temp yield

**Files:**
- Modify: `train.ts`

No unit test — `train.ts` is the integration entry point, verified by smoke test in Task 6. This task keeps the full suite green.

- [ ] **Step 1: Add a save interval constant**

In `train.ts`, change the constants block (lines 6-7):
```typescript
const EPISODES = 1000
const MAX_STEPS = 2000
```
to:
```typescript
const EPISODES = 1000
const MAX_STEPS = 2000
const SAVE_EVERY = 50           // 每 50 局保存一次模型到 ./model
const MODEL_DIR = './model'
```

- [ ] **Step 2: Remove the temporary event-loop yield**

Delete these three lines from the inner loop (currently lines 41-43):
```typescript
            // 每 16 步让出一次事件循环，让仪表盘 HTTP/WS 能及时响应
            // （临时实验用：纯 JS 的 tfjs 后端会霸占事件循环；生产应改用 tfjs-node）
            if (step % 16 === 0) await new Promise(r => setTimeout(r))
```
(tfjs-node runs off the main thread, so the yield is no longer needed.)

- [ ] **Step 3: Save the model periodically and at the end**

After the `console.log(...)` call that ends each episode (the block ending at the current line 67 `)`), and still inside the `for (let ep ...)` loop, add:
```typescript
        if ((ep + 1) % SAVE_EVERY === 0) {
            await agent.saveModel(MODEL_DIR)
            console.log(`  ↳ 模型已保存到 ${MODEL_DIR}/`)
        }
```

Then, after the `for` loop closes but before `train()` 's closing brace, add a final save:
```typescript
    await agent.saveModel(MODEL_DIR)
    console.log(`训练结束，最终模型已保存到 ${MODEL_DIR}/`)
```

- [ ] **Step 4: Type-check / run the suite (train.ts isn't imported by tests, so this just confirms no breakage)**

```bash
npm test
```
Expected: `Tests: 6 passed, 6 total`.

- [ ] **Step 5: Commit**

```bash
git add train.ts
git commit -m "feat: save model during training, remove temp event-loop yield"
```

---

### Task 4: Create the play server (two-way WebSocket)

**Files:**
- Test: `tests/play-server.test.ts` (create)
- Create: `play-server.ts`

- [ ] **Step 1: Write the failing tests**

Create `tests/play-server.test.ts`:
```typescript
import WebSocket from 'ws'
import { startPlayServer, pushFrame, getControlState, closeServer, GameFrame } from '../play-server'

const PORT = 3098

const frame: GameFrame = {
  snake: [{ x: 5, y: 5 }, { x: 4, y: 5 }],
  food: { x: 8, y: 8 },
  score: 1, games: 0, alive: true, gridSize: 20,
}

afterEach(async () => {
  await closeServer()
})

test('new connection receives current control state', (done) => {
  startPlayServer(PORT).then(() => {
    const ws = new WebSocket(`ws://localhost:${PORT}`)
    ws.on('message', (data) => {
      const msg = JSON.parse(data.toString())
      expect(msg.type).toBe('control')
      expect(msg.data).toEqual({ paused: false, speedMs: 100 })
      ws.close()
      done()
    })
  })
})

test('pushFrame broadcasts frame to connected clients', (done) => {
  startPlayServer(PORT).then(() => {
    const ws = new WebSocket(`ws://localhost:${PORT}`)
    ws.on('open', () => pushFrame(frame))
    ws.on('message', (data) => {
      const msg = JSON.parse(data.toString())
      if (msg.type === 'frame') {        // ignore the initial control message
        expect(msg.data).toEqual(frame)
        ws.close()
        done()
      }
    })
  })
})

test('inbound control message updates control state', (done) => {
  startPlayServer(PORT).then(() => {
    const ws = new WebSocket(`ws://localhost:${PORT}`)
    ws.on('open', () => {
      ws.send(JSON.stringify({ type: 'control', action: 'pause' }))
      ws.send(JSON.stringify({ type: 'control', action: 'speed', value: 250 }))
      setTimeout(() => {
        expect(getControlState().paused).toBe(true)
        expect(getControlState().speedMs).toBe(250)
        ws.close()
        done()
      }, 100)
    })
  })
})
```

- [ ] **Step 2: Run the tests to verify they fail**

```bash
npm test -- tests/play-server.test.ts
```
Expected: FAIL — `Cannot find module '../play-server'`.

- [ ] **Step 3: Create `play-server.ts`**

```typescript
import express from 'express'
import { WebSocketServer, WebSocket } from 'ws'
import * as http from 'http'
import * as path from 'path'

export interface GameFrame {
    snake: { x: number; y: number }[]
    food: { x: number; y: number }
    score: number
    games: number
    alive: boolean
    gridSize: number
}

export interface ControlState {
    paused: boolean
    speedMs: number
}

const DEFAULT_CONTROL: ControlState = { paused: false, speedMs: 100 }
const control: ControlState = { ...DEFAULT_CONTROL }
const clients = new Set<WebSocket>()
let httpServer: http.Server | null = null
let wss: WebSocketServer | null = null

function applyControl(msg: { action?: string; value?: number }): void {
    if (msg.action === 'pause') control.paused = true
    else if (msg.action === 'resume') control.paused = false
    else if (msg.action === 'speed' && typeof msg.value === 'number') control.speedMs = msg.value
}

export function startPlayServer(port = 3000): Promise<void> {
    return new Promise((resolve, reject) => {
        const app = express()
        app.use(express.static(path.join(__dirname, 'public')))

        httpServer = http.createServer(app)
        wss = new WebSocketServer({ server: httpServer })

        wss.on('connection', (ws) => {
            clients.add(ws)
            ws.send(JSON.stringify({ type: 'control', data: control }))
            ws.on('message', (raw) => {
                try {
                    const msg = JSON.parse(raw.toString())
                    if (msg.type === 'control') applyControl(msg)
                } catch {
                    /* ignore malformed messages */
                }
            })
            ws.on('close', () => clients.delete(ws))
        })

        httpServer.listen(port, () => {
            console.log(`Play server at http://localhost:${port}/play.html`)
            resolve()
        })

        httpServer.on('error', reject)
    })
}

export function pushFrame(frame: GameFrame): void {
    const msg = JSON.stringify({ type: 'frame', data: frame })
    for (const ws of clients) {
        if (ws.readyState === WebSocket.OPEN) ws.send(msg)
    }
}

export function getControlState(): ControlState {
    return control
}

export function closeServer(): Promise<void> {
    return new Promise((resolve) => {
        control.paused = DEFAULT_CONTROL.paused
        control.speedMs = DEFAULT_CONTROL.speedMs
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

- [ ] **Step 4: Run the tests to verify they pass**

```bash
npm test -- tests/play-server.test.ts
```
Expected: PASS — 3 tests passing.

- [ ] **Step 5: Run the full suite**

```bash
npm test
```
Expected: `Tests: 9 passed, 9 total`.

- [ ] **Step 6: Commit**

```bash
git add play-server.ts tests/play-server.test.ts
git commit -m "feat: add play-server with frame broadcast and control channel"
```

---

### Task 5: Create the play dashboard page

**Files:**
- Create: `public/play.html`

No unit test — browser UI validated by the smoke test in Task 6.

- [ ] **Step 1: Create `public/play.html`**

```html
<!DOCTYPE html>
<html lang="zh">
<head>
  <meta charset="UTF-8">
  <title>Snake DQN — Auto Play</title>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #0f0f1a; color: #e0e0e0; font-family: 'Courier New', monospace;
      display: flex; flex-direction: column; align-items: center; gap: 1rem; padding: 1.5rem;
    }
    #info-bar { display: flex; gap: 2rem; font-size: 1rem; }
    #info-bar b { color: #fff; }
    #status.connected { color: #4ade80; }
    #status.disconnected { color: #f87171; }
    canvas { background: #16213e; border: 1px solid #2a2a4a; border-radius: 8px; }
    #controls { display: flex; gap: 1.5rem; align-items: center; }
    button {
      background: #2a2a4a; color: #e0e0e0; border: none; padding: 0.5rem 1.2rem;
      border-radius: 6px; cursor: pointer; font-family: inherit; font-size: 0.95rem;
    }
    button:hover { background: #3a3a5a; }
    label { display: flex; gap: 0.6rem; align-items: center; }
  </style>
</head>
<body>
  <div id="info-bar">
    <span>Score: <b id="score">0</b></span>
    <span>Games: <b id="games">0</b></span>
    <span>Status: <b id="alive">—</b></span>
    <span id="status" class="disconnected">⬤ Connecting...</span>
  </div>
  <canvas id="board" width="480" height="480"></canvas>
  <div id="controls">
    <button id="pauseBtn">⏸ Pause</button>
    <label>Speed: <input id="speed" type="range" min="20" max="500" value="100"> <b id="speedVal">100ms</b></label>
  </div>
  <script>
    const GRID = 20, CELL = 24
    const canvas = document.getElementById('board')
    const ctx = canvas.getContext('2d')

    function draw(frame) {
      ctx.clearRect(0, 0, canvas.width, canvas.height)
      ctx.strokeStyle = '#1e2a4a'
      for (let i = 0; i <= GRID; i++) {
        ctx.beginPath(); ctx.moveTo(i * CELL, 0); ctx.lineTo(i * CELL, GRID * CELL); ctx.stroke()
        ctx.beginPath(); ctx.moveTo(0, i * CELL); ctx.lineTo(GRID * CELL, i * CELL); ctx.stroke()
      }
      ctx.fillStyle = '#f87171'
      ctx.fillRect(frame.food.x * CELL + 2, frame.food.y * CELL + 2, CELL - 4, CELL - 4)
      frame.snake.forEach((s, i) => {
        ctx.fillStyle = i === 0 ? '#4ade80' : '#22a85a'
        ctx.fillRect(s.x * CELL + 1, s.y * CELL + 1, CELL - 2, CELL - 2)
      })
    }

    function update(frame) {
      draw(frame)
      document.getElementById('score').textContent = frame.score
      document.getElementById('games').textContent = frame.games
      document.getElementById('alive').textContent = frame.alive ? 'Alive' : 'Dead'
    }

    const statusEl = document.getElementById('status')
    let ws

    function send(obj) {
      if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(obj))
    }

    let paused = false
    const pauseBtn = document.getElementById('pauseBtn')
    pauseBtn.onclick = () => {
      paused = !paused
      send({ type: 'control', action: paused ? 'pause' : 'resume' })
      pauseBtn.textContent = paused ? '▶ Resume' : '⏸ Pause'
    }

    const speed = document.getElementById('speed')
    const speedVal = document.getElementById('speedVal')
    speed.oninput = () => {
      speedVal.textContent = speed.value + 'ms'
      send({ type: 'control', action: 'speed', value: Number(speed.value) })
    }

    function syncControls(state) {
      paused = state.paused
      pauseBtn.textContent = paused ? '▶ Resume' : '⏸ Pause'
      speed.value = state.speedMs
      speedVal.textContent = state.speedMs + 'ms'
    }

    function connect() {
      ws = new WebSocket(`ws://${location.host}`)
      ws.onopen = () => {
        statusEl.textContent = '⬤ Connected'
        statusEl.className = 'connected'
      }
      ws.onmessage = (e) => {
        const msg = JSON.parse(e.data)
        if (msg.type === 'frame') update(msg.data)
        else if (msg.type === 'control') syncControls(msg.data)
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
git add public/play.html
git commit -m "feat: add auto-play canvas dashboard page"
```

---

### Task 6: Create the play entry point and ignore the model dir

**Files:**
- Create: `play.ts`
- Modify: `.gitignore`

- [ ] **Step 1: Add `model/` to `.gitignore`**

`.gitignore` currently:
```
node_modules/
dist/
*.js
!*.config.js
```
Add a line so it becomes:
```
node_modules/
dist/
*.js
!*.config.js
model/
```

- [ ] **Step 2: Create `play.ts`**

```typescript
import { SnakeGame } from './game'
import { DQNAgent } from './agent'
import { encodeState, actionToDirection } from './state'
import { startPlayServer, pushFrame, getControlState } from './play-server'

const MODEL_DIR = './model'
const delay = (ms: number) => new Promise(r => setTimeout(r, ms))

async function play() {
    const agent = new DQNAgent()
    try {
        await agent.loadModel(MODEL_DIR)
    } catch {
        console.error(`未找到模型 (${MODEL_DIR}/)，请先运行 npx tsx train.ts 生成模型`)
        process.exit(1)
    }
    agent.epsilon = 0   // 纯贪婪：永远选 Q 值最高的动作

    await startPlayServer()
    console.log('打开 http://localhost:3000/play.html 观看自动游玩')

    const game = new SnakeGame()
    let games = 0

    while (true) {
        game.start()
        while (!game.isOver) {
            while (getControlState().paused) await delay(50)

            const state = encodeState(game.snake, game.food, game.direction, game.gridSize)
            const action = agent.act(state)
            game.step(actionToDirection(action, game.direction))

            pushFrame({
                snake: game.snake, food: game.food, score: game.score,
                games, alive: true, gridSize: game.gridSize,
            })
            await delay(getControlState().speedMs)
        }

        pushFrame({
            snake: game.snake, food: game.food, score: game.score,
            games, alive: false, gridSize: game.gridSize,
        })
        games++
        await delay(800)   // 死亡后稍停再开下一局
    }
}

play()
```

- [ ] **Step 3: Produce a model to play (short training run)**

Temporarily lower the episode count for a quick model, or just run training and stop it after the first save (≥50 episodes). Simplest:

```bash
npx tsx train.ts
```
Wait until you see `↳ 模型已保存到 ./model/` (after episode 50), then stop with `Ctrl+C`. Confirm the files exist:

```bash
ls model
```
Expected: `model.json` and `weights.bin`.

- [ ] **Step 4: Smoke test the play mode**

```bash
npx tsx play.ts
```
Open `http://localhost:3000/play.html`. Verify:
- The board renders a 20×20 grid with a moving snake (green, brighter head) and red food.
- Score / Games / Status update; status shows `⬤ Connected`.
- After the snake dies, Status shows `Dead` briefly, then a new game starts (Games increments).
- The **Pause** button halts movement and toggles to **Resume**; the **speed slider** visibly changes pace.

Stop with `Ctrl+C` when satisfied.

- [ ] **Step 5: Confirm the model dir is ignored**

```bash
git status --short
```
Expected: `play.ts` and `.gitignore` show up; `model/` does NOT appear (it's ignored).

- [ ] **Step 6: Commit**

```bash
git add play.ts .gitignore
git commit -m "feat: add play entry point for auto-snake, ignore model dir"
```

---

## Done criteria

- `npm test` → 9 tests passing (2 agent + 1 agent-persist + 3 viz-server + 3 play-server).
- `npx tsx train.ts` writes `./model/` and the dashboard at `/` stays responsive during training.
- `npx tsx play.ts` loads the model and the snake plays itself at `/play.html` with working pause and speed controls.
