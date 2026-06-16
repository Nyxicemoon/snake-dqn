# Auto-Snake Play Mode — Design Spec

**Date:** 2026-06-16
**Goal:** After training a DQN agent, watch it play Snake automatically in the browser — a trained model is loaded, plays game after game greedily (ε=0), and renders on a live 20×20 canvas board with pause/resume and speed controls.

## Problem

Today the project can only *train* (`train.ts`). The trained network lives in memory and is lost on exit, there is no inference/play entry point, and the only visualization is metric line-charts (not the snake itself). To "realize auto snake" three gaps must be closed: **model persistence**, a **play/inference loop (ε=0)**, and a **game-board view**.

## Decisions (from brainstorming)

- **Rendering:** Web `<canvas>` board, served over WebSocket (reuse the existing static+WS pattern).
- **Model persistence:** Install `@tensorflow/tfjs-node` and use standard `model.save('file://…')` / `tf.loadLayersModel`.
- **Playback:** Continuous loop (game after game) with **web controls**: pause/resume + speed slider.
- **Page structure:** Dedicated `public/play.html` at `/play.html`, separate from the metrics dashboard.
- **Server architecture (Approach A):** A new `play-server.ts` module, parallel to `viz-server.ts` — no refactor of the already-merged, tested viz-server.

## Architecture

Two independent processes, each starting its own server on port 3000:
- `train.ts` → `viz-server.ts` (metrics, one-way) → `/` (`index.html`)
- `play.ts` → `play-server.ts` (frames + control, two-way) → `/play.html`

```
train.ts ──saveModel()──▶ ./model/{model.json, weights.bin}
                                      │
play.ts ──loadModel()─────────────────┘
   │  ε=0 greedy loop
   ├─ pushFrame() ──WS──▶ play.html  (canvas render)
   └─ getControlState() ◀──WS── play.html  (pause / speed)
```

## Components

### 1. `agent.ts` (modify)
- Change backend import from `@tensorflow/tfjs` to `@tensorflow/tfjs-node` (native backend; frees the Node event loop — also fixes the dashboard-unresponsiveness limitation noted in the viz work, so the temporary `setTimeout` yield in `train.ts` is removed).
- Add `async saveModel(dir: string): Promise<void>` → `await this.model.save('file://' + dir)`.
- Add `async loadModel(dir: string): Promise<void>` → `this.model = await tf.loadLayersModel('file://' + dir + '/model.json')`. Inference only uses `predict`, so no recompile is needed.
- Existing `act(state)` already returns the greedy action when `epsilon` is 0 (the ε-greedy random branch is skipped). Play sets `agent.epsilon = 0` after loading; no new method required.

### 2. `train.ts` (modify)
- After each block of `N` episodes (default `N = 50`) and once more at the end, call `await agent.saveModel('./model')`.
- Remove the temporary `if (step % 16 === 0) await new Promise(r => setTimeout(r))` yield (no longer needed with tfjs-node).

### 3. `play-server.ts` (new — Approach A)
```typescript
interface GameFrame {
  snake: { x: number; y: number }[]   // snake[0] = head
  food: { x: number; y: number }
  score: number
  games: number       // games completed so far
  alive: boolean      // false on the death frame
  gridSize: number    // 20
}
interface ControlState { paused: boolean; speedMs: number }
```
- `startPlayServer(port = 3000): Promise<void>` — `express.static(public)` + `WebSocketServer`. On new connection, send the current `ControlState` so the UI syncs.
- `pushFrame(frame: GameFrame): void` — broadcast `{ type: 'frame', data: frame }` to all open clients.
- Inbound WS messages `{ type: 'control', action: 'pause' | 'resume' | 'speed', value?: number }` mutate a module-level `ControlState` (`pause`→paused=true, `resume`→paused=false, `speed`→speedMs=value).
- `getControlState(): ControlState` — returns the live shared object the play loop reads each step.
- `closeServer(): Promise<void>` — reset state + close servers (for tests).

### 4. `play.ts` (new)
```
agent = new DQNAgent()
try { await agent.loadModel('./model') }
catch { console.error('未找到模型，请先运行 npx tsx train.ts 生成 ./model'); process.exit(1) }
agent.epsilon = 0
await startPlayServer()
let games = 0
while (true) {
  game.start()
  while (!game.isOver) {
    while (getControlState().paused) await delay(50)
    const state = encodeState(game.snake, game.food, game.direction, game.gridSize)
    const action = agent.act(state)
    game.step(actionToDirection(action, game.direction))
    pushFrame({ snake: game.snake, food: game.food, score: game.score, games, alive: true, gridSize: game.gridSize })
    await delay(getControlState().speedMs)
  }
  pushFrame({ snake: game.snake, food: game.food, score: game.score, games, alive: false, gridSize: game.gridSize })
  games++
  await delay(800)   // brief pause before next game
}
```
- Default `speedMs = 100`. `delay(ms)` = `new Promise(r => setTimeout(r, ms))`.

### 5. `public/play.html` (new)
- Dark theme matching `index.html`. A `<canvas>` for the 20×20 grid (cell ≈ 24px → ~480×480), with a subtle grid, food cell (distinct color), snake body, and a brighter snake head.
- Info bar: Score, Games, status (Alive / Dead), connection indicator.
- Controls: **Pause/Resume** button (sends `{type:'control', action:'pause'|'resume'}`); **speed slider** 20–500 ms (sends `{type:'control', action:'speed', value}`).
- WS client: `ws://${location.host}`; on `frame` → render; on `control` (initial sync) → set control UI; reconnect after 3 s on close (same pattern as `index.html`).

### 6. `.gitignore` (modify)
- Add `model/` so trained weights are not committed.

## Testing

- `tests/play-server.test.ts` (mirrors `viz-server.test.ts`):
  - `pushFrame` broadcasts a frame to a connected client.
  - A new connection receives the current `ControlState`.
  - An inbound `control` message updates `getControlState()` (pause sets `paused=true`; speed sets `speedMs`).
- `tests/agent-persist.test.ts`:
  - Save a fresh agent's model to a temp dir, load it into a new agent, and assert `act()` on a valid 11-dim state returns `0 | 1 | 2`. Clean up the temp dir.
- `play.ts` loop is integration-level: verified by a manual smoke test (train briefly to produce `./model`, run `npx tsx play.ts`, open `http://localhost:3000/play.html`, confirm the snake moves, pause/resume works, and the speed slider changes pace).

## Risks / Notes

- **tfjs-node native build on Windows** may need build tooling (Python + VS Build Tools). If `npm install @tensorflow/tfjs-node` fails to build, that blocks the whole feature; fallback would be a custom `tf.io` weight-dump handler on pure `@tensorflow/tfjs` (out of scope unless the native build fails).
- Switching `agent.ts` to tfjs-node changes the backend for `train.ts` too — expected and beneficial (faster training, responsive dashboard). The existing 5 unit tests import `agent`/`viz-server`; they should remain green under tfjs-node.
- Port 3000 is shared by both dashboards but only one process runs at a time (train **or** play), so no conflict.
