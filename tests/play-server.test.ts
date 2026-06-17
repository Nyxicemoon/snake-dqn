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
