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
