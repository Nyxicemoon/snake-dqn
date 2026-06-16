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
