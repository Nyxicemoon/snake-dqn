import { SnakeGame } from './game'
import { DQNAgent } from './agent'
import { encodeState, actionToDirection } from './state'

const EPISODES = 1000
const MAX_STEPS = 2000

async function train() {
    const game = new SnakeGame()
    const agent = new DQNAgent()

    for (let ep = 0; ep < EPISODES; ep++) {
        game.start()
        let totalReward = 0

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
            if (step % 4 === 0) await agent.train()
            await agent.train()

            if (game.isOver) break
        }

        console.log(
            `Ep ${String(ep + 1).padStart(4)}/${EPISODES} | ` +
            `Score: ${String(game.score).padStart(3)} | ` +
            `Reward: ${String(totalReward).padStart(6)} | ` +
            `ε: ${agent.epsilon.toFixed(3)}`
        )
    }
}

train()