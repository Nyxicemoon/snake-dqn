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
