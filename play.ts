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
