type Direction = 'UP' | 'DOWN' | 'LEFT' | 'RIGHT'
type Point = { x: number; y: number }

const GRID_SIZE = 20

export class SnakeGame {
    snake: Point[] = []
    food: Point = { x: 0, y: 0 }
    direction: Direction = 'RIGHT'
    private nextDirection: Direction = 'RIGHT'
    score = 0
    isOver = false
    readonly gridSize = GRID_SIZE

    private spawnFood(): void {
        const occupied = new Set(this.snake.map(p => `${p.x},${p.y}`))
        const candidates: Point[] = []
        for (let x = 0; x < GRID_SIZE; x++)
            for (let y = 0; y < GRID_SIZE; y++)
                if (!occupied.has(`${x},${y}`)) candidates.push({ x, y })
        this.food = candidates[Math.floor(Math.random() * candidates.length)]
    }

    private nextHead(): Point {
        const { x, y } = this.snake[0]
        switch (this.direction) {
            case 'UP': return { x, y: y - 1 }
            case 'DOWN': return { x, y: y + 1 }
            case 'LEFT': return { x: x - 1, y }
            case 'RIGHT': return { x: x + 1, y }
        }
    }

    private isCollision(p: Point): boolean {
        if (p.x < 0 || p.x >= GRID_SIZE || p.y < 0 || p.y >= GRID_SIZE) return true
        return this.snake.some(s => s.x === p.x && s.y === p.y)
    }

    step(overrideDir?: Direction): void {
        if (overrideDir) this.nextDirection = overrideDir
        this.direction = this.nextDirection
        const head = this.nextHead()
        if (this.isCollision(head)) { this.isOver = true; return }
        this.snake.unshift(head)
        if (head.x === this.food.x && head.y === this.food.y) {
            this.score++
            this.spawnFood()
        } else {
            this.snake.pop()
        }
    }

    start(): void {
        this.snake = [{ x: 10, y: 10 }, { x: 9, y: 10 }, { x: 8, y: 10 }]
        this.direction = 'RIGHT'
        this.nextDirection = 'RIGHT'
        this.score = 0
        this.isOver = false
        this.spawnFood()
    }
}