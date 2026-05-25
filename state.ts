type Direction = 'UP' | 'DOWN' | 'LEFT' | 'RIGHT'
type Point = { x: number; y: number }

const DIRS: Direction[] = ['UP', 'RIGHT', 'DOWN', 'LEFT']

function relDirs(dir: Direction) {
    const i = DIRS.indexOf(dir)
    return { straight: DIRS[i], right: DIRS[(i + 1) % 4], left: DIRS[(i + 3) % 4] }
}

function danger(head: Point, dir: Direction, snake: Point[], gridSize: number): number {
    const next: Record<Direction, Point> = {
        UP: { x: head.x, y: head.y - 1 },
        DOWN: { x: head.x, y: head.y + 1 },
        LEFT: { x: head.x - 1, y: head.y },
        RIGHT: { x: head.x + 1, y: head.y },
    }
    const p = next[dir]
    if (p.x < 0 || p.x >= gridSize || p.y < 0 || p.y >= gridSize) return 1
    return snake.some(s => s.x === p.x && s.y === p.y) ? 1 : 0
}

export function encodeState(snake: Point[], food: Point, direction: Direction, gridSize: number): number[] {
    const head = snake[0]
    const { straight, right, left } = relDirs(direction)
    return [
        danger(head, straight, snake, gridSize),
        danger(head, right, snake, gridSize),
        danger(head, left, snake, gridSize),
        direction === 'LEFT' ? 1 : 0,
        direction === 'RIGHT' ? 1 : 0,
        direction === 'UP' ? 1 : 0,
        direction === 'DOWN' ? 1 : 0,
        food.x < head.x ? 1 : 0,
        food.x > head.x ? 1 : 0,
        food.y < head.y ? 1 : 0,
        food.y > head.y ? 1 : 0,
    ]
}

export function actionToDirection(action: number, currentDir: Direction): Direction {
    const i = DIRS.indexOf(currentDir)
    return DIRS[action === 0 ? i : action === 1 ? (i + 1) % 4 : (i + 3) % 4]
}