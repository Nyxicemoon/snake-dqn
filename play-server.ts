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
