import express from 'express'
import { WebSocketServer, WebSocket } from 'ws'
import * as http from 'http'
import * as path from 'path'

export interface MetricsPayload {
    episode: number
    score: number
    totalReward: number
    epsilon: number
    avgLoss: number
    memorySize: number
}

const history: MetricsPayload[] = []
const clients = new Set<WebSocket>()
let httpServer: http.Server | null = null
let wss: WebSocketServer | null = null

export function startVizServer(port = 3000): Promise<void> {
    return new Promise((resolve, reject) => {
        const app = express()
        app.use(express.static(path.join(__dirname, 'public')))

        httpServer = http.createServer(app)
        wss = new WebSocketServer({ server: httpServer })

        wss.on('connection', (ws) => {
            clients.add(ws)
            if (history.length > 0) {
                ws.send(JSON.stringify({ type: 'history', data: history }))
            }
            ws.on('close', () => clients.delete(ws))
        })

        httpServer.listen(port, () => {
            console.log(`Viz server at http://localhost:${port}`)
            resolve()
        })

        httpServer.on('error', reject)
    })
}

export function pushMetrics(payload: MetricsPayload): void {
    history.push(payload)
    const msg = JSON.stringify({ type: 'metrics', data: payload })
    for (const ws of clients) {
        if (ws.readyState === WebSocket.OPEN) ws.send(msg)
    }
}

export function getHistory(): MetricsPayload[] {
    return [...history]
}

export function closeServer(): Promise<void> {
    return new Promise((resolve) => {
        history.length = 0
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
