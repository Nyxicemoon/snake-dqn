/**
 * 模型存取冒烟测试（`npm run smoke:persist`）
 *
 * 为什么不是 jest 单测：tfjs-node 的原生后端在 Jest 的 VM 沙箱里会让
 * `Float32Array instanceof Float32Array` 失败（跨 realm），导致 model.save 抛
 * "Unsupported TypedArray subtype"。这是 Jest 沙箱的已知问题，并非代码 bug——
 * 在普通 tsx/Node 运行时一切正常。故用本脚本验证 saveModel/loadModel。
 */
import { DQNAgent } from './agent'
import * as fs from 'fs'

async function main() {
    const dir = `./tmp-smoke-model-${Date.now()}`
    const state = new Array(11).fill(0)
    state[7] = 1

    const a = new DQNAgent()
    a.epsilon = 0
    const before = a.act(state)
    await a.saveModel(dir)
    console.log('saved OK')

    const b = new DQNAgent()
    await b.loadModel(dir)
    b.epsilon = 0
    const after = b.act(state)
    console.log(`loaded OK. before=${before} after=${after} match=${before === after}`)

    fs.rmSync(dir, { recursive: true, force: true })

    if (before !== after) {
        console.error('SMOKE_FAIL: greedy action changed after round-trip')
        process.exit(1)
    }
    console.log('SMOKE_PASS')
}
main().catch(e => { console.error('SMOKE_FAIL', e.message); process.exit(1) })
