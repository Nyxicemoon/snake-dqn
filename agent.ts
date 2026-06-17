/**
 * DQN（Deep Q-Network，深度 Q 网络）Agent
 *
 * 核心思想：
 * 训练一条蛇自己学会玩贪吃蛇游戏，而不是手写规则。
 *
 * 工作流程：
 *  1. 蛇观察当前游戏状态（11 个数字描述周围情况）
 *  2. Agent 根据状态选择一个动作（左转 / 直走 / 右转）
 *  3. 游戏返回奖励（吃到食物 +10，撞墙 -10，普通移动 0）
 *  4. Agent 把这段经历存入"记忆"，定期回顾记忆来更新神经网络
 *  5. 重复以上步骤，蛇逐渐学会更好的策略
 */

import * as tf from '@tensorflow/tfjs-node'

/**
 * 一条"经历"的数据结构
 * 每次蛇做出一个动作，就产生一条经历记录下来
 */
interface Experience {
    state: number[]      // 动作前的游戏状态（11 维向量，描述蛇头周围的危险和食物方向）
    action: number       // 做出的动作（0=左转, 1=直走, 2=右转）
    reward: number       // 获得的奖励（吃到食物为正，撞墙为负）
    nextState: number[]  // 动作后的新游戏状态
    done: boolean        // 这一局游戏是否在此步结束（蛇死了）
}

export class DQNAgent {
    /**
     * 主网络（Online Network）
     * 用来做两件事：
     *   1. act() 中预测当前状态下各动作的价值（Q 值），选最优动作
     *   2. train() 中作为被训练的对象，权重会频繁更新
     */
    private model: tf.Sequential

    /**
     * 目标网络（Target Network）
     * 结构与主网络完全相同，但权重更新慢（每 100 步才同步一次）。
     * 在 train() 中用来计算"下一步的预期价值"作为训练目标。
     * 使用两个网络是为了让训练更稳定——如果主网络边训练边当目标，
     * 目标值会不断变动，导致训练发散。
     */
    private targetModel: tf.Sequential

    /**
     * 经验回放缓冲区（Experience Replay Memory）
     * 存储过去最多 MEMORY_CAP 条经历。
     * 训练时从中随机抽取一批（mini-batch），打破相邻经历之间的时序相关性，
     * 让每次训练的样本更接近独立同分布，提高训练稳定性。
     */
    private memory: Experience[] = []

    /**
     * ε（epsilon）— 探索率，控制"随机探索"与"利用已知策略"的比例
     * 初始值为 1.0，表示一开始完全随机行动（让蛇多探索，积累多样化经验）。
     * 随训练推进逐渐衰减，蛇越来越多地依赖学到的策略而非随机乱走。
     */
    epsilon = 1.0

    // ─── 超参数（训练过程中固定不变的配置值）────────────────────────────

    /** ε 的最小值：即使训练很久，仍保留 1% 的随机探索，避免策略完全固化 */
    private readonly EPSILON_MIN = 0.01

    /**
     * ε 的衰减系数：每训练一步后 epsilon *= 0.995
     * 例：1000 步后 ε ≈ 0.007（已接近最小值），蛇开始主要依赖神经网络决策
     */
    private readonly EPSILON_DECAY = 0.995

    /**
     * γ（gamma）— 折扣因子，衡量"未来奖励"相对"当前奖励"的重要性
     * 0.95 表示：1 步后的奖励只值现在的 95%，2 步后只值 90.25%……
     * 越接近 1 蛇越有"远见"，越接近 0 蛇越短视只看眼前奖励
     */
    private readonly GAMMA = 0.95

    // 注：原来用过更大的批次和内存（已注释）
    // private readonly BATCH_SIZE = 1000
    // private readonly MEMORY_CAP = 100_000

    /**
     * 每次训练从记忆中随机抽取的样本数
     * 64 条经历组成一个 mini-batch，一次性喂给网络训练
     */
    private readonly BATCH_SIZE = 64      // was 1000

    /**
     * 记忆缓冲区最大容量
     * 超过此数量后，最旧的经历会被自动删除（先进先出）
     */
    private readonly MEMORY_CAP = 10_000  // was 100_000

    /** 学习率：控制每次梯度下降时权重更新的步长，太大会震荡，太小收敛慢 */
    private readonly LR = 0.001

    /** 计数器：记录训练了多少步，用来判断是否该同步目标网络 */
    private syncCounter = 0

    constructor() {
        // 初始化主网络和目标网络（结构相同，权重随机）
        this.model = this.buildNetwork()
        this.targetModel = this.buildNetwork()
        // 让目标网络的初始权重与主网络一致
        this.syncTarget()
    }

    /**
     * 构建神经网络
     *
     * 网络结构（全连接前馈网络）：
     *   输入层：11 个神经元（对应 11 维状态向量）
     *       ↓
     *   隐藏层 1：256 个神经元，ReLU 激活
     *       ↓
     *   隐藏层 2：256 个神经元，ReLU 激活
     *       ↓
     *   输出层：3 个神经元（分别对应左转/直走/右转的 Q 值，无激活函数）
     *
     * 使用 Adam 优化器 + 均方误差损失函数训练
     */
    private buildNetwork(): tf.Sequential {
        const m = tf.sequential()
        // 第一层：接收 11 维状态，输出 256 维特征，ReLU 去除负值引入非线性
        m.add(tf.layers.dense({ inputShape: [11], units: 256, activation: 'relu' }))
        // 第二层：进一步提取特征
        m.add(tf.layers.dense({ units: 256, activation: 'relu' }))
        // 输出层：3 个值，每个值代表对应动作的预期总回报（Q 值）
        m.add(tf.layers.dense({ units: 3 }))
        m.compile({ optimizer: tf.train.adam(this.LR), loss: 'meanSquaredError' })
        return m
    }

    /**
     * 同步目标网络
     * 把主网络当前的所有权重复制给目标网络，使两者暂时一致。
     * 此后主网络继续训练，目标网络保持不动，直到下一次同步。
     */
    syncTarget(): void {
        this.targetModel.setWeights(this.model.getWeights())
    }

    /**
     * 把训练好的主网络保存到磁盘（生成 dir/model.json + weights.bin）
     * 使用 tfjs-node 的 file:// IO，便于 play.ts 之后加载。
     */
    async saveModel(dir: string): Promise<void> {
        await this.model.save(`file://${dir}`)
    }

    /**
     * 从磁盘加载已保存的主网络（推理用，无需重新 compile）
     */
    async loadModel(dir: string): Promise<void> {
        this.model = await tf.loadLayersModel(`file://${dir}/model.json`) as tf.Sequential
    }

    /**
     * 存储经历到记忆缓冲区
     * 如果缓冲区已满，先删除最旧的一条（shift），再把新经历追加到末尾（push）。
     */
    remember(exp: Experience): void {
        if (this.memory.length >= this.MEMORY_CAP) this.memory.shift()
        this.memory.push(exp)
    }

    get memorySize(): number {
        return this.memory.length
    }

    /**
     * 根据当前状态选择动作（ε-greedy 策略）
     *
     * ε-greedy 是"探索与利用"的平衡策略：
     *   - 以概率 ε：随机选一个动作（0/1/2），鼓励探索未知情况
     *   - 以概率 1-ε：让神经网络预测各动作的 Q 值，选 Q 值最高的动作
     *
     * @param state 当前游戏状态（11 维数组）
     * @returns 动作编号（0=左转, 1=直走, 2=右转）
     */
    act(state: number[]): number {
        // 随机探索
        if (Math.random() < this.epsilon) return Math.floor(Math.random() * 3)

        // 利用已学策略：用 tf.tidy 自动释放中间张量，防止内存泄漏
        return tf.tidy(() => {
            // 把状态数组变成 1×11 的矩阵（神经网络需要二维输入）
            const q = this.model.predict(tf.tensor2d([state])) as tf.Tensor
            // argMax(1) 找到 Q 值最大的动作索引，dataSync() 从 GPU 同步回 JS
            return q.argMax(1).dataSync()[0]
        })
    }

    /**
     * 训练神经网络（Experience Replay + Bellman 方程）
     *
     * 每一步训练的逻辑：
     *  1. 从记忆中随机抽取 BATCH_SIZE 条经历
     *  2. 对每条经历，用 Bellman 方程计算"目标 Q 值"：
     *       - 若游戏已结束（done=true）：目标 Q = reward（没有未来）
     *       - 若游戏继续（done=false）：目标 Q = reward + γ × max(下一状态的 Q 值)
     *         （当前奖励 + 折扣后的未来最大价值）
     *  3. 只修改所选动作对应的 Q 值，其余动作保持不变
     *  4. 用（状态→目标Q向量）作为训练数据，更新主网络
     *  5. 衰减 ε，并每 100 步同步一次目标网络
     */
    async train(): Promise<number | null> {
        // 记忆不足一个 batch 时暂不训练，先让蛇多积累经验
        if (this.memory.length < this.BATCH_SIZE) return null

        // 从记忆中随机采样 BATCH_SIZE 条经历（有放回抽样）
        const batch = Array.from({ length: this.BATCH_SIZE }, () =>
            this.memory[Math.floor(Math.random() * this.memory.length)]
        )

        // 将 batch 中所有"当前状态"和"下一状态"分别打包成矩阵，批量送入网络预测，比逐条预测快得多
        const states = tf.tensor2d(batch.map(e => e.state))
        const nextStates = tf.tensor2d(batch.map(e => e.nextState))

        // 主网络预测当前状态的 Q 值（shape: BATCH_SIZE × 3）
        const curQs = this.model.predict(states) as tf.Tensor2D
        // 目标网络预测下一状态的 Q 值，用于计算 Bellman 目标
        const nxtQs = this.targetModel.predict(nextStates) as tf.Tensor2D

        // 把张量数据取回 JS 数组，方便后续逐条修改
        const curQArr = await curQs.array() as number[][]
        const nxtQArr = await nxtQs.array() as number[][]

        const xs: number[][] = []  // 训练输入：状态
        const ys: number[][] = []  // 训练标签：修正后的 Q 值向量

        for (let i = 0; i < this.BATCH_SIZE; i++) {
            const { state, action, reward, done } = batch[i]

            // 以当前 Q 值为基础，只修改实际执行的那个动作对应的值
            const target = [...curQArr[i]]

            if (done) {
                // 游戏结束，没有未来，目标 Q = 当前奖励
                target[action] = reward
            } else {
                // Bellman 方程：目标 Q = 当前奖励 + 折扣系数 × 下一状态所有动作中最大的 Q 值
                target[action] = reward + this.GAMMA * Math.max(...nxtQArr[i])
            }

            xs.push(state)
            ys.push(target)
        }

        // 用这批数据更新主网络的权重（epochs:1 表示只过一遍数据）
        const fitHistory = await this.model.fit(tf.tensor2d(xs), tf.tensor2d(ys), { epochs: 1, verbose: 0 })

        // 手动释放不再需要的张量，防止 GPU/内存泄漏
        tf.dispose([states, nextStates, curQs, nxtQs])

        // 衰减探索率：蛇每训练一步，随机探索的概率略微降低
        if (this.epsilon > this.EPSILON_MIN) this.epsilon *= this.EPSILON_DECAY

        // 每 100 步把主网络权重复制给目标网络，使目标网络跟上主网络的进度
        if (++this.syncCounter % 100 === 0) this.syncTarget()

        return fitHistory.history['loss'][0] as number
    }
}
