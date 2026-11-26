"""cartpole_dqn.py

Gymnasium の "CartPole-v1"（倒立振子）環境において、以下の3つの手法の
学習効率と安定性を比較する実験プログラム（追加の深層学習ライブラリ不要・NumPy のみで動作）：

  ① 離散化 Q-learning（第10回の手法：4つの連続状態を6区間に離散化して表に記録）
  ② DQN（工夫なし）：離散化なしでニューラルネットワークを使うが、
     「経験再生」も「ターゲットネットワーク」も使わずに直前の1歩で毎回更新
  ③ DQN（経験再生 ＋ ターゲットネットワークあり）：
     4つの連続状態をそのまま入力し、リプレイバッファからのランダム抽出と
     固定ターゲットネットワークで安定して学習する標準的な DQN

エピソード数に対する平均維持ステップ数（25エピソードごとの平均）の推移を可視化し、
グラフ画像 'cartpole_dqn_result.png' に保存するとともに画面表示します。
さらに学習完了後、学習済み DQN エージェントによる実演（Pygame 描画）を行います。
"""

from collections import defaultdict
import random
import sys
import time
import gymnasium as gym
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# 日本語フォントの設定（macOS / Windows / Linux 対応）
plt.rcParams["font.sans-serif"] = [
    "Hiragino Sans",
    "Hiragino Kaku Gothic ProN",
    "Hiragino Maru Gothic Pro",
    "Yu Gothic",
    "Meiryo",
    "BIZ UDGothic",
    "TakaoExGothic",
    "IPAexGothic",
    "sans-serif",
]
plt.rcParams["axes.unicode_minus"] = False  # マイナス記号の文字化け防止


# =====================================================================
# 実験設定（練習問題でここを書き換えて実験してみましょう！）
# =====================================================================
TOTAL_EPISODES = 400            # 各手法の学習エピソード数
EVAL_INTERVAL = 25              # グラフ描画用の平均ステップ数の集計間隔
TEST_EPISODES = 100             # 学習後のテスト評価エピソード数（探索なし ε = 0）
BASE_SEED = 7                   # 乱数シード（再現性確保用）

# ③ 標準 DQN の設定（練習問題で True / False や数値を変更して試せます）
USE_EXPERIENCE_REPLAY = True    # 経験再生（リプレイバッファ）を使うか
USE_TARGET_NETWORK = True       # ターゲットネットワークを使うか
TARGET_UPDATE_STEPS = 200       # ターゲットネットワークを同期する間隔（ステップ数）
BUFFER_CAPACITY = 50000         # リプレイバッファの最大記憶数
BATCH_SIZE = 64                 # 1回の学習でランダムに取り出す経験の数
GAMMA = 0.99                    # 割引率 γ
LEARNING_RATE = 0.001           # 学習率（Adam）
HIDDEN_SIZE = 64                # ニューラルネットワークの中間層のニューロン数
EPS_DECAY_STEPS = 8000          # 探索率 ε を 1.0 -> 0.04 へ減衰させるステップ数


# =====================================================================
# 1. 第10回の手法：連続状態の離散化（Binning）と Q-learning
# =====================================================================
DEG_6 = np.deg2rad(6.0)
DEG_1 = np.deg2rad(1.0)

BINS = [
    [-1.2, -0.3, 0.0, 0.3, 1.2],                   # 1. カートの位置 x (6区間)
    [-1.5, -0.3, 0.0, 0.3, 1.5],                   # 2. カートの速度 v (6区間)
    [-DEG_6, -DEG_1, 0.0, DEG_1, DEG_6],           # 3. ポールの角度 θ (6区間)
    [-2.0, -2.0 / 3.0, 0.0, 2.0 / 3.0, 2.0],       # 4. ポールの角速度 ω (6区間)
]


def discretize(state):
    """4つの連続値 [x, v, theta, omega] を離散状態の整数タプルに変換する"""
    return tuple(int(np.digitize(state[i], BINS[i])) for i in range(4))


def train_discretized_qlearning(
    env, num_episodes=TOTAL_EPISODES, eval_interval=EVAL_INTERVAL, base_seed=BASE_SEED
):
    """第10回と同じ離散化 Q-learning（6区間, γ = 1.0）で学習する"""
    random.seed(base_seed)
    np.random.seed(base_seed)

    Q = defaultdict(lambda: [200.0, 200.0])
    eval_episodes = []
    eval_steps = []
    recent_steps = []

    print(f"\n[1/3] ① 離散化 Q-learning（第10回の手法）で学習中 ({num_episodes:,} エピソード)...")
    start_time = time.time()

    for ep in range(1, num_episodes + 1):
        epsilon = max(0.01, 0.5 * (0.992 ** ep))
        alpha = max(0.05, 0.5 * (0.996 ** ep))

        state, _ = env.reset(seed=base_seed * 10000 + ep)
        s = discretize(state)
        done = False
        steps = 0

        while not done:
            if random.random() < epsilon:
                action = random.randint(0, 1)
            else:
                action = 0 if Q[s][0] >= Q[s][1] else 1

            next_state, reward, terminated, truncated, _ = env.step(action)
            ns = discretize(next_state)
            done = terminated or truncated
            steps += 1

            target = reward if terminated else reward + max(Q[ns])
            Q[s][action] += alpha * (target - Q[s][action])
            s = ns

        recent_steps.append(steps)
        if ep % eval_interval == 0:
            avg_s = sum(recent_steps) / len(recent_steps)
            eval_episodes.append(ep)
            eval_steps.append(avg_s)
            recent_steps = []
            if ep % 100 == 0:
                print(f"  離散化QL : {ep:4d} / {num_episodes} 完了 (直近平均: {avg_s:5.1f} ステップ)")

    elapsed = time.time() - start_time
    print(f"  -> 離散化 Q-learning の学習完了 ({elapsed:.2f} 秒)")
    return Q, eval_episodes, eval_steps


# =====================================================================
# 2. NumPy 製 3層ニューラルネットワーク（入力4 -> 中間64 -> 中間64 -> 出力2）
# =====================================================================
class QNetwork:
    """状態（4つの連続値）から左右2行動の Q 値を予測するニューラルネットワーク"""

    def __init__(
        self, input_dim=4, hidden_dim=HIDDEN_SIZE, output_dim=2, lr=LEARNING_RATE, seed=BASE_SEED
    ):
        rng = np.random.default_rng(seed)
        self.lr = lr

        # He 初期化（ReLU 活性化関数に適した初期重み）
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / input_dim), (input_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(hidden_dim, dtype=np.float32)
        self.W3 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, output_dim)).astype(np.float32)
        self.b3 = np.zeros(output_dim, dtype=np.float32)

        # Adam 最適化アルゴリズム用のモーメント変数
        self.params = ["W1", "b1", "W2", "b2", "W3", "b3"]
        self.m = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.v = {p: np.zeros_like(getattr(self, p)) for p in self.params}
        self.t = 0

    def forward(self, x):
        """順伝播：状態 x（形状 [batch, 4]）から各行動の Q 値（形状 [batch, 2]）を計算"""
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)  # ReLU
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0.0, z2)  # ReLU
        q = a2 @ self.W3 + self.b3
        return q, (x, z1, a1, z2, a2)

    def predict(self, state):
        """1つの状態（長さ4の配列）に対して Q 値 [左, 右] を予測する"""
        x = np.asarray(state, dtype=np.float32).reshape(1, -1)
        q, _ = self.forward(x)
        return q[0]

    def copy_weights_from(self, other):
        """別のネットワーク（メインネット）から重みを丸ごとコピーする（ターゲットネット同期用）"""
        for p in self.params:
            setattr(self, p, getattr(other, p).copy())

    def update(self, states, actions, targets):
        """誤差逆伝播法（クリップ付き二乗誤差 + Adam）で重みを1回更新する"""
        batch_size = states.shape[0]
        q_pred, (x, z1, a1, z2, a2) = self.forward(states)

        # 選択した行動の Q 値に対する誤差（TD誤差）
        idx = np.arange(batch_size)
        td_error = q_pred[idx, actions] - targets
        grad_selected = np.clip(td_error, -10.0, 10.0) / batch_size

        dq = np.zeros_like(q_pred)
        dq[idx, actions] = grad_selected

        # 逆伝播（出力層 -> 中間層2 -> 中間層1）
        dW3 = a2.T @ dq
        db3 = np.sum(dq, axis=0)

        da2 = dq @ self.W3.T
        dz2 = da2 * (z2 > 0.0)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)

        da1 = dz2 @ self.W2.T
        dz1 = da1 * (z1 > 0.0)
        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

        # Adam によるパラメータ更新
        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        bc1 = 1.0 - beta1 ** self.t
        bc2 = 1.0 - beta2 ** self.t

        for p in self.params:
            g = grads[p]
            self.m[p] = beta1 * self.m[p] + (1.0 - beta1) * g
            self.v[p] = beta2 * self.v[p] + (1.0 - beta2) * (g * g)
            m_hat = self.m[p] / bc1
            v_hat = self.v[p] / bc2
            setattr(self, p, getattr(self, p) - self.lr * m_hat / (np.sqrt(v_hat) + eps))


# =====================================================================
# 3. 経験再生用リプレイバッファ（「思い出ノート」）
# =====================================================================
class ReplayBuffer:
    """過去の経験 (状態, 行動, 報酬, 次の状態, 終了フラグ) を蓄え、ランダムに抽出する"""

    def __init__(self, capacity=BUFFER_CAPACITY, state_dim=4):
        self.capacity = capacity
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.terminateds = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(self, state, action, reward, next_state, terminated):
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = next_state
        self.terminateds[self.pos] = 1.0 if terminated else 0.0
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, rng):
        indices = rng.integers(0, self.size, size=batch_size)
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.terminateds[indices],
        )


# =====================================================================
# 4. DQN の学習関数（経験再生・ターゲットネットワークの ON/OFF 切替対応）
# =====================================================================
def train_dqn(
    env,
    label,
    short_label,
    step_tag,
    use_replay=True,
    use_target_net=True,
    num_episodes=TOTAL_EPISODES,
    eval_interval=EVAL_INTERVAL,
    base_seed=BASE_SEED,
):
    """DQN で学習を行う（use_replay / use_target_net で2つの工夫の有効・無効を切替可能）"""
    random.seed(base_seed)
    np.random.seed(base_seed)
    rng = np.random.default_rng(base_seed)

    main_net = QNetwork(lr=LEARNING_RATE, seed=base_seed)
    target_net = QNetwork(lr=LEARNING_RATE, seed=base_seed)
    target_net.copy_weights_from(main_net)

    buffer = ReplayBuffer(capacity=BUFFER_CAPACITY)

    eval_episodes = []
    eval_steps = []
    recent_steps = []
    total_steps = 0

    print(f"\n[{step_tag}] {label} で学習中 ({num_episodes:,} エピソード)...")
    start_time = time.time()

    for ep in range(1, num_episodes + 1):
        state, _ = env.reset(seed=base_seed * 10000 + ep)
        state = np.asarray(state, dtype=np.float32)
        done = False
        steps = 0

        while not done:
            # 探索率 ε を経過ステップ数に応じて 1.0 -> 0.04 へ線形減衰
            frac = min(1.0, total_steps / EPS_DECAY_STEPS)
            epsilon = 1.0 + frac * (0.04 - 1.0)

            if rng.random() < epsilon:
                action = int(rng.integers(0, 2))
            else:
                q_vals = main_net.predict(state)
                action = int(np.argmax(q_vals))

            next_state, reward, terminated, truncated, _ = env.step(action)
            next_state = np.asarray(next_state, dtype=np.float32)
            done = terminated or truncated
            steps += 1
            total_steps += 1

            # 目標値計算に使うネットワークを選択（ターゲットネット有効なら固定ネットを使用）
            eval_net = target_net if use_target_net else main_net

            if use_replay:
                # 経験を「思い出ノート」に保存し、ランダムに取り出して学習する
                buffer.push(state, action, reward, next_state, terminated)
                if buffer.size >= 1000 and total_steps % 4 == 0:
                    for _ in range(2):
                        b_s, b_a, b_r, b_ns, b_term = buffer.sample(BATCH_SIZE, rng)
                        next_q, _ = eval_net.forward(b_ns)
                        max_next_q = np.max(next_q, axis=1)
                        targets = b_r + GAMMA * max_next_q * (1.0 - b_term)
                        main_net.update(b_s, b_a, targets)
            else:
                # 経験再生なし：直前の1ステップだけを時系列順にそのまま学習する
                s_arr = state.reshape(1, -1)
                a_arr = np.array([action], dtype=np.int64)
                ns_arr = next_state.reshape(1, -1)
                next_q, _ = eval_net.forward(ns_arr)
                max_next_q = float(np.max(next_q[0]))
                target_val = reward if terminated else reward + GAMMA * max_next_q
                main_net.update(s_arr, a_arr, np.array([target_val], dtype=np.float32))

            # 一定ステップごとにターゲットネットワークを最新に同期する
            if use_target_net and total_steps % TARGET_UPDATE_STEPS == 0:
                target_net.copy_weights_from(main_net)

            state = next_state

        recent_steps.append(steps)
        if ep % eval_interval == 0:
            avg_s = sum(recent_steps) / len(recent_steps)
            eval_episodes.append(ep)
            eval_steps.append(avg_s)
            recent_steps = []
            if ep % 100 == 0:
                print(f"  {short_label} : {ep:4d} / {num_episodes} 完了 (直近平均: {avg_s:5.1f} ステップ)")

    elapsed = time.time() - start_time
    print(f"  -> {label} の学習完了 ({elapsed:.2f} 秒)")
    return main_net, eval_episodes, eval_steps


# =====================================================================
# 5. テスト評価用関数（探索なし: ε = 0）
# =====================================================================
def evaluate_qtable(env, Q, num_episodes=TEST_EPISODES, seed_offset=90000):
    """離散化 Q-learning をテスト評価し、平均維持ステップ数と500ステップ完走率(%)を返す"""
    steps_list = []
    clear_count = 0
    for i in range(num_episodes):
        state, _ = env.reset(seed=seed_offset + i)
        s = discretize(state)
        done = False
        steps = 0
        while not done:
            action = 0 if Q[s][0] >= Q[s][1] else 1
            next_state, _, terminated, truncated, _ = env.step(action)
            s = discretize(next_state)
            done = terminated or truncated
            steps += 1
        steps_list.append(steps)
        if steps >= 500:
            clear_count += 1
    return float(np.mean(steps_list)), clear_count / num_episodes * 100.0


def evaluate_dqn(env, net, num_episodes=TEST_EPISODES, seed_offset=90000):
    """DQN をテスト評価し、平均維持ステップ数と500ステップ完走率(%)を返す"""
    steps_list = []
    clear_count = 0
    for i in range(num_episodes):
        state, _ = env.reset(seed=seed_offset + i)
        done = False
        steps = 0
        while not done:
            action = int(np.argmax(net.predict(state)))
            state, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        steps_list.append(steps)
        if steps >= 500:
            clear_count += 1
    return float(np.mean(steps_list)), clear_count / num_episodes * 100.0


# =====================================================================
# 6. 比較グラフの描画
# =====================================================================
def plot_comparison(
    episodes,
    ql_steps,
    naive_dqn_steps,
    dqn_steps,
    save_path="cartpole_dqn_result.png",
    show_window=True,
):
    """3つの手法の学習曲線を1枚のグラフに重ねて描画・保存する"""
    fig, ax = plt.subplots(figsize=(11, 6.5))

    ax.plot(
        episodes,
        ql_steps,
        color="#ea580c",
        linestyle="-",
        linewidth=2.3,
        label="① 離散化 Q-learning（第10回の手法：6区間離散化）",
    )
    ax.plot(
        episodes,
        naive_dqn_steps,
        color="#dc2626",
        linestyle="--",
        linewidth=2.2,
        alpha=0.9,
        label="② DQN（工夫なし：経験再生なし・ターゲットネットなし）",
    )
    ax.plot(
        episodes,
        dqn_steps,
        color="#2563eb",
        linestyle="-",
        linewidth=2.8,
        label="③ DQN（標準：経験再生 ＋ ターゲットネットワークあり）",
    )

    ax.axhline(
        500,
        color="#047857",
        linestyle="--",
        linewidth=1.5,
        alpha=0.85,
        label="クリア上限（500 ステップ満点）",
    )

    ax.set_title(
        "CartPole-v1 における学習比較：離散化 Q-learning vs DQN（工夫なし / 工夫あり）",
        fontsize=13.5,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("学習エピソード数", fontsize=12)
    ax.set_ylabel(f"直近 {EVAL_INTERVAL} エピソードの平均維持ステップ数", fontsize=12)
    ax.set_ylim(0, 545)
    ax.set_xlim(0, max(episodes) * 1.02)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"{int(x):,}"))

    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(loc="upper left", fontsize=10.2, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\n比較グラフを保存しました: {save_path}")
    if show_window:
        plt.show()
    plt.close(fig)


# =====================================================================
# 7. 学習済み DQN エージェントの実演（Pygame ウィンドウ描画）
# =====================================================================
def run_visual_demo(net, num_demo_episodes=2):
    """学習済み DQN エージェントが実際にカートを制御する様子を描画する"""
    print("\n" + "=" * 68)
    print("  学習済み DQN エージェントによる実演 (Pygame ウィンドウ)")
    print("=" * 68)
    try:
        demo_env = gym.make("CartPole-v1", render_mode="human")
        for ep in range(1, num_demo_episodes + 1):
            state, _ = demo_env.reset(seed=99000 + ep)
            done = False
            steps = 0
            while not done:
                action = int(np.argmax(net.predict(state)))
                state, _, terminated, truncated, _ = demo_env.step(action)
                done = terminated or truncated
                steps += 1
            print(f"  実演エピソード {ep}: {steps} ステップ維持！")
        demo_env.close()
    except Exception as e:
        print(f"  (画面描画をスキップしました: {e})")


# =====================================================================
# 8. メイン処理
# =====================================================================
def main():
    no_gui = "--no-gui" in sys.argv
    env = gym.make("CartPole-v1")

    print("=" * 68)
    print("  CartPole-v1 学習比較シミュレーション：離散化 Q-learning vs DQN")
    print(f"  総エピソード数: {TOTAL_EPISODES:,} 回 (評価間隔: {EVAL_INTERVAL} 回)")
    print(f"  ③ DQN 設定: 経験再生={USE_EXPERIENCE_REPLAY}, ターゲットネット={USE_TARGET_NETWORK}")
    print("=" * 68)

    # 1. ① 離散化 Q-learning（第10回の手法）
    Q_ql, episodes, ql_steps = train_discretized_qlearning(env)

    # 2. ② DQN（工夫なし：経験再生なし・ターゲットネットワークなし）
    net_naive, _, naive_steps = train_dqn(
        env,
        label="② DQN（工夫なし）",
        short_label="DQN(工夫なし)",
        step_tag="2/3",
        use_replay=False,
        use_target_net=False,
    )

    # 3. ③ DQN（標準：経験再生 ＋ ターゲットネットワークあり）
    net_dqn, _, dqn_steps = train_dqn(
        env,
        label="③ DQN（標準）",
        short_label="DQN(標準)    ",
        step_tag="3/3",
        use_replay=USE_EXPERIENCE_REPLAY,
        use_target_net=USE_TARGET_NETWORK,
    )

    # 4. 学習完了後のテスト評価（100エピソード, 探索なし ε = 0）
    print("\n" + "=" * 68)
    print(f"  学習完了後のテスト評価 ({TEST_EPISODES} エピソード, 探索なし ε = 0)")
    print("=" * 68)

    ql_avg, ql_clr = evaluate_qtable(env, Q_ql)
    naive_avg, naive_clr = evaluate_dqn(env, net_naive)
    dqn_avg, dqn_clr = evaluate_dqn(env, net_dqn)

    print(f"{'手法':<30} {'平均維持ステップ数':>14} {'500ステップ完走率':>16}")
    print("-" * 66)
    print(f"{'① 離散化 Q-learning (6区間)':<27} {ql_avg:12.1f} 歩 {ql_clr:15.1f}%")
    print(f"{'② DQN (工夫なし)':<28} {naive_avg:12.1f} 歩 {naive_clr:15.1f}%")
    print(f"{'③ DQN (経験再生+ターゲットネット)':<23} {dqn_avg:12.1f} 歩 {dqn_clr:15.1f}%")
    print("-" * 66)

    env.close()

    # 5. 学習曲線の比較グラフを描画・保存
    plot_comparison(
        episodes,
        ql_steps,
        naive_steps,
        dqn_steps,
        save_path="cartpole_dqn_result.png",
        show_window=not no_gui,
    )

    # 6. Pygame ウィンドウでの実演（--no-gui 指定時はスキップ）
    if not no_gui:
        run_visual_demo(net_dqn, num_demo_episodes=2)


if __name__ == "__main__":
    main()
