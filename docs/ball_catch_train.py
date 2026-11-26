"""ball_catch_train.py

第11回で作成した「斜めボールキャッチ」の Gymnasium 環境（ball_catch_env.py）に
Actor-Critic（PPO）を接続して AI プレーヤーを訓練し、「報酬設計（Reward Shaping）」の
改善前後で学習スピードと最終成績がどう変わるかを比較するプログラム。

※ ball_catch_game.py（第10回）・ball_catch_env.py（第11回）と同じフォルダに置いて実行してください。

比較する3つのエージェント（各 80 エピソード）：
  ① ランダム方策（第11回のベースライン）
  ② 初回訓練（元の報酬のみ：キャッチ +1.0 / ミス -1.0、途中の約85フレームはすべて 0.0）
  ③ 報酬改善後（Reward Shaping：パッド中央がボールの横位置に近づくとプラス・離れるとマイナス）
"""

import random
import sys
import time
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

try:
    from ball_catch_env import BallCatchEnv
    from ball_catch_game import BallCatchGame
except ImportError:
    print(
        "エラー: ball_catch_env.py または ball_catch_game.py が見つかりません。\n"
        "第10回・第11回のファイルと同じフォルダに保存してから再実行してください。"
    )
    sys.exit(1)

# 日本語フォント設定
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
plt.rcParams["axes.unicode_minus"] = False

# =====================================================================
# 訓練・報酬設計パラメータ（自分のゲームに合わせて調整するポイント）
# =====================================================================
TOTAL_EPISODES = 80             # 訓練エピソード数
EVAL_INTERVAL = 10              # 学習曲線グラフの集計間隔
TEST_EPISODES = 100             # 学習後のテスト評価エピソード数
SHAPING_COEF = 0.8              # ③ 誘導報酬（横方向の接近ヒント）の強さ
BASE_SEED = 7                   # 乱数シード


# =====================================================================
# 1. 報酬設計（Reward Shaping）ラッパー
# =====================================================================
class RewardShapedBallCatchWrapper:
    """元の環境を壊さずに、訓練時だけ誘導報酬（Reward Shaping）を加えるラッパー。

    LunarLander-v3 と同じ「ポテンシャル差分方式」を採用：
      Φ(s) = - | パッド中央の正規化X座標 - ボールの正規化X座標 |
      追加報酬 = SHAPING_COEF * ( Φ(s_{t+1}) - Φ(s_t) )
    近づいたステップだけプラス、離れたステップはマイナスになるため、
    「ただ近くに居座って報酬を稼ぐ（報酬ハッキング）」を防ぎつつ素早く誘導できます。
    """

    def __init__(self, env: BallCatchEnv, shaping_coef: float = 0.0):
        self.env = env
        self.shaping_coef = shaping_coef
        self.prev_potential = 0.0

    def _potential(self, obs: np.ndarray) -> float:
        max_paddle_x = BallCatchGame.WIDTH - BallCatchGame.PADDLE_WIDTH
        paddle_center_norm = (float(obs[0]) * max_paddle_x + BallCatchGame.PADDLE_WIDTH / 2.0) / BallCatchGame.WIDTH
        ball_x_norm = float(obs[1])
        return -abs(paddle_center_norm - ball_x_norm)

    def reset(self, seed=None):
        obs, info = self.env.reset(seed=seed)
        self.prev_potential = self._potential(obs)
        return obs, info

    def step(self, action):
        obs, orig_reward, terminated, truncated, info = self.env.step(action)
        cur_potential = self._potential(obs)

        train_reward = orig_reward
        if self.shaping_coef > 0.0:
            # キャッチまたはミスで新しいボールが出現したフレームでは基準距離をリセット
            if info.get("event") in ("CATCH", "MISS"):
                self.prev_potential = cur_potential
            else:
                train_reward += self.shaping_coef * (cur_potential - self.prev_potential)
                self.prev_potential = cur_potential

        info["orig_reward"] = orig_reward
        return obs, train_reward, terminated, truncated, info


# =====================================================================
# 2. NumPy 製 Actor-Critic（PPO）ネットワーク
# =====================================================================
def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


class ActorNet:
    def __init__(self, state_dim=5, hidden_dim=64, action_dim=3, lr=0.0015, seed=BASE_SEED):
        rng = np.random.default_rng(seed)
        self.lr = lr
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / state_dim), (state_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(hidden_dim, dtype=np.float32)
        self.W3 = rng.normal(0.0, 0.01, (hidden_dim, action_dim)).astype(np.float32)
        self.b3 = np.zeros(action_dim, dtype=np.float32)
        self.params = ["W1", "b1", "W2", "b2", "W3", "b3"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def forward(self, states: np.ndarray):
        h1 = np.tanh(states @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        probs = softmax(h2 @ self.W3 + self.b3)
        return probs, (states, h1, h2)

    def get_probs(self, state: np.ndarray) -> np.ndarray:
        probs, _ = self.forward(state[np.newaxis, :])
        return probs[0]

    def sample_action(self, state: np.ndarray, rng: np.random.Generator):
        probs = self.get_probs(state)
        a = int(rng.choice(len(probs), p=probs))
        return a, float(probs[a])

    def greedy_action(self, state: np.ndarray) -> int:
        return int(np.argmax(self.get_probs(state)))

    def apply_grads(self, dlogits: np.ndarray, cache, max_grad_norm=0.5):
        states, h1, h2 = cache
        dW3 = h2.T @ dlogits
        db3 = np.sum(dlogits, axis=0)
        dh2 = dlogits @ self.W3.T
        dz2 = dh2 * (1.0 - h2 * h2)
        dW2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (1.0 - h1 * h1)
        dW1 = states.T @ dz1
        db1 = np.sum(dz1, axis=0)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        if norm > max_grad_norm:
            for k in grads:
                grads[k] *= max_grad_norm / (norm + 1e-8)

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        c1, c2 = 1.0 - b1 ** self.t, 1.0 - b2 ** self.t
        for k in self.params:
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            setattr(self, k, getattr(self, k) - self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + eps))


class CriticNet:
    def __init__(self, state_dim=5, hidden_dim=64, lr=0.003, seed=BASE_SEED + 100):
        rng = np.random.default_rng(seed)
        self.lr = lr
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / state_dim), (state_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(hidden_dim, dtype=np.float32)
        self.W3 = rng.normal(0.0, 0.1, (hidden_dim, 1)).astype(np.float32)
        self.b3 = np.zeros(1, dtype=np.float32)
        self.params = ["W1", "b1", "W2", "b2", "W3", "b3"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def forward(self, states: np.ndarray):
        h1 = np.tanh(states @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        vals = (h2 @ self.W3 + self.b3)[:, 0]
        return vals, (states, h1, h2)

    def predict(self, state: np.ndarray) -> float:
        vals, _ = self.forward(state[np.newaxis, :])
        return float(vals[0])

    def update(self, states: np.ndarray, targets: np.ndarray, max_grad_norm=0.5):
        vals, (states, h1, h2) = self.forward(states)
        n = len(states)
        dval = (2.0 / n) * np.clip(vals - targets, -20.0, 20.0)[:, np.newaxis].astype(np.float32)
        dW3 = h2.T @ dval
        db3 = np.sum(dval, axis=0)
        dh2 = dval @ self.W3.T
        dz2 = dh2 * (1.0 - h2 * h2)
        dW2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dh1 = dz2 @ self.W2.T
        dz1 = dh1 * (1.0 - h1 * h1)
        dW1 = states.T @ dz1
        db1 = np.sum(dz1, axis=0)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        if norm > max_grad_norm:
            for k in grads:
                grads[k] *= max_grad_norm / (norm + 1e-8)

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        c1, c2 = 1.0 - b1 ** self.t, 1.0 - b2 ** self.t
        for k in self.params:
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            setattr(self, k, getattr(self, k) - self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + eps))


# =====================================================================
# 3. 訓練とテスト評価
# =====================================================================
def train_ppo_ball_catch(label: str, shaping_coef: float, num_episodes=TOTAL_EPISODES, seed=BASE_SEED):
    rng = np.random.default_rng(seed)
    base_env = BallCatchEnv(render_mode=None)
    env = RewardShapedBallCatchWrapper(base_env, shaping_coef=shaping_coef)

    actor = ActorNet(seed=seed)
    critic = CriticNet(seed=seed + 100)

    eval_eps, eval_catches, recent_catches = [], [], []
    buf_s, buf_a, buf_oldp, buf_r, buf_term, buf_last_v = [], [], [], [], [], []
    rollout_target = 1024
    gamma, gae_lambda, clip_eps = 0.99, 0.95, 0.2

    print(f"\n{label} を訓練中 ({num_episodes} エピソード, 誘導報酬係数={shaping_coef})...")
    t0 = time.time()

    for ep in range(1, num_episodes + 1):
        s, info = env.reset(seed=seed * 10000 + ep)
        done = False
        while not done:
            a, prob_a = actor.sample_action(s, rng)
            ns, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated

            buf_s.append(s)
            buf_a.append(a)
            buf_oldp.append(prob_a)
            buf_r.append(r)
            buf_term.append(1.0 if terminated else 0.0)
            if done:
                last_v = 0.0 if terminated else critic.predict(ns)
                buf_last_v.append((len(buf_s) - 1, last_v))
            s = ns

        recent_catches.append(info["score"])

        if len(buf_s) >= rollout_target or ep == num_episodes:
            states_arr = np.array(buf_s, dtype=np.float32)
            actions_arr = np.array(buf_a, dtype=np.int64)
            old_probs_arr = np.array(buf_oldp, dtype=np.float32)
            rewards_arr = np.array(buf_r, dtype=np.float32)
            term_arr = np.array(buf_term, dtype=np.float32)
            n = len(states_arr)
            values, _ = critic.forward(states_arr)
            ep_end_map = dict(buf_last_v)

            advantages = np.zeros(n, dtype=np.float32)
            gae = 0.0
            for t in reversed(range(n)):
                if t in ep_end_map:
                    next_val = ep_end_map[t]
                    delta = rewards_arr[t] + gamma * next_val * (1.0 - term_arr[t]) - values[t]
                    gae = delta
                else:
                    delta = rewards_arr[t] + gamma * values[t + 1] - values[t]
                    gae = delta + gamma * gae_lambda * gae
                advantages[t] = gae
            returns = advantages + values
            adv_norm = (advantages - np.mean(advantages)) / (np.std(advantages) + 1e-8)

            for _ in range(5):
                perm = rng.permutation(n)
                for start in range(0, n, 256):
                    idx = perm[start : start + 256]
                    bs, ba, boldp, badv, bret = (
                        states_arr[idx],
                        actions_arr[idx],
                        old_probs_arr[idx],
                        adv_norm[idx],
                        returns[idx],
                    )
                    m = len(idx)
                    probs, cache = actor.forward(bs)
                    pi_a = probs[np.arange(m), ba]
                    ratio = pi_a / (boldp + 1e-8)
                    unclipped = ratio * badv
                    clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv
                    active = (unclipped <= clipped).astype(np.float32)
                    weight = active * ratio * badv

                    dlogits = probs.copy()
                    dlogits[np.arange(m), ba] -= 1.0
                    log_p = np.log(probs + 1e-8)
                    ent_each = -np.sum(probs * log_p, axis=1, keepdims=True)
                    d_neg_ent = probs * (log_p + ent_each)
                    dlogits = (dlogits * weight[:, np.newaxis] + 0.008 * d_neg_ent) / m
                    actor.apply_grads(dlogits.astype(np.float32), cache)
                    critic.update(bs, bret)

            buf_s.clear()
            buf_a.clear()
            buf_oldp.clear()
            buf_r.clear()
            buf_term.clear()
            buf_last_v.clear()

        if ep % EVAL_INTERVAL == 0:
            avg_c = float(np.mean(recent_catches))
            eval_eps.append(ep)
            eval_catches.append(avg_c)
            recent_catches = []
            if ep % 20 == 0 or ep == num_episodes:
                print(f"  {ep:3d} / {num_episodes} 完了 (直近平均キャッチ数: {avg_c:.2f} / 10 個)")

    base_env.close()
    print(f"  -> 完了 ({time.time() - t0:.2f} 秒)")
    return actor, eval_eps, eval_catches


def evaluate_ball_catch(actor=None, num_episodes=TEST_EPISODES, seed=42):
    """元の環境ルール（誘導報酬なし）で公平に 100 エピソードのテスト成績を計測する"""
    rng = np.random.default_rng(seed)
    env = BallCatchEnv(render_mode=None)
    env.action_space.seed(seed)
    orig_rewards, catches = [], []
    clear_count = 0

    for ep in range(num_episodes):
        s, info = env.reset(seed=seed + ep)
        done = False
        tot_r = 0.0
        while not done:
            if actor is None:
                action = env.action_space.sample()
            else:
                action, _ = actor.sample_action(s, rng)
            s, r, terminated, truncated, info = env.step(action)
            tot_r += r
            done = terminated or truncated
        orig_rewards.append(tot_r)
        catches.append(info["score"])
        if info["status"] == "CLEAR":
            clear_count += 1

    env.close()
    return float(np.mean(orig_rewards)), float(np.mean(catches)), clear_count / num_episodes * 100.0


def plot_ball_catch_result(episodes, rand_avg_catch, sparse_catches, shaped_catches, save_path="ball_catch_train_result.png", show_window=True):
    fig, ax = plt.subplots(figsize=(9.6, 5.4), dpi=120)

    ax.axhline(10.0, color="#047857", linestyle="--", linewidth=1.5, label="ゲームクリア（10 個キャッチ満点）")
    ax.plot(
        episodes,
        shaped_catches,
        color="#2563eb",
        linewidth=2.8,
        marker="o",
        markersize=5,
        label=f"③ 報酬改善後（Reward Shaping あり: 係数={SHAPING_COEF}）",
    )
    ax.plot(
        episodes,
        sparse_catches,
        color="#ea580c",
        linewidth=2.4,
        marker="s",
        markersize=4.5,
        label="② 初回訓練（元の報酬のみ：キャッチ +1 / ミス -1）",
    )
    ax.axhline(
        rand_avg_catch,
        color="#dc2626",
        linestyle=":",
        linewidth=2.0,
        label=f"① ランダム方策ベースライン（平均 {rand_avg_catch:.2f} 個）",
    )

    ax.set_title(
        "斜めボールキャッチ AI の訓練比較：元の疎報酬 vs 報酬設計の改善（Reward Shaping）",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("学習エピソード数", fontsize=12)
    ax.set_ylabel(f"直近 {EVAL_INTERVAL} エピソードの平均キャッチ数（上限 10 個）", fontsize=12)
    ax.set_ylim(0, 10.8)
    ax.set_xlim(0, max(episodes) * 1.03)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"{int(x):,}"))
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.91), fontsize=10, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\n比較グラフを保存しました: {save_path}")
    if show_window:
        plt.show()
    plt.close(fig)


def run_visual_demo(actor, num_episodes=2):
    print(f"\nPygame ウィンドウで報酬改善後の学習済み AI のプレイを {num_episodes} エピソード実演します...")
    print("（途中で終了したい場合は ESC キーまたはウィンドウの閉じるボタンを押してください）")
    rng = np.random.default_rng(500)
    env = BallCatchEnv(render_mode="human")
    try:
        for ep in range(1, num_episodes + 1):
            s, _ = env.reset(seed=500 + ep)
            done = False
            tot_r = 0.0
            while not done:
                action, _ = actor.sample_action(s, rng)
                s, r, terminated, truncated, info = env.step(action)
                tot_r += r
                done = terminated or truncated
            print(
                f"  実演エピソード {ep}: 結果={info['status']}, "
                f"キャッチ数={info['score']}/10, 元の総報酬={tot_r:+.1f}"
            )
            for _ in range(50):
                env.render()
    finally:
        env.close()


def main():
    no_gui = "--no-gui" in sys.argv
    random.seed(BASE_SEED)
    np.random.seed(BASE_SEED)

    print("=" * 70)
    print("  BallCatchEnv 強化学習実験：初回訓練 vs 報酬設計（Reward Shaping）改善")
    print("=" * 70)

    # ② 初回訓練（元の報酬のみ）
    actor_sparse, episodes, sparse_catches = train_ppo_ball_catch(
        "[1/2] ② 初回訓練（元の報酬のみ）", shaping_coef=0.0
    )

    # ③ 報酬改善後（接近・離反の誘導報酬あり）
    actor_shaped, _, shaped_catches = train_ppo_ball_catch(
        "[2/2] ③ 報酬改善後（Reward Shaping あり）", shaping_coef=SHAPING_COEF
    )

    # 元の環境ルールで 100 エピソードの公平なテスト比較
    rand_r, rand_c, rand_clr = evaluate_ball_catch(actor=None)
    sparse_r, sparse_c, sparse_clr = evaluate_ball_catch(actor=actor_sparse)
    shaped_r, shaped_c, shaped_clr = evaluate_ball_catch(actor=actor_shaped)

    print("\n" + "=" * 70)
    print(f"  テスト評価結果 ({TEST_EPISODES} エピソード / 元のゲームルールで公平比較)")
    print("=" * 70)
    print(f"{'エージェント':<32} {'元の平均総報酬':>12} {'平均キャッチ数':>14} {'クリア率':>10}")
    print("-" * 70)
    print(f"{'① ランダム方策 (第11回ベースライン)':<27} {rand_r:+11.2f} {rand_c:11.2f} / 10 個 {rand_clr:9.1f}%")
    print(f"{f'② 初回訓練 (元の報酬のみ・{TOTAL_EPISODES}回)':<28} {sparse_r:+11.2f} {sparse_c:11.2f} / 10 個 {sparse_clr:9.1f}%")
    print(f"{f'③ 報酬改善後 (Reward Shaping・{TOTAL_EPISODES}回)':<26} {shaped_r:+11.2f} {shaped_c:11.2f} / 10 個 {shaped_clr:9.1f}%")
    print("-" * 70)

    plot_ball_catch_result(
        episodes,
        rand_c,
        sparse_catches,
        shaped_catches,
        save_path="ball_catch_train_result.png",
        show_window=not no_gui,
    )

    if not no_gui:
        run_visual_demo(actor_shaped, num_episodes=2)


if __name__ == "__main__":
    main()
