"""ball_catch_eval.py

第10回〜第12回で作成・訓練した「斜めボールキャッチ」環境（ball_catch_env.py）において、
第13回「ミニプロジェクト(4)：訓練結果の分析・考察」の具体例として、以下の3つの観点から
AIプレーヤーを多角的に評価・可視化する分析プログラム：

  観点① 学習曲線とばらつき（分散）の分析：各エピソードの生スコアと移動平均を重ねて描画
  観点② ベースラインとの定量比較（100エピソード共通テスト）：
         ① ランダム方策 ／ ② 単純ルール方策（下半分に来てから反応） ／ ③ DQN ／ ④ PPO
  観点③ 獲得された戦略の分析：行動選択比率（左・静止・右）と「壁反射ボール」のキャッチ成功率

※ ball_catch_game.py（第10回）・ball_catch_env.py（第11回）・ball_catch_train.py（第12回）と
   同じフォルダに置いて実行してください。
"""

from collections import deque
import random
import sys
import time
import matplotlib.pyplot as plt
import numpy as np

try:
    from ball_catch_env import BallCatchEnv
    from ball_catch_game import BallCatchGame
    from ball_catch_train import ActorNet, CriticNet, RewardShapedBallCatchWrapper
except ImportError:
    print(
        "エラー: ball_catch_game.py / ball_catch_env.py / ball_catch_train.py が見つかりません。\n"
        "第10回〜第12回のファイルと同じフォルダに保存してから再実行してください。"
    )
    sys.exit(1)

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

TRAIN_EPISODES = 80
TEST_EPISODES = 100
SHAPING_COEF = 0.8
BASE_SEED = 7


class BallCatchQNet:
    """比較用の 3層 DQN ネットワーク（NumPy 実装）。"""

    def __init__(self, state_dim=5, hidden_dim=64, action_dim=3, lr=0.002, seed=BASE_SEED):
        rng = np.random.default_rng(seed)
        self.lr = lr
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / state_dim), (state_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(hidden_dim, dtype=np.float32)
        self.W3 = rng.normal(0.0, 0.05, (hidden_dim, action_dim)).astype(np.float32)
        self.b3 = np.zeros(action_dim, dtype=np.float32)
        self.params = ["W1", "b1", "W2", "b2", "W3", "b3"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def copy_from(self, other: "BallCatchQNet"):
        for k in self.params:
            setattr(self, k, getattr(other, k).copy())

    def forward(self, x: np.ndarray):
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0.0, z2)
        return a2 @ self.W3 + self.b3, (x, z1, a1, z2, a2)

    def predict(self, s: np.ndarray) -> np.ndarray:
        q, _ = self.forward(s[np.newaxis, :])
        return q[0]

    def train_step(self, states, actions, targets):
        q, (x, z1, a1, z2, a2) = self.forward(states)
        n = len(states)
        dq = np.zeros_like(q)
        dq[np.arange(n), actions] = (2.0 / n) * np.clip(q[np.arange(n), actions] - targets, -5.0, 5.0)
        dW3 = a2.T @ dq
        db3 = np.sum(dq, axis=0)
        dz2 = (dq @ self.W3.T) * (z2 > 0)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dz1 = (dz2 @ self.W2.T) * (z1 > 0)
        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)
        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
        self.t += 1
        c1, c2 = 1.0 - 0.9 ** self.t, 1.0 - 0.999 ** self.t
        for k in self.params:
            g = grads[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
            setattr(self, k, getattr(self, k) - self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + 1e-8))


def simple_rule_action(obs: np.ndarray) -> int:
    """② 単純ルール方策：ボールが画面の下3分の1付近（y > 0.65）に来てから現在位置へ向かう。"""
    max_px = BallCatchGame.WIDTH - BallCatchGame.PADDLE_WIDTH
    paddle_center = (float(obs[0]) * max_px + BallCatchGame.PADDLE_WIDTH / 2.0) / BallCatchGame.WIDTH
    ball_x, ball_y = float(obs[1]), float(obs[2])
    if ball_y < 0.65:
        return 1  # まだ遠い（上側にある）うちは動かず様子見（静止）
    if ball_x < paddle_center - 0.03:
        return 0  # 左移動
    if ball_x > paddle_center + 0.03:
        return 2  # 右移動
    return 1


def train_dqn_agent(num_episodes=TRAIN_EPISODES, seed=BASE_SEED):
    rng = np.random.default_rng(seed)
    base_env = BallCatchEnv(render_mode=None)
    env = RewardShapedBallCatchWrapper(base_env, shaping_coef=SHAPING_COEF)
    q_net = BallCatchQNet(seed=seed)
    target_net = BallCatchQNet(seed=seed)
    target_net.copy_from(q_net)
    replay = deque(maxlen=15000)

    ep_catches = []
    steps = 0
    for ep in range(1, num_episodes + 1):
        s, info = env.reset(seed=seed * 10000 + ep)
        done = False
        eps = max(0.04, 0.70 * (1.0 - ep / (num_episodes * 0.75)))
        while not done:
            a = int(rng.integers(0, 3)) if rng.random() < eps else int(np.argmax(q_net.predict(s)))
            ns, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated
            replay.append((s, a, r, ns, 1.0 if terminated else 0.0))
            s = ns
            steps += 1
            if len(replay) >= 128 and steps % 2 == 0:
                idx = rng.integers(0, len(replay), size=64)
                bs = np.array([replay[i][0] for i in idx], dtype=np.float32)
                ba = np.array([replay[i][1] for i in idx], dtype=np.int64)
                br = np.array([replay[i][2] for i in idx], dtype=np.float32)
                bns = np.array([replay[i][3] for i in idx], dtype=np.float32)
                bd = np.array([replay[i][4] for i in idx], dtype=np.float32)
                nq, _ = target_net.forward(bns)
                oq, _ = q_net.forward(bns)
                best_a = np.argmax(oq, axis=1)
                targets = br + 0.99 * nq[np.arange(64), best_a] * (1.0 - bd)
                q_net.train_step(bs, ba, targets)
            if steps % 200 == 0:
                target_net.copy_from(q_net)
        ep_catches.append(info["score"])

    base_env.close()
    return q_net, ep_catches


def train_ppo_agent(num_episodes=TRAIN_EPISODES, seed=BASE_SEED):
    rng = np.random.default_rng(seed)
    base_env = BallCatchEnv(render_mode=None)
    env = RewardShapedBallCatchWrapper(base_env, shaping_coef=SHAPING_COEF)
    actor = ActorNet(seed=seed)
    critic = CriticNet(seed=seed + 100)

    ep_catches = []
    buf_s, buf_a, buf_oldp, buf_r, buf_term, buf_last_v = [], [], [], [], [], []
    gamma, gae_lambda, clip_eps = 0.99, 0.95, 0.2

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
        ep_catches.append(info["score"])

        if len(buf_s) >= 1024 or ep == num_episodes:
            sa = np.array(buf_s, dtype=np.float32)
            aa = np.array(buf_a, dtype=np.int64)
            opa = np.array(buf_oldp, dtype=np.float32)
            ra = np.array(buf_r, dtype=np.float32)
            ta = np.array(buf_term, dtype=np.float32)
            n = len(sa)
            vals, _ = critic.forward(sa)
            end_map = dict(buf_last_v)
            adv = np.zeros(n, dtype=np.float32)
            gae = 0.0
            for t in reversed(range(n)):
                if t in end_map:
                    delta = ra[t] + gamma * end_map[t] * (1.0 - ta[t]) - vals[t]
                    gae = delta
                else:
                    delta = ra[t] + gamma * vals[t + 1] - vals[t]
                    gae = delta + gamma * gae_lambda * gae
                adv[t] = gae
            ret = adv + vals
            adv_n = (adv - np.mean(adv)) / (np.std(adv) + 1e-8)

            for _ in range(5):
                perm = rng.permutation(n)
                for st in range(0, n, 256):
                    idx = perm[st : st + 256]
                    bs, ba, boldp, badv, bret = sa[idx], aa[idx], opa[idx], adv_n[idx], ret[idx]
                    m = len(idx)
                    probs, cache = actor.forward(bs)
                    ratio = probs[np.arange(m), ba] / (boldp + 1e-8)
                    unclipped = ratio * badv
                    clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv
                    weight = (unclipped <= clipped).astype(np.float32) * ratio * badv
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

    base_env.close()
    return actor, ep_catches


def analyze_policy(policy_fn, num_episodes=TEST_EPISODES, seed=42):
    """100 エピソードのテスト評価に加え、行動選択比率と壁反射ボールのキャッチ率を計測する。"""
    env = BallCatchEnv(render_mode=None)
    catches, rewards = [], []
    clears = 0
    action_counts = np.zeros(3, dtype=np.int64)
    bounced_total = 0
    bounced_caught = 0

    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed + ep)
        done = False
        tot_r = 0.0
        prev_vx_sign = np.sign(float(obs[3]))
        ball_bounced = False

        while not done:
            a = int(policy_fn(obs))
            action_counts[a] += 1
            obs, r, terminated, truncated, info = env.step(a)
            tot_r += r
            done = terminated or truncated

            cur_vx_sign = np.sign(float(obs[3]))
            if info.get("event") in ("CATCH", "MISS"):
                if ball_bounced:
                    bounced_total += 1
                    if info["event"] == "CATCH":
                        bounced_caught += 1
                ball_bounced = False
                prev_vx_sign = cur_vx_sign
            elif cur_vx_sign != prev_vx_sign and cur_vx_sign != 0:
                ball_bounced = True
                prev_vx_sign = cur_vx_sign

        catches.append(info["score"])
        rewards.append(tot_r)
        if info["status"] == "CLEAR":
            clears += 1

    env.close()
    act_ratios = action_counts / max(1, int(action_counts.sum())) * 100.0
    bounce_rate = (bounced_caught / max(1, bounced_total)) * 100.0
    return {
        "mean_catch": float(np.mean(catches)),
        "std_catch": float(np.std(catches)),
        "mean_reward": float(np.mean(rewards)),
        "clear_rate": clears / num_episodes * 100.0,
        "act_ratios": act_ratios,
        "bounce_catch_rate": bounce_rate,
    }


def save_analysis_figure(dqn_curve, ppo_curve, stats_dict, save_path="ball_catch_eval_result.png", show_window=True):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=120)

    # 左パネル：各エピソードのばらつきと10回移動平均（観点①）
    eps = np.arange(1, len(ppo_curve) + 1)
    win = 10
    ppo_ma = np.convolve(ppo_curve, np.ones(win) / win, mode="valid")
    dqn_ma = np.convolve(dqn_curve, np.ones(win) / win, mode="valid")

    axes[0].plot(eps, ppo_curve, color="#93c5fd", alpha=0.45, linewidth=1.2, label="PPO 各回の生スコア（ばらつき）")
    axes[0].plot(np.arange(win, len(ppo_curve) + 1), ppo_ma, color="#2563eb", linewidth=2.6, label="④ PPO（10回移動平均）")
    axes[0].plot(np.arange(win, len(dqn_curve) + 1), dqn_ma, color="#ea580c", linewidth=2.3, label="③ DQN（10回移動平均）")
    axes[0].axhline(10.0, color="#047857", linestyle="--", linewidth=1.4, label="クリア基準（10個満点）")
    axes[0].set_title("観点①：学習曲線とばらつきの推移", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("訓練エピソード数")
    axes[0].set_ylabel("キャッチ数（上限 10 個）")
    axes[0].set_ylim(-0.3, 10.8)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="lower right", fontsize=9)

    # 右パネル：4つのプレーヤーの定量比較棒グラフ（観点②）
    names = ["① ランダム", "② 直前反応\nルール", "③ DQN\n(価値ベース)", "④ PPO\n(方策ベース)"]
    keys = ["random", "rule", "dqn", "ppo"]
    means = [stats_dict[k]["mean_catch"] for k in keys]
    stds = [stats_dict[k]["std_catch"] for k in keys]
    colors = ["#dc2626", "#64748b", "#ea580c", "#2563eb"]

    bars = axes[1].bar(names, means, yerr=stds, capsize=5, color=colors, alpha=0.88, width=0.55)
    axes[1].axhline(10.0, color="#047857", linestyle="--", linewidth=1.4)
    axes[1].set_title("観点②：100回テストでの平均キャッチ数（±標準偏差）", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("平均キャッチ数（10個満点）")
    axes[1].set_ylim(0, 12.8)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.5)

    for bar, k in zip(bars, keys):
        clr = stats_dict[k]["clear_rate"]
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2.0,
            min(11.4, h + stats_dict[k]["std_catch"] + 0.30),
            f"{h:.2f}個\n(クリア{clr:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\n分析グラフを保存しました: {save_path}")
    if show_window:
        plt.show()
    plt.close(fig)


def main():
    no_gui = "--no-gui" in sys.argv
    random.seed(BASE_SEED)
    np.random.seed(BASE_SEED)

    print("=" * 76)
    print("  ミニプロジェクト(4) 分析例：斜めボールキャッチ AI の多角的評価と戦略考察")
    print("=" * 76)

    t0 = time.time()
    print(f"[1/2] ③ DQN エージェントを訓練中 ({TRAIN_EPISODES} エピソード)...")
    q_net, dqn_curve = train_dqn_agent()
    print(f"[2/2] ④ Actor-Critic (PPO) エージェントを訓練中 ({TRAIN_EPISODES} エピソード)...")
    actor_ppo, ppo_curve = train_ppo_agent()
    print(f"  -> 訓練完了 ({time.time() - t0:.2f} 秒)")

    rng_rand = np.random.default_rng(42)
    rng_ppo = np.random.default_rng(42)
    stats = {
        "random": analyze_policy(lambda obs: int(rng_rand.integers(0, 3))),
        "rule": analyze_policy(simple_rule_action),
        "dqn": analyze_policy(lambda obs: int(np.argmax(q_net.predict(obs)))),
        "ppo": analyze_policy(lambda obs: actor_ppo.sample_action(obs, rng_ppo)[0]),
    }

    print("\n" + "=" * 76)
    print(f"  【観点②：ベースラインとの定量比較】 ({TEST_EPISODES} エピソード・元のゲームルール)")
    print("=" * 76)
    print(f"{'プレーヤー（方策）':<26} {'平均キャッチ数 (±標準偏差)':>22} {'クリア率':>10} {'壁反射球の成功率':>15}")
    print("-" * 76)
    labels = [
        ("random", "① ランダム方策 (未学習)"),
        ("rule", "② 直前反応ルール (y>0.65)"),
        ("dqn", "③ DQN (価値ベース・80回)"),
        ("ppo", "④ PPO (方策ベース・80回)"),
    ]
    for k, title in labels:
        st = stats[k]
        c_str = f"{st['mean_catch']:5.2f} ± {st['std_catch']:4.2f} / 10 個"
        print(f"{title:<24} {c_str:>24} {st['clear_rate']:9.1f}% {st['bounce_catch_rate']:14.1f}%")
    print("-" * 76)

    print("\n  【観点③：行動選択比率の比較（左移動 / 静止 / 右移動）】")
    for k, title in labels:
        ar = stats[k]["act_ratios"]
        print(f"    {title:<24}: 左 {ar[0]:5.1f}%  |  静止 {ar[1]:5.1f}%  |  右 {ar[2]:5.1f}%")

    save_analysis_figure(dqn_curve, ppo_curve, stats, show_window=not no_gui)


if __name__ == "__main__":
    main()
