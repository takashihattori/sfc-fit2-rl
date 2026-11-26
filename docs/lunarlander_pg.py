"""lunarlander_pg.py

Gymnasium の月面着陸環境 "LunarLander-v3"（Box2D 未導入環境では内蔵の互換物理環境へ自動切替）に
おいて、以下の3つの手法の学習プロセスと安定性を比較する実験プログラム
（追加の深層学習ライブラリ不要・NumPy のみで動作）：

  ① ランダム方策（学習なし）：4つの行動を毎回25%ずつの確率でデタラメに選ぶ
  ② 純粋な方策勾配法（REINFORCE）：Critic（価値ネット）を使わず、1エピソード終了後の
     収益 G_t だけで Actor（方策ネット）の行動選択確率を更新する
  ③ Actor-Critic / PPO：Actor（方策ネット）と Critic（価値ネット）を組み合わせ、
     1ステップごとの採点（アドバンテージ）と急激な確率変化を防ぐクリッピング（PPO）で学習する

学習完了後、テスト評価（100エピソードの平均総報酬・着陸成功率・200点クリア率）を表示し、
学習曲線の比較グラフ 'lunarlander_pg_result.png' を保存・画面表示します。
さらに Pygame ウィンドウを開き、学習済み PPO エージェントがリアルタイムに行動確率 π(a|s) を
変化させながら月面に着陸する様子を実演します。
"""

import math
import os
import random
import sys
import time
import gymnasium as gym
from gymnasium import spaces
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
TOTAL_EPISODES = 600            # 各手法の学習エピソード数
EVAL_INTERVAL = 25              # グラフ描画用の平均総報酬の集計間隔
TEST_EPISODES = 100             # 学習後のテスト評価エピソード数
BASE_SEED = 7                   # 乱数シード（再現性確保用）

# ③ Actor-Critic / PPO の設定（練習問題で True / False や数値を変更して試せます）
USE_PPO_CLIP = True             # PPO のクリッピング（急激な方策変化を防ぐブレーキ）を使うか
PPO_CLIP_EPS = 0.2              # 1回の更新で許容する確率比の変化幅（標準: 0.2）
GAMMA = 0.99                    # 割引率 γ（将来の着陸報酬をどれだけ重視するか）
ACTOR_LR = 0.0012               # Actor（方策ネットワーク）の学習率
CRITIC_LR = 0.0025              # Critic（価値ネットワーク）の学習率
HIDDEN_SIZE = 64                # ニューラルネットワークの中間層のニューロン数


# =====================================================================
# 1. 月面着陸環境の構築（公式 LunarLander-v3 優先 ＋ Box2D 未導入時の自動互換環境）
# =====================================================================
VIEWPORT_W = 600
VIEWPORT_H = 400
SCALE = 30.0
FPS = 50
MAIN_ENGINE_POWER = 13.0
SIDE_ENGINE_POWER = 0.6
INITIAL_RANDOM = 1000.0
LANDER_POLY = [(-14, +17), (-17, 0), (-17, -10), (+17, -10), (+17, 0), (+14, +17)]
LEG_AWAY = 20.0
LEG_DOWN = 18.0
SIDE_ENGINE_HEIGHT = 14.0
SIDE_ENGINE_AWAY = 12.0
MAIN_ENGINE_Y_LOCATION = 4.0

ACTION_LABELS = ["0: 何もしない", "1: 左エンジン", "2: メイン噴射", "3: 右エンジン"]


def load_japanese_pygame_font(pygame_mod, size: int):
    """Pygame ウィンドウ用の日本語フォントを読み込む。"""
    candidates = [
        "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
        "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "C:\\Windows\\Fonts\\meiryo.ttc",
        "C:\\Windows\\Fonts\\YuGothM.ttc",
        "C:\\Windows\\Fonts\\msgothic.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return pygame_mod.font.Font(path, size)
            except Exception:
                continue
    return pygame_mod.font.Font(None, size)


class FallbackLunarLanderEnv(gym.Env):
    """Box2D 未導入の PC でも追加インストール不要で動作する LunarLander-v3 互換物理環境。

    状態空間 (8次元連続値)・行動空間 (Discrete(4))・報酬設計（誘導報酬・燃料コスト・
    着陸 +100 / 墜落 -100）を公式の LunarLander-v3 と同一の仕様で実装しています。
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

    def __init__(self, render_mode=None, gravity=-10.0, max_episode_steps=1000):
        super().__init__()
        self.render_mode = render_mode
        self.gravity = gravity
        self.max_episode_steps = max_episode_steps
        self.continuous = False

        low = np.array([-2.5, -2.5, -10.0, -10.0, -2 * math.pi, -10.0, 0.0, 0.0], dtype=np.float32)
        high = np.array([2.5, 2.5, 10.0, 10.0, 2 * math.pi, 10.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = spaces.Box(low, high, dtype=np.float32)
        self.action_space = spaces.Discrete(4)

        self.mass = 5.2
        self.inertia = 0.85
        self.W = VIEWPORT_W / SCALE
        self.H = VIEWPORT_H / SCALE
        self.helipad_y = self.H / 4.0

        self.screen = None
        self.clock = None
        self.particles = []

    def _terrain_y(self, x: float) -> float:
        if x <= 0.0:
            return self.smooth_y[0]
        if x >= self.W:
            return self.smooth_y[-1]
        idx = int(x / self.chunk_dx)
        if idx >= len(self.chunk_x) - 1:
            return self.smooth_y[-1]
        t = (x - self.chunk_x[idx]) / self.chunk_dx
        return self.smooth_y[idx] * (1.0 - t) + self.smooth_y[idx + 1] * t

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.game_over = False
        self.prev_shaping = None
        self.rest_counter = 0
        self.particles = []

        chunks = 11
        height = self.np_random.uniform(0.0, self.H / 2.0, size=(chunks + 1,))
        self.chunk_x = [self.W / (chunks - 1) * i for i in range(chunks)]
        self.chunk_dx = self.W / (chunks - 1)
        self.helipad_x1 = self.chunk_x[chunks // 2 - 1]
        self.helipad_x2 = self.chunk_x[chunks // 2 + 1]
        for k in range(chunks // 2 - 2, chunks // 2 + 3):
            height[k] = self.helipad_y
        self.smooth_y = [
            0.33 * (height[i - 1] + height[i] + height[i + 1]) for i in range(chunks)
        ]

        self.x = self.W / 2.0
        self.y = self.H
        self.angle = 0.0
        fx = float(self.np_random.uniform(-INITIAL_RANDOM, INITIAL_RANDOM))
        fy = float(self.np_random.uniform(-INITIAL_RANDOM, INITIAL_RANDOM))
        dt = 1.0 / FPS
        self.vx = (fx / self.mass) * dt
        self.vy = (fy / self.mass) * dt
        self.omega = 0.0
        self.leg_contact = [False, False]
        self.last_action = 0

        obs, _, _, _, _ = self._step_physics(0, is_reset=True)
        if self.render_mode == "human":
            self.render()
        return obs, {}

    def step(self, action):
        action = int(action)
        assert self.action_space.contains(action), f"Invalid action: {action}"
        self.step_count += 1
        obs, reward, terminated, truncated, info = self._step_physics(action, is_reset=False)
        if self.render_mode == "human":
            self.render()
        return obs, reward, terminated, truncated, info

    def _step_physics(self, action: int, is_reset: bool = False):
        dt = 1.0 / FPS
        self.last_action = action
        sin_a = math.sin(self.angle)
        cos_a = math.cos(self.angle)
        tip_x, tip_y = sin_a, cos_a
        side_x, side_y = -cos_a, sin_a

        disp0 = float(self.np_random.uniform(-1.0, 1.0)) / SCALE
        disp1 = float(self.np_random.uniform(-1.0, 1.0)) / SCALE

        m_power = 0.0
        s_power = 0.0

        if action == 2:
            m_power = 1.0
            ox = tip_x * (MAIN_ENGINE_Y_LOCATION / SCALE + 2.0 * disp0) + side_x * disp1
            oy = -tip_y * (MAIN_ENGINE_Y_LOCATION / SCALE + 2.0 * disp0) - side_y * disp1
            ix = -ox * MAIN_ENGINE_POWER * m_power
            iy = -oy * MAIN_ENGINE_POWER * m_power
            self.vx += ix / self.mass
            self.vy += iy / self.mass
            self.omega += (ox * iy - oy * ix) / self.inertia
            if self.render_mode is not None:
                self.particles.append([self.x + ox, self.y + oy, ox * 9.0, oy * 9.0, 1.0, 3.5])

        elif action in (1, 3):
            direction = action - 2  # -1: 左エンジン, +1: 右エンジン
            s_power = 1.0
            ox = tip_x * disp0 + side_x * (3.0 * disp1 + direction * SIDE_ENGINE_AWAY / SCALE)
            oy = -tip_y * disp0 - side_y * (3.0 * disp1 + direction * SIDE_ENGINE_AWAY / SCALE)
            rx = ox - tip_x * (17.0 / SCALE)
            ry = oy + tip_y * (SIDE_ENGINE_HEIGHT / SCALE)
            ix = -ox * SIDE_ENGINE_POWER * s_power
            iy = -oy * SIDE_ENGINE_POWER * s_power
            self.vx += ix / self.mass
            self.vy += iy / self.mass
            self.omega += (rx * iy - ry * ix) / self.inertia
            if self.render_mode is not None:
                self.particles.append([self.x + rx, self.y + ry, ox * 6.0, oy * 6.0, 0.85, 2.4])

        # 重力と位置・角度の更新
        self.vy += self.gravity * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.angle += self.omega * dt

        # 脚の接地と反力・摩擦計算（左右対称の反復インパルス法）
        sin_a = math.sin(self.angle)
        cos_a = math.cos(self.angle)
        leg_local = [
            (-LEG_AWAY / SCALE, -LEG_DOWN / SCALE),
            (LEG_AWAY / SCALE, -LEG_DOWN / SCALE),
        ]
        self.leg_contact = [False, False]

        for i, (lx, ly) in enumerate(leg_local):
            wx = self.x + lx * cos_a - ly * sin_a
            wy = self.y + lx * sin_a + ly * cos_a
            gy = self._terrain_y(wx)
            if wy <= gy + 0.02:
                self.leg_contact[i] = True
                rx = wx - self.x
                ry = wy - self.y
                vpx = self.vx - self.omega * ry
                vpy = self.vy + self.omega * rx
                if vpy < -4.5 or abs(vpx) > 4.0:
                    self.game_over = True

        for it in range(4):
            sin_a = math.sin(self.angle)
            cos_a = math.cos(self.angle)
            order = (0, 1) if it % 2 == 0 else (1, 0)
            for i in order:
                lx, ly = leg_local[i]
                wx = self.x + lx * cos_a - ly * sin_a
                wy = self.y + lx * sin_a + ly * cos_a
                gy = self._terrain_y(wx)
                if wy <= gy + 0.02:
                    self.leg_contact[i] = True
                    rx = wx - self.x
                    ry = wy - self.y
                    vpx = self.vx - self.omega * ry
                    vpy = self.vy + self.omega * rx
                    eff_inv_mass_n = (1.0 / self.mass) + (rx * rx) / self.inertia
                    if vpy < 0.0:
                        jn = (-vpy) / eff_inv_mass_n
                        self.vy += jn / self.mass
                        self.omega += (rx * jn) / self.inertia
                    else:
                        jn = 0.0

                    eff_inv_mass_t = (1.0 / self.mass) + (ry * ry) / self.inertia
                    jt = (-vpx * 0.7) / eff_inv_mass_t
                    max_jt = 0.6 * (jn + 0.5 * self.mass * abs(self.gravity) * dt)
                    jt = max(-max_jt, min(max_jt, jt))
                    self.vx += jt / self.mass
                    self.omega += (-ry * jt) / self.inertia

                    pen = gy - wy
                    if pen > 0.0:
                        self.y += pen * 0.45
                        self.angle += rx * pen * 0.25

        if self.leg_contact[0] and self.leg_contact[1]:
            self.vx *= 0.82
            self.vy *= 0.82
            self.omega *= 0.75
            if abs(self.vx) < 0.05 and abs(self.vy) < 0.05 and abs(self.omega) < 0.08:
                self.vx = 0.0
                self.vy = 0.0
                self.omega = 0.0

        # 船体本体が地面に接触したら墜落
        sin_a = math.sin(self.angle)
        cos_a = math.cos(self.angle)
        for px, py in LANDER_POLY:
            ux, uy = px / SCALE, py / SCALE
            wx = self.x + ux * cos_a - uy * sin_a
            wy = self.y + ux * sin_a + uy * cos_a
            if wy <= self._terrain_y(wx):
                self.game_over = True
                break

        # 静止（着陸完了）判定
        if (
            self.leg_contact[0]
            and self.leg_contact[1]
            and not self.game_over
            and abs(self.vx) < 0.06
            and abs(self.vy) < 0.06
            and abs(self.omega) < 0.08
            and action == 0
        ):
            self.rest_counter += 1
        else:
            self.rest_counter = 0

        state = np.array(
            [
                np.clip((self.x - self.W / 2.0) / (self.W / 2.0), -2.5, 2.5),
                np.clip((self.y - (self.helipad_y + LEG_DOWN / SCALE)) / (self.H / 2.0), -2.5, 2.5),
                np.clip(self.vx * (self.W / 2.0) / FPS, -10.0, 10.0),
                np.clip(self.vy * (self.H / 2.0) / FPS, -10.0, 10.0),
                np.clip(self.angle, -2 * math.pi, 2 * math.pi),
                np.clip(20.0 * self.omega / FPS, -10.0, 10.0),
                1.0 if self.leg_contact[0] else 0.0,
                1.0 if self.leg_contact[1] else 0.0,
            ],
            dtype=np.float32,
        )

        reward = 0.0
        shaping = (
            -100.0 * math.sqrt(float(state[0] * state[0] + state[1] * state[1]))
            - 100.0 * math.sqrt(float(state[2] * state[2] + state[3] * state[3]))
            - 100.0 * abs(float(state[4]))
            + 10.0 * float(state[6])
            + 10.0 * float(state[7])
        )
        if self.prev_shaping is not None:
            reward = shaping - self.prev_shaping
        self.prev_shaping = shaping

        if not is_reset:
            reward -= m_power * 0.30
            reward -= s_power * 0.03

        terminated = False
        if self.game_over or abs(float(state[0])) >= 1.0 or float(state[1]) > 2.2:
            terminated = True
            reward = -100.0
        elif self.rest_counter >= 8:
            terminated = True
            reward = 100.0

        truncated = (not terminated) and (self.step_count >= self.max_episode_steps)
        return state, float(reward), terminated, truncated, {}

    def render(self):
        if self.render_mode is None:
            return None
        import pygame

        if self.render_mode == "human" and self.screen is None:
            pygame.display.init()
            self.screen = pygame.display.set_mode((VIEWPORT_W, VIEWPORT_H))
        if self.clock is None:
            self.clock = pygame.time.Clock()

        surf = pygame.Surface((VIEWPORT_W, VIEWPORT_H))
        # 宇宙空間（黒）の背景と月面（白）のポリゴン描画（公式 LunarLander と同じ配色）
        surf.fill((0, 0, 0))
        terrain_pts = [(0, VIEWPORT_H)]
        for cx, cy in zip(self.chunk_x, self.smooth_y):
            terrain_pts.append((int(cx * SCALE), int(VIEWPORT_H - cy * SCALE)))
        terrain_pts.append((VIEWPORT_W, VIEWPORT_H))
        pygame.draw.polygon(surf, (245, 245, 248), terrain_pts)

        # 着陸パッドの2本の黄色い旗
        pad_y_scr = int(VIEWPORT_H - self.helipad_y * SCALE)
        pygame.draw.line(
            surf,
            (99, 102, 241),
            (int(self.helipad_x1 * SCALE), pad_y_scr),
            (int(self.helipad_x2 * SCALE), pad_y_scr),
            3,
        )
        for fx in (self.helipad_x1, self.helipad_x2):
            sx = int(fx * SCALE)
            pygame.draw.line(surf, (255, 255, 255), (sx, pad_y_scr), (sx, pad_y_scr - 50), 2)
            pygame.draw.polygon(
                surf,
                (234, 179, 8),
                [(sx, pad_y_scr - 50), (sx, pad_y_scr - 38), (sx + 24, pad_y_scr - 44)],
            )

        # 噴射パーティクルの更新と描画
        dt = 1.0 / FPS
        next_particles = []
        for p in self.particles:
            p[0] += p[2] * dt
            p[1] += p[3] * dt
            p[4] -= 0.14
            if p[4] > 0.0:
                next_particles.append(p)
                t = max(0.0, min(1.0, p[4]))
                color = (int(255 * min(1.0, 0.35 + t)), int(190 * t), int(60 * t))
                px_s = int(p[0] * SCALE)
                py_s = int(VIEWPORT_H - p[1] * SCALE)
                pygame.draw.circle(surf, color, (px_s, py_s), max(2, int(p[5] * t + 1)))
        self.particles = next_particles

        # 着陸船の脚と本体の描画
        sin_a = math.sin(self.angle)
        cos_a = math.cos(self.angle)

        def to_scr(ux, uy):
            wx = self.x + ux * cos_a - uy * sin_a
            wy = self.y + ux * sin_a + uy * cos_a
            return (int(wx * SCALE), int(VIEWPORT_H - wy * SCALE))

        for idx, sgn in enumerate((-1.0, 1.0)):
            leg_col = (34, 197, 94) if self.leg_contact[idx] else (128, 102, 230)
            p_hip = to_scr(sgn * 11.0 / SCALE, -7.0 / SCALE)
            p_foot = to_scr(sgn * LEG_AWAY / SCALE, -LEG_DOWN / SCALE)
            p_toe = to_scr(sgn * (LEG_AWAY + 5.0) / SCALE, -LEG_DOWN / SCALE)
            pygame.draw.line(surf, leg_col, p_hip, p_foot, 4)
            pygame.draw.line(surf, leg_col, p_foot, p_toe, 4)

        body_pts = [to_scr(px / SCALE, py / SCALE) for px, py in LANDER_POLY]
        pygame.draw.polygon(surf, (128, 102, 230), body_pts)
        pygame.draw.polygon(surf, (77, 77, 128), body_pts, 2)

        if self.render_mode == "human":
            self.screen.blit(surf, (0, 0))
            pygame.event.pump()
            self.clock.tick(FPS)
            pygame.display.flip()
            return None
        return np.transpose(np.array(pygame.surfarray.pixels3d(surf)), axes=(1, 0, 2))

    def close(self):
        if self.screen is not None:
            import pygame

            pygame.display.quit()
            pygame.quit()
            self.screen = None


def make_lunar_lander_env(render_mode=None, verbose=False):
    """Box2D が導入済みなら公式 LunarLander-v3 を、未導入なら互換環境を返す。"""
    try:
        env = gym.make("LunarLander-v3", render_mode=render_mode)
        if verbose:
            print("  使用環境: Gymnasium 公式 'LunarLander-v3' (Box2D)")
        return env, "LunarLander-v3 (Box2D)"
    except Exception:
        env = FallbackLunarLanderEnv(render_mode=render_mode)
        if verbose:
            print("  使用環境: 内蔵 LunarLander-v3 互換物理環境（Box2D 未導入のため自動切替）")
        return env, "LunarLander-v3 (内蔵互換環境)"


# =====================================================================
# 2. NumPy 製 方策ネットワーク（Actor）と価値ネットワーク（Critic）
# =====================================================================
def softmax(logits: np.ndarray) -> np.ndarray:
    """出力スコア（ロジット）を合計 1.0（100%）の行動選択確率に変換する"""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


class PolicyNetwork:
    """Actor（俳優）：状態 s (8次元) から各行動を選ぶ確率 π(a|s) (4次元) を直接出力する"""

    def __init__(self, state_dim=8, hidden_dim=HIDDEN_SIZE, action_dim=4, lr=ACTOR_LR, seed=BASE_SEED):
        rng = np.random.default_rng(seed)
        self.lr = lr
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / state_dim), (state_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(hidden_dim, dtype=np.float32)
        # 初期状態では4つの行動確率がほぼ均等（約25%ずつ）になるよう小さい重みで初期化する
        self.W3 = rng.normal(0.0, 0.01, (hidden_dim, action_dim)).astype(np.float32)
        self.b3 = np.zeros(action_dim, dtype=np.float32)

        self.params = ["W1", "b1", "W2", "b2", "W3", "b3"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def forward(self, states: np.ndarray):
        h1 = np.tanh(states @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        logits = h2 @ self.W3 + self.b3
        probs = softmax(logits)
        return probs, (states, h1, h2)

    def get_probs(self, state: np.ndarray) -> np.ndarray:
        probs, _ = self.forward(state[np.newaxis, :])
        return probs[0]

    def sample_action(self, state: np.ndarray, rng: np.random.Generator):
        """出力された確率分布 π(a|s) に従って行動を1つサンプリングする"""
        probs = self.get_probs(state)
        action = int(rng.choice(len(probs), p=probs))
        return action, float(probs[action]), probs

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
        total_norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        if total_norm > max_grad_norm:
            scale = max_grad_norm / (total_norm + 1e-8)
            for k in grads:
                grads[k] *= scale

        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        corr1 = 1.0 - beta1 ** self.t
        corr2 = 1.0 - beta2 ** self.t
        for k in self.params:
            g = grads[k]
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
            m_hat = self.m[k] / corr1
            v_hat = self.v[k] / corr2
            setattr(self, k, getattr(self, k) - self.lr * m_hat / (np.sqrt(v_hat) + eps))


class ValueNetwork:
    """Critic（批評家）：状態 s (8次元) から状態価値 V(s) を予測して行動を採点する"""

    def __init__(self, state_dim=8, hidden_dim=HIDDEN_SIZE, lr=CRITIC_LR, seed=BASE_SEED + 100):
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
        values = (h2 @ self.W3 + self.b3)[:, 0]
        return values, (states, h1, h2)

    def predict(self, state: np.ndarray) -> float:
        vals, _ = self.forward(state[np.newaxis, :])
        return float(vals[0])

    def update(self, states: np.ndarray, targets: np.ndarray, max_grad_norm=0.5):
        values, (states, h1, h2) = self.forward(states)
        n = len(states)
        diff = values - targets
        dval = (2.0 / n) * np.clip(diff, -50.0, 50.0)[:, np.newaxis].astype(np.float32)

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
        total_norm = np.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        if total_norm > max_grad_norm:
            scale = max_grad_norm / (total_norm + 1e-8)
            for k in grads:
                grads[k] *= scale

        self.t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        corr1 = 1.0 - beta1 ** self.t
        corr2 = 1.0 - beta2 ** self.t
        for k in self.params:
            g = grads[k]
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
            m_hat = self.m[k] / corr1
            v_hat = self.v[k] / corr2
            setattr(self, k, getattr(self, k) - self.lr * m_hat / (np.sqrt(v_hat) + eps))


# =====================================================================
# 3. 各手法の実行関数（① ランダム / ② REINFORCE / ③ Actor-Critic・PPO）
# =====================================================================
def run_random_policy(env, num_episodes=TOTAL_EPISODES, eval_interval=EVAL_INTERVAL, base_seed=BASE_SEED):
    """① ランダム方策（学習なし）"""
    rng = np.random.default_rng(base_seed)
    eval_episodes, eval_rewards, recent = [], [], []

    print(f"\n[1/3] ① ランダム方策（学習なし）を実行中 ({num_episodes:,} エピソード)...")
    t0 = time.time()
    for ep in range(1, num_episodes + 1):
        _, _ = env.reset(seed=base_seed * 10000 + ep)
        done = False
        ep_r = 0.0
        while not done:
            action = int(rng.integers(0, 4))
            _, r, terminated, truncated, _ = env.step(action)
            ep_r += r
            done = terminated or truncated
        recent.append(ep_r)
        if ep % eval_interval == 0:
            eval_episodes.append(ep)
            eval_rewards.append(float(np.mean(recent)))
            recent = []
    print(f"  -> ランダム方策 完了 ({time.time() - t0:.2f} 秒)")
    return eval_episodes, eval_rewards


def train_reinforce(env, num_episodes=TOTAL_EPISODES, eval_interval=EVAL_INTERVAL, base_seed=BASE_SEED):
    """② 純粋な方策勾配法（REINFORCE：Critic なし、エピソード終了後の収益 G_t のみで更新）"""
    rng = np.random.default_rng(base_seed)
    actor = PolicyNetwork(lr=0.0008, seed=base_seed)
    eval_episodes, eval_rewards, recent = [], [], []

    print(f"\n[2/3] ② 純粋な方策勾配法（REINFORCE）で学習中 ({num_episodes:,} エピソード)...")
    t0 = time.time()
    for ep in range(1, num_episodes + 1):
        s, _ = env.reset(seed=base_seed * 10000 + ep)
        states, actions, rewards = [], [], []
        done = False
        while not done:
            a, _, _ = actor.sample_action(s, rng)
            ns, r, terminated, truncated, _ = env.step(a)
            states.append(s)
            actions.append(a)
            rewards.append(r)
            s = ns
            done = terminated or truncated

        recent.append(sum(rewards))

        # エピソード終了後にモンテカルロ収益 G_t を逆順で計算
        returns = np.zeros(len(rewards), dtype=np.float32)
        G = 0.0
        for t in reversed(range(len(rewards))):
            G = rewards[t] + GAMMA * G
            returns[t] = G

        scaled_returns = returns / 100.0
        states_arr = np.array(states, dtype=np.float32)
        actions_arr = np.array(actions, dtype=np.int64)
        probs, cache = actor.forward(states_arr)
        n = len(states_arr)

        # 良い収益だった行動の確率を上げ、悪い収益だった行動の確率を下げる
        dlogits = probs.copy()
        dlogits[np.arange(n), actions_arr] -= 1.0
        dlogits *= (scaled_returns[:, np.newaxis] / n)
        actor.apply_grads(dlogits.astype(np.float32), cache)

        if ep % eval_interval == 0:
            avg_r = float(np.mean(recent))
            eval_episodes.append(ep)
            eval_rewards.append(avg_r)
            recent = []
            if ep % 150 == 0:
                print(f"  REINFORCE : {ep:4d} / {num_episodes} 完了 (直近平均報酬: {avg_r:+6.1f} 点)")

    print(f"  -> REINFORCE の学習完了 ({time.time() - t0:.2f} 秒)")
    return actor, eval_episodes, eval_rewards


def train_ppo(
    env,
    num_episodes=TOTAL_EPISODES,
    eval_interval=EVAL_INTERVAL,
    use_ppo_clip=USE_PPO_CLIP,
    clip_eps=PPO_CLIP_EPS,
    gamma=GAMMA,
    base_seed=BASE_SEED,
):
    """③ Actor-Critic / PPO（Critic による1歩ごとの採点 ＋ 急激な確率変化を防ぐクリッピング）"""
    rng = np.random.default_rng(base_seed)
    # クリッピングを外した場合に同じ複数エポック更新を行うと確率が大きく動きすぎる現象も観察できる
    effective_lr = ACTOR_LR if use_ppo_clip else ACTOR_LR * 2.5
    actor = PolicyNetwork(lr=effective_lr, seed=base_seed)
    critic = ValueNetwork(lr=CRITIC_LR, seed=base_seed + 100)

    eval_episodes, eval_rewards, recent = [], [], []
    buf_s, buf_a, buf_oldp, buf_r, buf_term, buf_last_v = [], [], [], [], [], []
    rollout_target = 1024
    ppo_epochs = 6
    batch_size = 256
    gae_lambda = 0.95

    mode_str = f"PPO (クリップ ε={clip_eps})" if use_ppo_clip else "Actor-Critic (クリップなし)"
    print(f"\n[3/3] ③ {mode_str} で学習中 ({num_episodes:,} エピソード)...")
    t0 = time.time()

    for ep in range(1, num_episodes + 1):
        s, _ = env.reset(seed=base_seed * 10000 + ep)
        done = False
        ep_r = 0.0
        while not done:
            a, prob_a, _ = actor.sample_action(s, rng)
            ns, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            ep_r += r

            buf_s.append(s)
            buf_a.append(a)
            buf_oldp.append(prob_a)
            buf_r.append(r / 100.0)
            buf_term.append(1.0 if terminated else 0.0)
            if done:
                last_v = 0.0 if terminated else critic.predict(ns)
                buf_last_v.append((len(buf_s) - 1, last_v))
            s = ns

        recent.append(ep_r)

        if len(buf_s) >= rollout_target or ep == num_episodes:
            states_arr = np.array(buf_s, dtype=np.float32)
            actions_arr = np.array(buf_a, dtype=np.int64)
            old_probs_arr = np.array(buf_oldp, dtype=np.float32)
            rewards_arr = np.array(buf_r, dtype=np.float32)
            term_arr = np.array(buf_term, dtype=np.float32)
            n = len(states_arr)

            # Critic が各状態の価値 V(s) を予測し、1ステップごとのアドバンテージ（採点）を計算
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

            # 学習後半はエントロピー正則化を緩めて着陸時の静止精度を高める
            progress = ep / num_episodes
            ent_coef = 0.005 * max(0.2, 1.0 - 0.8 * progress)

            for _ in range(ppo_epochs):
                perm = rng.permutation(n)
                for start in range(0, n, batch_size):
                    idx = perm[start : start + batch_size]
                    bs = states_arr[idx]
                    ba = actions_arr[idx]
                    boldp = old_probs_arr[idx]
                    badv = adv_norm[idx]
                    bret = returns[idx]
                    m = len(idx)

                    probs, cache = actor.forward(bs)
                    pi_a = probs[np.arange(m), ba]
                    ratio = pi_a / (boldp + 1e-8)

                    if use_ppo_clip:
                        unclipped = ratio * badv
                        clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * badv
                        active = (unclipped <= clipped).astype(np.float32)
                        weight = active * ratio * badv
                    else:
                        # クリッピングなし：確率比が過大になると1回の更新で方策が壊れやすい
                        weight = np.clip(ratio, 0.0, 10.0) * badv

                    dlogits = probs.copy()
                    dlogits[np.arange(m), ba] -= 1.0
                    log_p = np.log(probs + 1e-8)
                    ent_each = -np.sum(probs * log_p, axis=1, keepdims=True)
                    d_neg_ent = probs * (log_p + ent_each)
                    dlogits = (dlogits * weight[:, np.newaxis] + ent_coef * d_neg_ent) / m
                    actor.apply_grads(dlogits.astype(np.float32), cache, max_grad_norm=0.5 if use_ppo_clip else 2.0)
                    critic.update(bs, bret)

            buf_s.clear()
            buf_a.clear()
            buf_oldp.clear()
            buf_r.clear()
            buf_term.clear()
            buf_last_v.clear()

        if ep % eval_interval == 0:
            avg_r = float(np.mean(recent))
            eval_episodes.append(ep)
            eval_rewards.append(avg_r)
            recent = []
            if ep % 150 == 0:
                print(f"  PPO       : {ep:4d} / {num_episodes} 完了 (直近平均報酬: {avg_r:+6.1f} 点)")

    print(f"  -> {mode_str} の学習完了 ({time.time() - t0:.2f} 秒)")
    return actor, critic, eval_episodes, eval_rewards


# =====================================================================
# 4. テスト評価・学習曲線グラフ描画・Pygame 実演デモ
# =====================================================================
def evaluate_agent(env, actor=None, num_episodes=TEST_EPISODES, deterministic=False, seed=88000):
    """指定されたエージェントでテスト評価を行い、(平均総報酬, 着陸成功率%, 200点クリア率%) を返す"""
    rng = np.random.default_rng(seed)
    rewards = []
    landed_count = 0
    clear_count = 0

    for ep in range(num_episodes):
        s, _ = env.reset(seed=seed + ep)
        done = False
        tot_r = 0.0
        last_r = 0.0
        terminated = False
        while not done:
            if actor is None:
                a = int(rng.integers(0, 4))
            elif deterministic:
                a = int(np.argmax(actor.get_probs(s)))
            else:
                a, _, _ = actor.sample_action(s, rng)
            s, r, terminated, truncated, _ = env.step(a)
            tot_r += r
            last_r = r
            done = terminated or truncated

        rewards.append(tot_r)
        # LunarLander-v3 は無事着陸して静止した最終ステップで +100 点が与えられる
        if terminated and last_r >= 80.0:
            landed_count += 1
        if tot_r >= 200.0:
            clear_count += 1

    return (
        float(np.mean(rewards)),
        landed_count / num_episodes * 100.0,
        clear_count / num_episodes * 100.0,
    )


def plot_comparison(episodes, rand_r, pg_r, ppo_r, save_path="lunarlander_pg_result.png", show_window=True):
    """3手法の学習曲線を比較するグラフを保存・表示する"""
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)

    ax.axhline(200, color="#047857", linestyle="--", linewidth=1.6, label="クリア基準（+200 点）")
    ax.axhline(0, color="#94a3b8", linestyle=":", linewidth=1.1)

    ax.plot(
        episodes,
        ppo_r,
        color="#2563eb",
        linewidth=2.8,
        label=f"③ Actor-Critic / PPO（USE_PPO_CLIP={USE_PPO_CLIP}, γ={GAMMA}）",
    )
    ax.plot(
        episodes,
        pg_r,
        color="#ea580c",
        linewidth=2.3,
        label="② 純粋な方策勾配法（REINFORCE：Critic なし）",
    )
    ax.plot(
        episodes,
        rand_r,
        color="#dc2626",
        linestyle="--",
        linewidth=2.0,
        label="① ランダム方策（学習なし）",
    )

    ax.set_title(
        "LunarLander-v3 における学習比較：ランダム vs REINFORCE vs Actor-Critic (PPO)",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("学習エピソード数", fontsize=12)
    ax.set_ylabel(f"直近 {EVAL_INTERVAL} エピソードの平均総報酬", fontsize=12)
    ax.set_ylim(-260, 310)
    ax.set_xlim(0, max(episodes) * 1.02)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"{int(x):,}"))
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.48), fontsize=10, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\n比較グラフを保存しました: {save_path}")
    if show_window:
        plt.show()
    plt.close(fig)


def run_visual_demo(actor, num_demo_episodes=3):
    """学習済み PPO エージェントの月面着陸とリアルタイム行動確率 π(a|s) を Pygame で実演する"""
    print("\n" + "=" * 72)
    print("  学習済み PPO エージェントによる月面着陸実演 (Pygame ウィンドウ)")
    print("  ※ 画面下部に Actor が出力している4行動の選択確率 π(a|s) をリアルタイム表示します")
    print("  ※ 途中で終了したい場合は ESC キーまたは閉じるボタンを押してください")
    print("=" * 72)
    try:
        import pygame

        demo_env, _ = make_lunar_lander_env(render_mode="rgb_array")
        pygame.init()
        panel_h = 118
        win_w, win_h = VIEWPORT_W, VIEWPORT_H + panel_h
        screen = pygame.display.set_mode((win_w, win_h))
        pygame.display.set_caption("LunarLander-v3 — 学習済み PPO エージェント実演（行動確率 π(a|s) 表示）")
        clock = pygame.time.Clock()
        font_md = load_japanese_pygame_font(pygame, 15)
        font_sm = load_japanese_pygame_font(pygame, 13)

        bar_colors = [(148, 163, 184), (249, 115, 22), (59, 130, 246), (168, 85, 247)]

        for ep in range(1, num_demo_episodes + 1):
            state, _ = demo_env.reset(seed=95000 + ep)
            done = False
            tot_r = 0.0
            steps = 0
            last_r = 0.0
            terminated = False

            while not done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        demo_env.close()
                        pygame.quit()
                        return

                probs = actor.get_probs(state)
                action = int(np.argmax(probs))
                state, r, terminated, truncated, _ = demo_env.step(action)
                tot_r += r
                last_r = r
                steps += 1
                done = terminated or truncated

                frame = demo_env.render()
                if frame is not None:
                    frame_surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
                    screen.blit(frame_surf, (0, 0))

                # 下部情報パネル（状態・報酬と Actor の行動選択確率バー）
                pygame.draw.rect(screen, (15, 23, 42), (0, VIEWPORT_H, win_w, panel_h))
                pygame.draw.line(screen, (71, 85, 105), (0, VIEWPORT_H), (win_w, VIEWPORT_H), 2)

                leg_str = f"左脚:{'接地' if state[6] > 0.5 else '空中'} / 右脚:{'接地' if state[7] > 0.5 else '空中'}"
                header = font_md.render(
                    f"実演 {ep}/{num_demo_episodes}  |  Step: {steps:3d}  |  累積報酬: {tot_r:+6.1f} 点  |  {leg_str}",
                    True,
                    (241, 245, 249),
                )
                screen.blit(header, (14, VIEWPORT_H + 8))

                for i in range(4):
                    col_x = 14 if i % 2 == 0 else 308
                    row_y = VIEWPORT_H + 40 + (i // 2) * 36
                    p_val = float(probs[i])
                    is_sel = i == action
                    lbl_col = (254, 240, 138) if is_sel else (203, 213, 225)
                    lbl = font_sm.render(f"{ACTION_LABELS[i]}: {p_val * 100:5.1f}%", True, lbl_col)
                    screen.blit(lbl, (col_x, row_y))

                    bar_x, bar_y, bar_w, bar_h = col_x + 150, row_y + 3, 125, 14
                    pygame.draw.rect(screen, (51, 65, 85), (bar_x, bar_y, bar_w, bar_h), border_radius=4)
                    fill_w = int(bar_w * p_val)
                    if fill_w > 0:
                        pygame.draw.rect(screen, bar_colors[i], (bar_x, bar_y, fill_w, bar_h), border_radius=4)
                    if is_sel:
                        pygame.draw.rect(screen, (250, 204, 21), (bar_x, bar_y, bar_w, bar_h), 1, border_radius=4)

                pygame.display.flip()
                clock.tick(FPS)

            outcome = "着陸成功！" if (terminated and last_r >= 80.0) else "終了"
            print(f"  実演エピソード {ep}: {outcome}（総報酬 {tot_r:+.1f} 点, {steps} ステップ）")
            for _ in range(45):
                pygame.event.pump()
                clock.tick(FPS)

        demo_env.close()
        pygame.quit()
    except Exception as e:
        print(f"  (画面描画をスキップしました: {e})")


def main():
    no_gui = "--no-gui" in sys.argv
    random.seed(BASE_SEED)
    np.random.seed(BASE_SEED)

    print("=" * 72)
    print("  LunarLander-v3 学習比較実験：方策勾配法（REINFORCE）vs Actor-Critic（PPO）")
    print(f"  総エピソード数: {TOTAL_EPISODES:,} 回 (評価間隔: {EVAL_INTERVAL} 回)")
    print(f"  ③ PPO 設定: USE_PPO_CLIP={USE_PPO_CLIP}, CLIP_EPS={PPO_CLIP_EPS}, GAMMA={GAMMA}")
    env, env_label = make_lunar_lander_env(render_mode=None, verbose=True)
    print("=" * 72)

    # 1. ① ランダム方策
    episodes, rand_rewards = run_random_policy(env)

    # 2. ② 純粋な方策勾配法（REINFORCE）
    actor_pg, _, pg_rewards = train_reinforce(env)

    # 3. ③ Actor-Critic / PPO
    actor_ppo, _, _, ppo_rewards = train_ppo(env)

    # 4. 学習完了後のテスト評価（100エピソード）
    print("\n" + "=" * 72)
    print(f"  学習完了後のテスト評価 ({TEST_EPISODES} エピソード / 環境: {env_label})")
    print("=" * 72)

    rand_avg, rand_land, rand_clr = evaluate_agent(env, actor=None, deterministic=False)
    # REINFORCE は確率的方策としてサンプリング評価、PPO は最大確率行動で評価
    pg_avg, pg_land, pg_clr = evaluate_agent(env, actor=actor_pg, deterministic=False)
    ppo_avg, ppo_land, ppo_clr = evaluate_agent(env, actor=actor_ppo, deterministic=True)

    print(f"{'手法':<30} {'平均総報酬':>12} {'着陸成功率':>12} {'+200点クリア率':>14}")
    print("-" * 72)
    print(f"{'① ランダム方策 (学習なし)':<26} {rand_avg:+10.1f} 点 {rand_land:11.1f}% {rand_clr:13.1f}%")
    print(f"{'② 方策勾配法 (REINFORCE)':<26} {pg_avg:+10.1f} 点 {pg_land:11.1f}% {pg_clr:13.1f}%")
    print(f"{'③ Actor-Critic (PPO)':<28} {ppo_avg:+10.1f} 点 {ppo_land:11.1f}% {ppo_clr:13.1f}%")
    print("-" * 72)

    env.close()

    # 5. 学習曲線の比較グラフを保存・表示
    plot_comparison(
        episodes,
        rand_rewards,
        pg_rewards,
        ppo_rewards,
        save_path="lunarlander_pg_result.png",
        show_window=not no_gui,
    )

    # 6. Pygame ウィンドウでの実演デモ
    if not no_gui:
        run_visual_demo(actor_ppo, num_demo_episodes=3)


if __name__ == "__main__":
    main()
