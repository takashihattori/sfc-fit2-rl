"""carracing_ppo.py

Gymnasium のトップビュー・カーレース環境 "CarRacing-v3" と同一仕様の
96×96 ピクセル画像環境（追加インストール不要・NumPy + Pygame のみで高速動作）において、
画面ピクセルからの特徴抽出と以下の3つの手法の走行学習を比較する実験プログラム：

  ① ランダム方策（学習なし）：5択の操作を毎回ランダムに選ぶ
  ② 離散行動 DQN（Discrete(5)）：「何もしない・右・左・アクセル・ブレーキ」の5択から
     毎ステップ1つずつ選んで操作する（経験再生 ＋ ターゲットネットワーク）
  ③ 連続行動 Actor-Critic / PPO（Box(3)）：ハンドル角度（-1.0〜+1.0）・アクセル（0.0〜1.0）・
     ブレーキ（0.0〜1.0）を滑らかな連続値として同時に出力して制御する

学習完了後、未経験のランダムコース50本でテスト評価（平均総報酬・平均コース走破率・1周完走率）を
表示し、学習曲線の比較グラフ 'carracing_ppo_result.png' を保存・画面表示します。
さらに Pygame ウィンドウを開き、「AIが実際に見ている 96×96 画像（先読み走査線つき）」と
「ハンドル・アクセル・ブレーキの連続出力ゲージ」をリアルタイム表示しながら走行を実演します。
"""

from collections import deque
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
import pygame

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
TOTAL_EPISODES = 200            # 各手法の学習エピソード数
EVAL_INTERVAL = 20              # 学習曲線グラフの平均集計間隔
TEST_EPISODES = 50              # 学習後のテスト評価コース数（未知のランダムコース）
BASE_SEED = 7                   # 乱数シード（再現性確保用）

# 視覚特徴と報酬の設定（練習問題 13-02 で True / False や数値を変更して試せます）
USE_LOOKAHEAD = True            # 画面上部の「前方カーブ先読み」を使うか（False にすると車の足元のみ見る）
ALLOW_BRAKE = True              # ブレーキ操作を許可するか（False にするとブレーキペダルを封印する）
TIME_PENALTY = 0.1              # 1フレームあたりの時間コスト（標準: 0.1 → 毎フレーム -0.1 点）


# =====================================================================
# 1. CarRacing-v3 仕様のトップビュー・ピクセル環境（96×96×3 RGB画像）
# =====================================================================
STATE_W = 96
STATE_H = 96
VIDEO_W = 600
VIDEO_H = 400
SCALE = 6.0
TRACK_RAD = 900.0 / SCALE       # 150.0
PLAYFIELD = 2000.0 / SCALE      # 333.3
FPS = 50
ZOOM = 2.7
TRACK_DETAIL_STEP = 21.0 / SCALE
TRACK_TURN_RATE = 0.31
TRACK_WIDTH = 40.0 / SCALE      # 道路の半幅 (6.67)
BORDER = 8.0 / SCALE
BORDER_MIN_COUNT = 4

DISCRETE_LABELS = ["0: 何もしない", "1: 右ハンドル", "2: 左ハンドル", "3: アクセル", "4: ブレーキ"]


def load_japanese_pygame_font(size: int):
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
                return pygame.font.Font(path, size)
            except Exception:
                continue
    return pygame.font.Font(None, size)


class FastCarRacingEnv(gym.Env):
    """Gymnasium 'CarRacing-v3' と同一の入出力・報酬設計を持つ高速ピクセル環境。

    - 状態 (observation_space): 96×96×3 の RGB カラー画像 (uint8, 0〜255)
      上空カメラが車の向きに合わせて回転追従し、下部に速度・ABS・舵角・角速度バーを描画。
    - 行動 (action_space):
      * continuous=True : Box([-1, 0, 0], [+1, +1, +1]) → [ハンドル, アクセル, ブレーキ]
      * continuous=False: Discrete(5) → 0:なし, 1:右, 2:左, 3:アクセル, 4:ブレーキ
    - 報酬:
      * 新しい道路タイルを踏むごとに +1000 / N 点（1周すべて踏むと計 +1000 点）
      * 1物理フレームごとに -TIME_PENALTY 点（既定 -0.1 点）
      * 場外へ大きくコースアウトすると -100 点で終了
    """

    metadata = {"render_modes": ["human", "rgb_array", "state_pixels"], "render_fps": FPS}

    def __init__(
        self,
        render_mode=None,
        continuous: bool = True,
        lap_complete_percent: float = 0.95,
        frame_skip: int = 5,
        time_penalty: float = TIME_PENALTY,
        max_episode_frames: int = 1000,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.continuous = continuous
        self.lap_complete_percent = lap_complete_percent
        self.frame_skip = frame_skip
        self.time_penalty = time_penalty
        self.max_episode_frames = max_episode_frames

        if self.continuous:
            self.action_space = spaces.Box(
                low=np.array([-1.0, 0.0, 0.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Discrete(5)

        self.observation_space = spaces.Box(
            low=0, high=255, shape=(STATE_H, STATE_W, 3), dtype=np.uint8
        )

        pygame.init()
        self._state_surf = pygame.Surface((STATE_W, STATE_H))
        self._video_surf = None

        self.road_color = (102, 102, 102)
        self.bg_color = (102, 204, 102)
        self.grass_color = (102, 230, 102)

    def _create_track(self) -> bool:
        """12個のチェックポイントを滑らかにつないでランダムな周回サーキットを生成する。"""
        num_ckpts = 12
        checkpoints = []
        for c in range(num_ckpts):
            noise = float(self.np_random.uniform(0.0, 2.0 * math.pi / num_ckpts))
            alpha = 2.0 * math.pi * c / num_ckpts + noise
            rad = float(self.np_random.uniform(TRACK_RAD * 0.52, TRACK_RAD))
            if c == 0:
                alpha = 0.0
                rad = 1.3 * TRACK_RAD
            if c == num_ckpts - 1:
                alpha = 2.0 * math.pi * c / num_ckpts
                self.start_alpha = 2.0 * math.pi * (-0.5) / num_ckpts
                rad = 1.3 * TRACK_RAD
            checkpoints.append((alpha, rad * math.cos(alpha), rad * math.sin(alpha)))

        x, y, beta = 1.3 * TRACK_RAD, 0.0, 0.0
        dest_i = 0
        laps = 0
        track = []
        no_freeze = 2500
        visited_other_side = False

        while True:
            alpha = math.atan2(y, x)
            if visited_other_side and alpha > 0:
                laps += 1
                visited_other_side = False
            if alpha < 0:
                visited_other_side = True
                alpha += 2.0 * math.pi

            while True:
                failed = True
                while True:
                    dest_alpha, dest_x, dest_y = checkpoints[dest_i % len(checkpoints)]
                    if alpha <= dest_alpha:
                        failed = False
                        break
                    dest_i += 1
                    if dest_i % len(checkpoints) == 0:
                        break
                if not failed:
                    break
                alpha -= 2.0 * math.pi

            r1x, r1y = math.cos(beta), math.sin(beta)
            p1x, p1y = -r1y, r1x
            proj = (r1x * (dest_x - x) + r1y * (dest_y - y)) * SCALE
            while beta - alpha > 1.5 * math.pi:
                beta -= 2.0 * math.pi
            while beta - alpha < -1.5 * math.pi:
                beta += 2.0 * math.pi
            prev_beta = beta
            if proj > 0.3:
                beta -= min(TRACK_TURN_RATE, abs(0.001 * proj))
            if proj < -0.3:
                beta += min(TRACK_TURN_RATE, abs(0.001 * proj))
            x += p1x * TRACK_DETAIL_STEP
            y += p1y * TRACK_DETAIL_STEP
            track.append((alpha, prev_beta * 0.5 + beta * 0.5, x, y))
            if laps > 4:
                break
            no_freeze -= 1
            if no_freeze == 0:
                break

        i1, i2 = -1, -1
        i = len(track)
        while True:
            i -= 1
            if i <= 0:
                return False
            pass_start = track[i][0] > self.start_alpha and track[i - 1][0] <= self.start_alpha
            if pass_start and i2 == -1:
                i2 = i
            elif pass_start and i1 == -1:
                i1 = i
                break

        track = track[i1 : i2 - 1]
        if len(track) < 80:
            return False

        first_beta = track[0][1]
        well_glued = math.hypot(
            math.cos(first_beta) * (track[0][2] - track[-1][2]),
            math.sin(first_beta) * (track[0][3] - track[-1][3]),
        )
        if well_glued > TRACK_DETAIL_STEP:
            return False

        n = len(track)
        border = [False] * n
        for idx in range(n):
            good = True
            oneside = 0
            for neg in range(BORDER_MIN_COUNT):
                b1 = track[(idx - neg) % n][1]
                b2 = track[(idx - neg - 1) % n][1]
                db = (b1 - b2 + math.pi) % (2.0 * math.pi) - math.pi
                good &= abs(db) > TRACK_TURN_RATE * 0.18
                oneside += 1 if db > 0 else (-1 if db < 0 else 0)
            good &= abs(oneside) == BORDER_MIN_COUNT
            border[idx] = good
        for idx in range(n):
            if border[idx]:
                for neg in range(1, BORDER_MIN_COUNT):
                    border[(idx - neg) % n] = True

        self.track = track
        self.track_xy = np.array([(t[2], t[3]) for t in track], dtype=np.float32)
        self.tile_visited = np.zeros(n, dtype=bool)

        road_verts, road_cols = [], []
        border_verts, border_cols, border_xy = [], [], []

        for idx in range(n):
            _, beta1, x1, y1 = track[idx]
            _, beta2, x2, y2 = track[idx - 1]
            c1, s1 = math.cos(beta1), math.sin(beta1)
            c2, s2 = math.cos(beta2), math.sin(beta2)
            r1l = (x1 - TRACK_WIDTH * c1, y1 - TRACK_WIDTH * s1)
            r1r = (x1 + TRACK_WIDTH * c1, y1 + TRACK_WIDTH * s1)
            r2l = (x2 - TRACK_WIDTH * c2, y2 - TRACK_WIDTH * s2)
            r2r = (x2 + TRACK_WIDTH * c2, y2 + TRACK_WIDTH * s2)
            shade = int(2.5 * (idx % 3))
            road_verts.append([r1l, r1r, r2r, r2l])
            road_cols.append((102 + shade, 102 + shade, 102 + shade))

            if border[idx]:
                db = (beta2 - beta1 + math.pi) % (2.0 * math.pi) - math.pi
                side = 1.0 if db >= 0 else -1.0
                b1l = (x1 + side * TRACK_WIDTH * c1, y1 + side * TRACK_WIDTH * s1)
                b1r = (x1 + side * (TRACK_WIDTH + BORDER) * c1, y1 + side * (TRACK_WIDTH + BORDER) * s1)
                b2l = (x2 + side * TRACK_WIDTH * c2, y2 + side * TRACK_WIDTH * s2)
                b2r = (x2 + side * (TRACK_WIDTH + BORDER) * c2, y2 + side * (TRACK_WIDTH + BORDER) * s2)
                border_verts.append([b1l, b1r, b2r, b2l])
                border_cols.append((255, 255, 255) if idx % 2 == 0 else (235, 35, 35))
                border_xy.append((x1, y1))

        self.road_verts = np.array(road_verts, dtype=np.float32)
        self.road_cols = road_cols
        self.border_verts = (
            np.array(border_verts, dtype=np.float32)
            if border_verts
            else np.zeros((0, 4, 2), dtype=np.float32)
        )
        self.border_cols = border_cols
        self.border_xy = (
            np.array(border_xy, dtype=np.float32)
            if border_xy
            else np.zeros((0, 2), dtype=np.float32)
        )
        return True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        while not self._create_track():
            pass

        _, init_beta, init_x, init_y = self.track[0]
        self.car_x = float(init_x)
        self.car_y = float(init_y)
        self.car_angle = float(init_beta)
        self.vx = 0.0
        self.vy = 0.0
        self.omega = 0.0
        self.steer_angle = 0.0
        self.gas_level = 0.0
        self.brake_level = 0.0
        self.wheel_omega = 0.0

        self.frame_count = 0
        self.tile_visited_count = 1
        self.tile_visited[0] = True
        self.passed_halfway = False
        self.total_reward = 0.0
        self.on_grass = False

        obs = self._render_surface(STATE_W, STATE_H, draw_grass_patches=False)
        return obs, {
            "tiles_visited": 1,
            "total_tiles": len(self.track),
            "lap_percent": 1.0 / len(self.track) * 100.0,
            "lap_finished": False,
            "on_grass": False,
        }

    def _step_one_frame(self, steer_cmd: float, gas_cmd: float, brake_cmd: float):
        dt = 1.0 / FPS
        self.frame_count += 1

        steer_target = float(np.clip(steer_cmd, -1.0, 1.0)) * 0.54
        d_steer = steer_target - self.steer_angle
        self.steer_angle += float(np.clip(d_steer, -4.4 * dt, 4.4 * dt))

        gas_cmd = float(np.clip(gas_cmd, 0.0, 1.0))
        brake_cmd = float(np.clip(brake_cmd, 0.0, 1.0))
        if gas_cmd > self.gas_level:
            self.gas_level = min(gas_cmd, self.gas_level + 0.32)
        else:
            self.gas_level = gas_cmd * 0.55 + self.gas_level * 0.45
        self.brake_level = brake_cmd

        dx = self.track_xy[:, 0] - self.car_x
        dy = self.track_xy[:, 1] - self.car_y
        dist2 = dx * dx + dy * dy
        nearest_idx = int(np.argmin(dist2))
        min_dist = math.sqrt(float(dist2[nearest_idx]))

        on_road = min_dist <= (TRACK_WIDTH * 1.15)
        self.on_grass = not on_road

        fx = -math.sin(self.car_angle)
        fy = math.cos(self.car_angle)
        rx = math.cos(self.car_angle)
        ry = math.sin(self.car_angle)

        v_forward = self.vx * fx + self.vy * fy
        v_lateral = self.vx * rx + self.vy * ry

        # 路面グリップ（芝生に出ると摩擦限界が約 38% に低下して滑りやすくなる）
        grip = 1.0 if on_road else 0.38
        accel = 102.0 * self.gas_level * grip
        brake_decel = 165.0 * self.brake_level * (0.95 if on_road else 0.5)
        drag = (0.18 * v_forward + 0.0065 * v_forward * abs(v_forward)) if on_road else (3.6 * v_forward)

        v_forward += (accel - drag) * dt
        if v_forward > 0.0:
            v_forward = max(0.0, v_forward - brake_decel * dt)
        v_forward = float(np.clip(v_forward, 0.0, 96.0))

        wheelbase = 4.3
        if v_forward > 0.3:
            ideal_omega = (v_forward / wheelbase) * math.tan(self.steer_angle)
            lat_accel = abs(v_forward * ideal_omega)
            # タイヤのコーナリング限界：オーバースピードで急カーブに入ると外へ膨らむ
            max_lat_accel = 128.0 * grip
            if lat_accel > max_lat_accel:
                slip = max_lat_accel / (lat_accel + 1e-6)
                actual_omega = ideal_omega * (0.40 * slip + 0.60 * slip * slip)
                v_lateral += math.copysign(1.0, ideal_omega) * (lat_accel - max_lat_accel) * 0.32 * dt
            else:
                actual_omega = ideal_omega
        else:
            actual_omega = 0.0

        v_lateral *= math.exp(-8.5 * grip * dt)
        self.omega = actual_omega
        self.car_angle += self.omega * dt

        fx = -math.sin(self.car_angle)
        fy = math.cos(self.car_angle)
        rx = math.cos(self.car_angle)
        ry = math.sin(self.car_angle)

        self.vx = fx * v_forward + rx * v_lateral
        self.vy = fy * v_forward + ry * v_lateral
        self.car_x += self.vx * dt
        self.car_y += self.vy * dt
        self.wheel_omega = v_forward * 1.4

        # 報酬計算：毎フレーム -TIME_PENALTY ＋ 新規タイル通過ごとに +1000/N
        step_reward = -self.time_penalty
        n = len(self.track)
        if n // 3 <= nearest_idx <= (2 * n) // 3:
            self.passed_halfway = True
        if min_dist <= TRACK_WIDTH * 1.65:
            for offset in range(-3, 4):
                idx = (nearest_idx + offset) % n
                tx, ty = self.track_xy[idx]
                if (tx - self.car_x) ** 2 + (ty - self.car_y) ** 2 <= (TRACK_WIDTH * 1.65) ** 2:
                    if not self.tile_visited[idx]:
                        self.tile_visited[idx] = True
                        self.tile_visited_count += 1
                        step_reward += 1000.0 / n

        terminated = False
        truncated = False
        lap_finished = False

        # コース後半を通過してスタート／ゴール地点へ戻ってきたら1周完走
        if self.tile_visited_count >= n or (
            self.passed_halfway and nearest_idx <= 6 and self.tile_visited_count / n >= 0.90
        ):
            remaining = len(self.track) - self.tile_visited_count
            if remaining > 0:
                step_reward += (1000.0 / len(self.track)) * remaining
                self.tile_visited_count = len(self.track)
            terminated = True
            lap_finished = True
        elif abs(self.car_x) > PLAYFIELD or abs(self.car_y) > PLAYFIELD or min_dist > TRACK_WIDTH * 5.2:
            terminated = True
            step_reward = -100.0
        elif self.frame_count >= self.max_episode_frames:
            truncated = True

        self.total_reward += step_reward
        return step_reward, terminated, truncated, lap_finished

    def step(self, action):
        if self.continuous:
            a = np.asarray(action, dtype=np.float32)
            steer_cmd = -float(a[0])
            gas_cmd = float(a[1])
            brake_cmd = float(a[2])
        else:
            act = int(action)
            steer_cmd = -0.65 if act == 1 else (0.65 if act == 2 else 0.0)
            gas_cmd = 0.56 if act == 3 else 0.0
            brake_cmd = 0.85 if act == 4 else 0.0

        tot_r = 0.0
        terminated = False
        truncated = False
        lap_finished = False
        for _ in range(self.frame_skip):
            r, terminated, truncated, lap_finished = self._step_one_frame(steer_cmd, gas_cmd, brake_cmd)
            tot_r += r
            if terminated or truncated:
                break

        obs = self._render_surface(STATE_W, STATE_H, draw_grass_patches=False)
        info = {
            "tiles_visited": self.tile_visited_count,
            "total_tiles": len(self.track),
            "lap_percent": self.tile_visited_count / len(self.track) * 100.0,
            "lap_finished": lap_finished,
            "on_grass": self.on_grass,
        }
        return obs, float(tot_r), terminated, truncated, info

    def _render_surface(self, W: int, H: int, draw_grass_patches: bool = False) -> np.ndarray:
        if W == STATE_W and H == STATE_H:
            surf = self._state_surf
        else:
            if self._video_surf is None or self._video_surf.get_size() != (W, H):
                self._video_surf = pygame.Surface((W, H))
            surf = self._video_surf

        surf.fill(self.bg_color)

        zoom = ZOOM * SCALE * (W / 1000.0)
        vis_radius = (max(W, H) / zoom) * 1.12
        vis_r2 = vis_radius * vis_radius

        cos_a = math.cos(-self.car_angle)
        sin_a = math.sin(-self.car_angle)
        cx_scr = W * 0.5
        cy_scr = H * 0.74

        if draw_grass_patches:
            grid_step = 28.0
            gx0 = int((self.car_x - vis_radius) // grid_step)
            gx1 = int((self.car_x + vis_radius) // grid_step) + 1
            gy0 = int((self.car_y - vis_radius) // grid_step)
            gy1 = int((self.car_y + vis_radius) // grid_step) + 1
            for gx in range(gx0, gx1):
                for gy in range(gy0, gy1):
                    if (gx + gy) % 2 == 0:
                        wx0, wy0 = gx * grid_step, gy * grid_step
                        pts = []
                        for wx, wy in ((wx0, wy0), (wx0 + 14, wy0), (wx0 + 14, wy0 + 14), (wx0, wy0 + 14)):
                            dx, dy = wx - self.car_x, wy - self.car_y
                            pts.append(
                                (
                                    cx_scr + (dx * cos_a - dy * sin_a) * zoom,
                                    cy_scr - (dx * sin_a + dy * cos_a) * zoom,
                                )
                            )
                        pygame.draw.polygon(surf, self.grass_color, pts)

        dx_c = self.track_xy[:, 0] - self.car_x
        dy_c = self.track_xy[:, 1] - self.car_y
        vis_idx = np.flatnonzero(dx_c * dx_c + dy_c * dy_c <= vis_r2)
        if len(vis_idx) > 0:
            v_polys = self.road_verts[vis_idx] - np.array([self.car_x, self.car_y], dtype=np.float32)
            rx = v_polys[:, :, 0] * cos_a - v_polys[:, :, 1] * sin_a
            ry = v_polys[:, :, 0] * sin_a + v_polys[:, :, 1] * cos_a
            scr_pts = np.stack([cx_scr + rx * zoom, cy_scr - ry * zoom], axis=2).tolist()
            for k, idx in enumerate(vis_idx):
                pygame.draw.polygon(surf, self.road_cols[idx], scr_pts[k])

        if len(self.border_xy) > 0:
            bdx = self.border_xy[:, 0] - self.car_x
            bdy = self.border_xy[:, 1] - self.car_y
            b_idx = np.flatnonzero(bdx * bdx + bdy * bdy <= vis_r2)
            if len(b_idx) > 0:
                b_polys = self.border_verts[b_idx] - np.array([self.car_x, self.car_y], dtype=np.float32)
                rx = b_polys[:, :, 0] * cos_a - b_polys[:, :, 1] * sin_a
                ry = b_polys[:, :, 0] * sin_a + b_polys[:, :, 1] * cos_a
                scr_pts = np.stack([cx_scr + rx * zoom, cy_scr - ry * zoom], axis=2).tolist()
                for k, idx in enumerate(b_idx):
                    pygame.draw.polygon(surf, self.border_cols[idx], scr_pts[k])

        # 車体と4輪の描画（常に画面中央下寄りで上向き）
        car_w = max(3.0, 2.2 * zoom)
        car_h = max(5.0, 4.4 * zoom)
        ww = max(1, int(car_w * 0.28))
        wh = max(2, int(car_h * 0.26))
        for sx in (-1, 1):
            for sy in (-1, 1):
                pygame.draw.rect(
                    surf,
                    (20, 20, 20),
                    (int(cx_scr + sx * car_w * 0.55 - ww / 2), int(cy_scr + sy * car_h * 0.32 - wh / 2), ww, wh),
                )
        pygame.draw.rect(
            surf,
            (215, 25, 25),
            (int(cx_scr - car_w * 0.45), int(cy_scr - car_h * 0.5), max(2, int(car_w * 0.9)), max(4, int(car_h))),
            border_radius=max(1, int(car_w * 0.2)),
        )

        # 下部の黒色インジケータバー（速度・4輪ABS・ハンドル角・ジャイロ角速度）
        bar_h = max(12, int(H * 0.125))
        pygame.draw.rect(surf, (0, 0, 0), (0, H - bar_h, W, bar_h))
        s = W / 40.0
        h = H / 40.0
        speed = math.hypot(self.vx, self.vy)
        sp_h = min(bar_h - 2, max(0, int(h * 0.046 * speed)))
        if sp_h > 0:
            pygame.draw.rect(surf, (255, 255, 255), (int(5 * s), int(H - h - sp_h), max(2, int(s)), sp_h))
        ab_h = min(bar_h - 2, max(0, int(h * 0.032 * self.wheel_omega)))
        if ab_h > 0:
            for p_idx, bcol in ((7, (40, 90, 255)), (8, (40, 90, 255)), (9, (90, 50, 255)), (10, (90, 50, 255))):
                pygame.draw.rect(surf, bcol, (int(p_idx * s), int(H - h - ab_h), max(1, int(s * 0.85)), ab_h))
        st_w = int(-10.0 * self.steer_angle * s)
        if abs(st_w) >= 1:
            x0 = int(20 * s) + (st_w if st_w < 0 else 0)
            pygame.draw.rect(surf, (0, 235, 0), (x0, int(H - 3.6 * h), abs(st_w), max(2, int(1.8 * h))))
        gy_w = int(-1.1 * self.omega * s)
        if abs(gy_w) >= 1:
            x0 = int(30 * s) + (gy_w if gy_w < 0 else 0)
            pygame.draw.rect(surf, (235, 30, 30), (x0, int(H - 3.6 * h), abs(gy_w), max(2, int(1.8 * h))))

        return np.transpose(np.array(pygame.surfarray.pixels3d(surf), copy=True), (1, 0, 2))

    def render_highres(self) -> np.ndarray:
        return self._render_surface(VIDEO_W, VIDEO_H, draw_grass_patches=True)


# =====================================================================
# 2. 96×96×3 の RGB 画像ピクセルからの視覚特徴抽出
# =====================================================================
def extract_visual_features(obs: np.ndarray, use_lookahead: bool = USE_LOOKAHEAD):
    """96×96×3 のカラー画像のみを読み取り、12次元の視覚特徴ベクトルに変換する。

    シミュレータ内部の座標は一切参照せず、以下の2つを画像ピクセルの色から抽出します：
      1. 道路走査センサー：灰色のアスファルト画素と赤白縁石画素を検出し、
         車の足元（近距離）および画面上部（中・遠距離の先読み）での道路中心の横ズレを計算
      2. 下部メーターバー（84〜95行目）：白い速度バー・緑の舵角バー・赤の角速度バーの長さを計測
    """
    view = obs[:84, :, :].astype(np.int16)
    r = view[:, :, 0]
    g = view[:, :, 1]
    b = view[:, :, 2]

    # 灰色の道路ピクセル判定（R, G, B の差が小さく、明るさが 75〜145）
    max_c = np.maximum(np.maximum(r, g), b)
    min_c = np.minimum(np.minimum(r, g), b)
    road_mask = (max_c - min_c < 22) & (g >= 75) & (g <= 145)

    # 急カーブの赤白縁石ピクセル判定（自車周辺の赤色は除外）
    curb_mask = ((r > 220) & (g > 220) & (b > 220)) | ((r > 200) & (g < 60) & (b < 60))
    curb_mask[62:81, 42:54] = False

    cols_norm = (np.arange(STATE_W, dtype=np.float32) - 48.0) / 48.0  # 左端 -1.0 〜 中央 0.0 〜 右端 +1.0

    def scan_band(r0: int, r1: int):
        band = road_mask[r0:r1, :]
        weights = band.mean(axis=0).astype(np.float32)
        road_ratio = float(weights.mean())
        w_sum = float(weights.sum())
        if w_sum > 0.4:
            offset = float(np.sum(weights * cols_norm) / w_sum)
        else:
            grass_excess = np.clip(g[r0:r1, :] - 0.5 * (r[r0:r1, :] + b[r0:r1, :]), 0, 255).mean(axis=0)
            offset = float(np.clip((float(grass_excess[:48].mean()) - float(grass_excess[48:].mean())) / 90.0, -1.0, 1.0))
        return offset, min(1.0, road_ratio * 3.2)

    # 車のすぐ目の前（足元：59〜66行目）と左右の路面バランス
    near1_off, near1_ratio = scan_band(59, 66)
    car_left_road = float(road_mask[66:75, 36:45].mean())
    car_right_road = float(road_mask[66:75, 51:60].mean())
    side_balance = float(np.clip(car_right_road - car_left_road, -1.0, 1.0))

    if use_lookahead:
        # 画面上部（前方の中距離・遠距離カーブと赤白縁石）を先読みする
        near2_off, _ = scan_band(46, 55)
        mid_off, mid_ratio = scan_band(31, 42)
        far1_off, far1_ratio = scan_band(17, 28)
        far2_off, _ = scan_band(6, 16)
        curb_ahead = float(np.clip(curb_mask[12:52, 12:84].mean() * 20.0, 0.0, 1.0))
    else:
        # 先読みオフ：車のすぐ足元しか見えない状態
        near2_off = 0.0
        mid_off, mid_ratio = 0.0, 0.0
        far1_off, far1_ratio = 0.0, 0.0
        far2_off = 0.0
        curb_ahead = 0.0

    # 下部インジケータバー（84〜95行目）の読み取り
    ind = obs[84:, :, :].astype(np.float32)
    white_ind = (ind[:, 11:16, 0] > 200) & (ind[:, 11:16, 1] > 200) & (ind[:, 11:16, 2] > 200)
    speed_val = float(np.clip(white_ind.mean() * 2.4, 0.0, 1.0))

    green_mask = (ind[:, 34:62, 1] > 180) & (ind[:, 34:62, 0] < 80)
    steer_val = float(np.clip((float(green_mask[:, 14:].mean()) - float(green_mask[:, :14].mean())) * 4.0, -1.0, 1.0))

    red_mask = (ind[:, 58:86, 0] > 180) & (ind[:, 58:86, 1] < 80)
    gyro_val = float(np.clip((float(red_mask[:, 14:].mean()) - float(red_mask[:, :14].mean())) * 4.0, -1.0, 1.0))

    features = np.array(
        [
            near1_off,
            near1_ratio,
            near2_off,
            side_balance,
            mid_off,
            mid_ratio,
            far1_off,
            far1_ratio,
            far2_off,
            curb_ahead,
            speed_val,
            steer_val - 0.5 * gyro_val,
        ],
        dtype=np.float32,
    )
    return features


# =====================================================================
# 3. ② 離散行動 DQN と ③ 連続行動 Actor-Critic / PPO（NumPy 実装）
# =====================================================================
class DiscreteQNetwork:
    """② 離散行動 DQN：12次元の視覚特徴から5つの離散行動それぞれの Q 値を予測する。"""

    def __init__(self, state_dim=12, hidden_dim=64, action_dim=5, lr=1.8e-3, seed=BASE_SEED):
        rng = np.random.default_rng(seed)
        self.lr = lr
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / state_dim), (state_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(hidden_dim, dtype=np.float32)
        self.W3 = rng.normal(0.0, 0.05, (hidden_dim, action_dim)).astype(np.float32)
        self.b3 = np.array([0.0, 0.0, 0.0, 0.1, -0.1], dtype=np.float32)
        self.params = ["W1", "b1", "W2", "b2", "W3", "b3"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    def copy_from(self, other: "DiscreteQNetwork"):
        for k in self.params:
            setattr(self, k, getattr(other, k).copy())

    def forward(self, x: np.ndarray):
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = np.maximum(0.0, z2)
        q = a2 @ self.W3 + self.b3
        return q, (x, z1, a1, z2, a2)

    def predict(self, s: np.ndarray) -> np.ndarray:
        q, _ = self.forward(s[np.newaxis, :])
        return q[0].copy()

    def train_batch(self, states, actions, targets, max_grad_norm=1.0):
        q, (x, z1, a1, z2, a2) = self.forward(states)
        n = len(states)
        dq = np.zeros_like(q)
        diff = np.clip(q[np.arange(n), actions] - targets, -5.0, 5.0)
        dq[np.arange(n), actions] = (2.0 / n) * diff

        dW3 = a2.T @ dq
        db3 = np.sum(dq, axis=0)
        dz2 = (dq @ self.W3.T) * (z2 > 0)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dz1 = (dz2 @ self.W2.T) * (z1 > 0)
        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        if norm > max_grad_norm:
            for k in grads:
                grads[k] *= max_grad_norm / (norm + 1e-8)

        self.t += 1
        b1_c, b2_c = 1.0 - 0.9 ** self.t, 1.0 - 0.999 ** self.t
        for k in self.params:
            g = grads[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
            setattr(self, k, getattr(self, k) - self.lr * (self.m[k] / b1_c) / (np.sqrt(self.v[k] / b2_c) + 1e-8))


class ContinuousPolicyActor:
    """③ 連続行動 PPO の Actor：ハンドルと加減速（アクセル／ブレーキ）の連続値を直接出力する。

    ニューラルネットワークは2つの連続制御軸 [横操舵 u0, 前後加減速 u1] の平均値 μ を出力し、
    正規分布（ガウス分布）で探索を行いながら [ハンドル, アクセル, ブレーキ] の3次元連続行動へ変換します。
    """

    def __init__(self, state_dim=12, hidden_dim=64, ctrl_dim=2, lr=2.5e-3, seed=BASE_SEED):
        rng = np.random.default_rng(seed)
        self.lr = lr
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / state_dim), (state_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(hidden_dim, dtype=np.float32)
        self.W3 = rng.normal(0.0, 0.02, (hidden_dim, ctrl_dim)).astype(np.float32)
        # 初期状態ではハンドル中立 (0.0)・軽い前進アクセル (+0.55) から探索をスタートする
        self.b3 = np.array([0.0, 0.55], dtype=np.float32)
        self.log_std = np.array([-0.55, -0.55], dtype=np.float32)

        self.params = ["W1", "b1", "W2", "b2", "W3", "b3", "log_std"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.t = 0

    @staticmethod
    def raw_to_env_action(u: np.ndarray, allow_brake: bool = True) -> np.ndarray:
        steer = np.tanh(u[..., 0])
        pedal = np.tanh(u[..., 1])  # +側: アクセル (0〜1), -側: ブレーキ (0〜1)
        gas = np.clip(pedal, 0.0, 1.0)
        brake = np.clip(-pedal, 0.0, 1.0) if allow_brake else np.zeros_like(gas)
        return np.stack([steer, gas, brake], axis=-1).astype(np.float32)

    def forward(self, states: np.ndarray):
        h1 = np.tanh(states @ self.W1 + self.b1)
        h2 = np.tanh(h1 @ self.W2 + self.b2)
        mu = h2 @ self.W3 + self.b3
        return mu, (states, h1, h2)

    def sample(self, state: np.ndarray, rng: np.random.Generator, allow_brake: bool = True):
        mu, _ = self.forward(state[np.newaxis, :])
        mu0 = mu[0]
        std = np.exp(np.clip(self.log_std, -1.7, 0.0))
        u = mu0 + std * rng.normal(0.0, 1.0, size=2).astype(np.float32)
        logp = -0.5 * np.sum(((u - mu0) / std) ** 2 + 2.0 * np.log(std) + math.log(2.0 * math.pi))
        return u, float(logp), self.raw_to_env_action(u, allow_brake=allow_brake)

    def deterministic_action(self, state: np.ndarray, allow_brake: bool = True) -> np.ndarray:
        mu, _ = self.forward(state[np.newaxis, :])
        return self.raw_to_env_action(mu[0], allow_brake=allow_brake)

    def update_ppo(self, states, raw_u, old_logp, adv, clip_eps=0.2, max_grad_norm=0.6):
        mu, (x, h1, h2) = self.forward(states)
        lstd = np.clip(self.log_std, -1.7, 0.0)
        std = np.exp(lstd)
        diff = raw_u - mu
        inv_var = 1.0 / (std * std)
        logp = -0.5 * np.sum(diff * diff * inv_var + 2.0 * lstd + math.log(2.0 * math.pi), axis=1)

        ratio = np.exp(np.clip(logp - old_logp, -5.0, 5.0))
        unclipped = ratio * adv
        clipped = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
        active = (unclipped <= clipped).astype(np.float32)
        d_neg_logp = -(active * ratio * adv)[:, np.newaxis] / len(states)

        dmu = d_neg_logp * (diff * inv_var)
        dlog_std = np.sum(d_neg_logp * (diff * diff * inv_var - 1.0), axis=0)

        dW3 = h2.T @ dmu
        db3 = np.sum(dmu, axis=0)
        dz2 = (dmu @ self.W3.T) * (1.0 - h2 * h2)
        dW2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dz1 = (dz2 @ self.W2.T) * (1.0 - h1 * h1)
        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)

        grads = {
            "W1": dW1,
            "b1": db1,
            "W2": dW2,
            "b2": db2,
            "W3": dW3,
            "b3": db3,
            "log_std": np.zeros_like(self.log_std),
        }
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        if norm > max_grad_norm:
            for k in grads:
                grads[k] *= max_grad_norm / (norm + 1e-8)

        self.t += 1
        b1_c, b2_c = 1.0 - 0.9 ** self.t, 1.0 - 0.999 ** self.t
        for k in self.params:
            g = grads[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
            setattr(self, k, getattr(self, k) - self.lr * (self.m[k] / b1_c) / (np.sqrt(self.v[k] / b2_c) + 1e-8))


class ValueCritic:
    """Critic（批評家）：12次元の視覚特徴から状態価値 V(s) を予測して1歩ごとに採点する。"""

    def __init__(self, state_dim=12, hidden_dim=64, lr=3.0e-3, seed=BASE_SEED + 100):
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
        v = (h2 @ self.W3 + self.b3)[:, 0]
        return v, (states, h1, h2)

    def predict(self, s: np.ndarray) -> float:
        v, _ = self.forward(s[np.newaxis, :])
        return float(v[0])

    def update(self, states: np.ndarray, targets: np.ndarray, max_grad_norm=0.8):
        v, (x, h1, h2) = self.forward(states)
        n = len(states)
        dv = (2.0 / n) * np.clip(v - targets, -20.0, 20.0)[:, np.newaxis].astype(np.float32)
        dW3 = h2.T @ dv
        db3 = np.sum(dv, axis=0)
        dz2 = (dv @ self.W3.T) * (1.0 - h2 * h2)
        dW2 = h1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dz1 = (dz2 @ self.W2.T) * (1.0 - h1 * h1)
        dW1 = x.T @ dz1
        db1 = np.sum(dz1, axis=0)
        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        if norm > max_grad_norm:
            for k in grads:
                grads[k] *= max_grad_norm / (norm + 1e-8)
        self.t += 1
        b1_c, b2_c = 1.0 - 0.9 ** self.t, 1.0 - 0.999 ** self.t
        for k in self.params:
            g = grads[k]
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
            setattr(self, k, getattr(self, k) - self.lr * (self.m[k] / b1_c) / (np.sqrt(self.v[k] / b2_c) + 1e-8))


# =====================================================================
# 4. 3手法の訓練・未知コースでのテスト評価・グラフ描画・Pygame 実演
# =====================================================================
def run_random_policy(env, num_episodes=TOTAL_EPISODES, eval_interval=EVAL_INTERVAL, seed=BASE_SEED):
    rng = np.random.default_rng(seed)
    eval_eps, eval_rewards, recent = [], [], []
    print(f"\n[1/3] ① ランダム方策（学習なし）を実行中 ({num_episodes} エピソード)...")
    t0 = time.time()
    for ep in range(1, num_episodes + 1):
        _, _ = env.reset(seed=seed * 10000 + ep)
        done = False
        ep_r = 0.0
        while not done:
            _, r, term, trunc, _ = env.step(int(rng.integers(0, 5)))
            ep_r += r
            done = term or trunc
        recent.append(ep_r)
        if ep % eval_interval == 0:
            eval_eps.append(ep)
            eval_rewards.append(float(np.mean(recent)))
            recent = []
    print(f"  -> ランダム方策 完了 ({time.time() - t0:.2f} 秒)")
    return eval_eps, eval_rewards


def train_discrete_dqn(env, num_episodes=TOTAL_EPISODES, eval_interval=EVAL_INTERVAL, seed=BASE_SEED):
    rng = np.random.default_rng(seed)
    q_net = DiscreteQNetwork(seed=seed)
    target_net = DiscreteQNetwork(seed=seed)
    target_net.copy_from(q_net)
    replay = deque(maxlen=20000)

    eval_eps, eval_rewards, recent = [], [], []
    total_steps = 0

    print(f"\n[2/3] ② 離散行動 DQN（Discrete(5)：5択ボタン操作）で学習中 ({num_episodes} エピソード)...")
    t0 = time.time()
    for ep in range(1, num_episodes + 1):
        obs, _ = env.reset(seed=seed * 10000 + ep)
        s = extract_visual_features(obs, use_lookahead=USE_LOOKAHEAD)
        done = False
        ep_r = 0.0
        eps = max(0.05, 0.80 * (1.0 - ep / (num_episodes * 0.75)))
        grass_streak = 0
        stall_streak = 0

        while not done:
            if rng.random() < eps:
                a = int(rng.integers(0, 5 if ALLOW_BRAKE else 4))
            else:
                qv = q_net.predict(s)
                if not ALLOW_BRAKE:
                    qv[4] = -1e9
                a = int(np.argmax(qv))

            obs2, r, term, trunc, info = env.step(a)
            s2 = extract_visual_features(obs2, use_lookahead=USE_LOOKAHEAD)
            grass_streak = grass_streak + 1 if info["on_grass"] else 0
            stall_streak = stall_streak + 1 if s2[10] < 0.03 else 0
            train_r = r
            early_stop = grass_streak >= 18 or stall_streak >= 18
            if early_stop:
                trunc = True
                train_r -= 15.0
            done = term or trunc
            ep_r += r

            replay.append((s, a, train_r / 25.0, s2, 1.0 if (term or early_stop) else 0.0))
            s = s2
            total_steps += 1

            if len(replay) >= 256 and total_steps % 2 == 0:
                idx = rng.integers(0, len(replay), size=64)
                bs = np.array([replay[i][0] for i in idx], dtype=np.float32)
                ba = np.array([replay[i][1] for i in idx], dtype=np.int64)
                br = np.array([replay[i][2] for i in idx], dtype=np.float32)
                bs2 = np.array([replay[i][3] for i in idx], dtype=np.float32)
                bd = np.array([replay[i][4] for i in idx], dtype=np.float32)
                nq, _ = target_net.forward(bs2)
                oq, _ = q_net.forward(bs2)
                if not ALLOW_BRAKE:
                    nq[:, 4] = -1e9
                    oq[:, 4] = -1e9
                best_a = np.argmax(oq, axis=1)
                targets = br + 0.96 * nq[np.arange(64), best_a] * (1.0 - bd)
                q_net.train_batch(bs, ba, targets)

            if total_steps % 180 == 0:
                target_net.copy_from(q_net)

        recent.append(ep_r)
        if ep % eval_interval == 0:
            avg_r = float(np.mean(recent))
            eval_eps.append(ep)
            eval_rewards.append(avg_r)
            recent = []
            if ep % 40 == 0:
                print(f"  離散 DQN  : {ep:3d} / {num_episodes} 完了 (直近平均報酬: {avg_r:+6.1f} 点)")

    print(f"  -> 離散行動 DQN の学習完了 ({time.time() - t0:.2f} 秒)")
    return q_net, eval_eps, eval_rewards


def train_continuous_ppo(env, num_episodes=TOTAL_EPISODES, eval_interval=EVAL_INTERVAL, seed=BASE_SEED):
    rng = np.random.default_rng(seed)
    actor = ContinuousPolicyActor(seed=seed)
    critic = ValueCritic(seed=seed + 100)

    eval_eps, eval_rewards, recent = [], [], []
    buf_s, buf_u, buf_lp, buf_r, buf_term, buf_end = [], [], [], [], [], []

    print(f"\n[3/3] ③ 連続行動 Actor-Critic / PPO（Box(3)：連続同時制御）で学習中 ({num_episodes} エピソード)...")
    t0 = time.time()
    for ep in range(1, num_episodes + 1):
        # 学習が進むにつれて探索ノイズ（標準偏差）を滑らかに絞り、精密なライン取りへ移行する
        target_log_std = -0.65 - 1.05 * min(1.0, ep / (num_episodes * 0.85))
        actor.log_std[:] = target_log_std
        obs, _ = env.reset(seed=seed * 10000 + ep)
        s = extract_visual_features(obs, use_lookahead=USE_LOOKAHEAD)
        done = False
        ep_r = 0.0
        grass_streak = 0

        while not done:
            u, lp, env_a = actor.sample(s, rng, allow_brake=ALLOW_BRAKE)
            obs2, r, term, trunc, info = env.step(env_a)
            s2 = extract_visual_features(obs2, use_lookahead=USE_LOOKAHEAD)
            grass_streak = grass_streak + 1 if info["on_grass"] else 0
            train_r = r
            early_stop = grass_streak >= 18
            if early_stop:
                trunc = True
                train_r -= 15.0
            done = term or trunc
            ep_r += r

            buf_s.append(s)
            buf_u.append(u)
            buf_lp.append(lp)
            buf_r.append(train_r / 25.0)
            buf_term.append(1.0 if (term or early_stop) else 0.0)
            if done:
                last_v = 0.0 if (term or early_stop) else critic.predict(s2)
                buf_end.append((len(buf_s) - 1, last_v))
            s = s2

        recent.append(ep_r)

        if len(buf_s) >= 512 or ep == num_episodes:
            sa = np.array(buf_s, dtype=np.float32)
            ua = np.array(buf_u, dtype=np.float32)
            lpa = np.array(buf_lp, dtype=np.float32)
            ra = np.array(buf_r, dtype=np.float32)
            ta = np.array(buf_term, dtype=np.float32)
            vals, _ = critic.forward(sa)
            end_map = dict(buf_end)
            adv = np.zeros(len(sa), dtype=np.float32)
            gae = 0.0
            for t in reversed(range(len(sa))):
                if t in end_map:
                    delta = ra[t] + 0.97 * end_map[t] * (1.0 - ta[t]) - vals[t]
                    gae = delta
                else:
                    delta = ra[t] + 0.97 * vals[t + 1] - vals[t]
                    gae = delta + 0.97 * 0.95 * gae
                adv[t] = gae
            ret = adv + vals
            adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
            actor.lr = 2.4e-3 * max(0.35, 1.0 - 0.65 * (ep / num_episodes))

            for _ in range(5):
                perm = rng.permutation(len(sa))
                for st in range(0, len(sa), 128):
                    idx = perm[st : st + 128]
                    actor.update_ppo(sa[idx], ua[idx], lpa[idx], adv_n[idx])
                    critic.update(sa[idx], ret[idx])

            buf_s.clear()
            buf_u.clear()
            buf_lp.clear()
            buf_r.clear()
            buf_term.clear()
            buf_end.clear()

        if ep % eval_interval == 0:
            avg_r = float(np.mean(recent))
            eval_eps.append(ep)
            eval_rewards.append(avg_r)
            recent = []
            if ep % 40 == 0:
                print(f"  連続 PPO  : {ep:3d} / {num_episodes} 完了 (直近平均報酬: {avg_r:+6.1f} 点)")

    print(f"  -> 連続行動 PPO の学習完了 ({time.time() - t0:.2f} 秒)")
    return actor, critic, eval_eps, eval_rewards


def evaluate_racing_agent(env, mode: str, model=None, num_episodes=TEST_EPISODES, seed=85000):
    """未知のランダムコースでテスト評価を行い、(平均総報酬, 平均コース走破率%, 1周完走率%) を返す。"""
    rng = np.random.default_rng(seed)
    rewards, progresses = [], []
    laps_completed = 0

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        s = extract_visual_features(obs, use_lookahead=USE_LOOKAHEAD)
        done = False
        tot_r = 0.0
        info = {}
        while not done:
            if mode == "random":
                action = int(rng.integers(0, 5))
            elif mode == "dqn":
                qv = model.predict(s)
                if not ALLOW_BRAKE:
                    qv[4] = -1e9
                action = 3 if (s[10] < 0.02 and int(np.argmax(qv)) != 3) else int(np.argmax(qv))
            else:
                action = model.deterministic_action(s, allow_brake=ALLOW_BRAKE)
            obs, r, term, trunc, info = env.step(action)
            s = extract_visual_features(obs, use_lookahead=USE_LOOKAHEAD)
            tot_r += r
            done = term or trunc

        rewards.append(tot_r)
        progresses.append(info["lap_percent"])
        if info["lap_finished"]:
            laps_completed += 1

    return (
        float(np.mean(rewards)),
        float(np.mean(progresses)),
        laps_completed / num_episodes * 100.0,
    )


def plot_comparison(episodes, rand_r, dqn_r, ppo_r, save_path="carracing_ppo_result.png", show_window=True):
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=120)

    ax.axhline(800, color="#047857", linestyle="--", linewidth=1.6, label="高速完走目安（+800 点）")
    ax.axhline(0, color="#94a3b8", linestyle=":", linewidth=1.1)

    ax.plot(
        episodes,
        ppo_r,
        color="#2563eb",
        linewidth=2.8,
        marker="o",
        markersize=4.5,
        label=f"③ 連続行動 PPO（先読み={USE_LOOKAHEAD}, 時間コスト={TIME_PENALTY}）",
    )
    ax.plot(
        episodes,
        dqn_r,
        color="#ea580c",
        linewidth=2.3,
        marker="s",
        markersize=4.2,
        label="② 離散行動 DQN（5択ボタンの切り替え操作）",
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
        "CarRacing ピクセル環境における学習比較：ランダム vs 離散 DQN vs 連続 PPO",
        fontsize=13,
        fontweight="bold",
        pad=14,
    )
    ax.set_xlabel("学習エピソード数（毎回ランダムな新コースを生成）", fontsize=12)
    ax.set_ylabel(f"直近 {EVAL_INTERVAL} エピソードの平均総報酬", fontsize=12)
    y_min = min(-120.0, min(min(rand_r), min(dqn_r), min(ppo_r)) * 1.12)
    ax.set_ylim(y_min, 980)
    ax.set_xlim(0, max(episodes) * 1.03)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, p: f"{int(x):,}"))
    ax.grid(True, linestyle="--", alpha=0.55)
    ax.legend(loc="upper left", fontsize=10, framealpha=0.95)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"\n比較グラフを保存しました: {save_path}")
    if show_window:
        plt.show()
    plt.close(fig)


def run_visual_demo(actor: ContinuousPolicyActor, num_demo_episodes=2):
    """AIが見ている 96×96 画像と連続制御ゲージ（ハンドル・アクセル・ブレーキ）を並べて実演する。"""
    print("\n" + "=" * 74)
    print("  学習済み 連続行動 PPO エージェントによるサーキット走行実演 (Pygame)")
    print("  ※ 右側に「AIが実際に見ている 96×96 画像」と連続制御ゲージを表示します")
    print("  ※ 途中で終了したい場合は ESC キーまたは閉じるボタンを押してください")
    print("=" * 74)
    try:
        demo_env = FastCarRacingEnv(continuous=True, frame_skip=2, time_penalty=TIME_PENALTY)
        panel_w = 250
        win_w, win_h = VIDEO_W + panel_w, VIDEO_H
        screen = pygame.display.set_mode((win_w, win_h))
        pygame.display.set_caption("CarRacing — 連続行動 PPO エージェント実演（96×96 視覚センサー＆連続制御）")
        clock = pygame.time.Clock()
        font_md = load_japanese_pygame_font(15)
        font_sm = load_japanese_pygame_font(13)

        for ep in range(1, num_demo_episodes + 1):
            obs, info = demo_env.reset(seed=96000 + ep)
            done = False
            tot_r = 0.0

            while not done:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        demo_env.close()
                        pygame.quit()
                        return

                feats = extract_visual_features(obs, use_lookahead=USE_LOOKAHEAD)
                action = actor.deterministic_action(feats, allow_brake=ALLOW_BRAKE)
                obs, r, term, trunc, info = demo_env.step(action)
                tot_r += r
                done = term or trunc

                # 左側：高解像度コース画面 (600×400)
                high_frame = demo_env.render_highres()
                high_surf = pygame.surfarray.make_surface(np.transpose(high_frame, (1, 0, 2)))
                screen.blit(high_surf, (0, 0))

                # 右側：AIの視覚＆連続制御パネル
                pygame.draw.rect(screen, (15, 23, 42), (VIDEO_W, 0, panel_w, win_h))
                pygame.draw.line(screen, (71, 85, 105), (VIDEO_W, 0), (VIDEO_W, win_h), 2)

                t1 = font_md.render(f"実演コース {ep}/{num_demo_episodes}", True, (248, 250, 252))
                t2 = font_sm.render(
                    f"走破率: {info['lap_percent']:5.1f}%  |  報酬: {tot_r:+6.1f}",
                    True,
                    (147, 197, 253),
                )
                screen.blit(t1, (VIDEO_W + 14, 12))
                screen.blit(t2, (VIDEO_W + 14, 34))

                # AIが見ている 96×96 画像を 168×168 に拡大表示し、走査線を描画
                lbl_cam = font_sm.render("▼ AIが見ている 96×96 画像", True, (203, 213, 225))
                screen.blit(lbl_cam, (VIDEO_W + 14, 60))
                obs_surf = pygame.surfarray.make_surface(np.transpose(obs, (1, 0, 2)))
                obs_scaled = pygame.transform.scale(obs_surf, (168, 168))
                cam_x, cam_y = VIDEO_W + 41, 82
                screen.blit(obs_scaled, (cam_x, cam_y))
                pygame.draw.rect(screen, (148, 163, 184), (cam_x, cam_y, 168, 168), 1)

                # 走査線の可視化（水色＝足元、黄色＝中距離先読み、橙＝遠距離先読み）
                scale_k = 168.0 / 96.0
                near_y = int(cam_y + 62 * scale_k)
                pygame.draw.line(screen, (56, 189, 248), (cam_x + 8, near_y), (cam_x + 160, near_y), 1)
                pygame.draw.circle(
                    screen,
                    (56, 189, 248),
                    (int(cam_x + 84 + feats[0] * 84), near_y),
                    4,
                )
                if USE_LOOKAHEAD:
                    mid_y = int(cam_y + 36 * scale_k)
                    far_y = int(cam_y + 22 * scale_k)
                    pygame.draw.line(screen, (250, 204, 21), (cam_x + 8, mid_y), (cam_x + 160, mid_y), 1)
                    pygame.draw.circle(screen, (250, 204, 21), (int(cam_x + 84 + feats[4] * 84), mid_y), 4)
                    pygame.draw.line(screen, (251, 146, 60), (cam_x + 8, far_y), (cam_x + 160, far_y), 1)
                    pygame.draw.circle(screen, (251, 146, 60), (int(cam_x + 84 + feats[6] * 84), far_y), 4)

                # 連続制御ゲージ（ハンドル・アクセル・ブレーキ）
                steer_v, gas_v, brake_v = float(action[0]), float(action[1]), float(action[2])
                gy0 = 266
                screen.blit(
                    font_sm.render(f"ハンドル: {steer_v:+.2f} (左 -1 〜 +1 右)", True, (226, 232, 240)),
                    (VIDEO_W + 14, gy0),
                )
                bx, by, bw, bh = VIDEO_W + 18, gy0 + 21, 214, 14
                pygame.draw.rect(screen, (51, 65, 85), (bx, by, bw, bh), border_radius=4)
                mid_bx = bx + bw // 2
                if steer_v >= 0:
                    pygame.draw.rect(screen, (96, 165, 250), (mid_bx, by, int((bw / 2) * steer_v), bh), border_radius=3)
                else:
                    w_st = int((bw / 2) * (-steer_v))
                    pygame.draw.rect(screen, (96, 165, 250), (mid_bx - w_st, by, w_st, bh), border_radius=3)
                pygame.draw.line(screen, (248, 250, 252), (mid_bx, by - 2), (mid_bx, by + bh + 2), 2)

                screen.blit(
                    font_sm.render(f"アクセル: {gas_v * 100:5.1f}%", True, (134, 239, 172)),
                    (VIDEO_W + 14, gy0 + 46),
                )
                pygame.draw.rect(screen, (51, 65, 85), (bx, gy0 + 67, bw, bh), border_radius=4)
                pygame.draw.rect(screen, (34, 197, 94), (bx, gy0 + 67, int(bw * gas_v), bh), border_radius=4)

                screen.blit(
                    font_sm.render(f"ブレーキ: {brake_v * 100:5.1f}%", True, (252, 165, 165)),
                    (VIDEO_W + 14, gy0 + 92),
                )
                pygame.draw.rect(screen, (51, 65, 85), (bx, gy0 + 113, bw, bh), border_radius=4)
                pygame.draw.rect(screen, (239, 68, 68), (bx, gy0 + 113, int(bw * brake_v), bh), border_radius=4)

                pygame.display.flip()
                clock.tick(FPS // 2)

            outcome = "1周完走！" if info["lap_finished"] else f"終了 ({info['lap_percent']:.1f}%)"
            print(f"  実演コース {ep}: {outcome}（総報酬 {tot_r:+.1f} 点）")
            pygame.time.wait(900)

        demo_env.close()
        pygame.quit()
    except Exception as e:
        print(f"  (画面描画をスキップしました: {e})")


def main():
    no_gui = "--no-gui" in sys.argv
    random.seed(BASE_SEED)
    np.random.seed(BASE_SEED)

    print("=" * 74)
    print("  CarRacing ピクセル制御実験：ランダム vs 離散 DQN vs 連続 PPO")
    print(f"  総エピソード数: {TOTAL_EPISODES} 回 (集計間隔: {EVAL_INTERVAL} 回 / テスト: 未知 {TEST_EPISODES} コース)")
    print(f"  設定: USE_LOOKAHEAD={USE_LOOKAHEAD}, ALLOW_BRAKE={ALLOW_BRAKE}, TIME_PENALTY={TIME_PENALTY}")
    print("=" * 74)

    env_disc = FastCarRacingEnv(continuous=False, time_penalty=TIME_PENALTY)
    env_cont = FastCarRacingEnv(continuous=True, time_penalty=TIME_PENALTY)

    # 1. ① ランダム方策
    episodes, rand_rewards = run_random_policy(env_disc)

    # 2. ② 離散行動 DQN（Discrete(5)）
    q_net, _, dqn_rewards = train_discrete_dqn(env_disc)

    # 3. ③ 連続行動 Actor-Critic / PPO（Box(3)）
    actor_ppo, _, _, ppo_rewards = train_continuous_ppo(env_cont)

    # 4. 未知のランダムコース 50 本でのテスト評価
    print("\n" + "=" * 74)
    print(f"  学習完了後のテスト評価（未知のランダムサーキット {TEST_EPISODES} コース）")
    print("=" * 74)

    rand_avg, rand_prog, rand_clr = evaluate_racing_agent(env_disc, "random")
    dqn_avg, dqn_prog, dqn_clr = evaluate_racing_agent(env_disc, "dqn", model=q_net)
    ppo_avg, ppo_prog, ppo_clr = evaluate_racing_agent(env_cont, "ppo", model=actor_ppo)

    print(f"{'手法':<32} {'平均総報酬':>12} {'平均コース走破率':>16} {'1周完走率':>11}")
    print("-" * 74)
    print(f"{'① ランダム方策 (学習なし)':<28} {rand_avg:+10.1f} 点 {rand_prog:14.1f}% {rand_clr:10.1f}%")
    print(f"{'② 離散行動 DQN (5択ボタン操作)':<27} {dqn_avg:+10.1f} 点 {dqn_prog:14.1f}% {dqn_clr:10.1f}%")
    print(f"{'③ 連続行動 Actor-Critic (PPO)':<28} {ppo_avg:+10.1f} 点 {ppo_prog:14.1f}% {ppo_clr:10.1f}%")
    print("-" * 74)

    env_disc.close()
    env_cont.close()

    # 5. 学習曲線の比較グラフを保存・表示
    plot_comparison(
        episodes,
        rand_rewards,
        dqn_rewards,
        ppo_rewards,
        save_path="carracing_ppo_result.png",
        show_window=not no_gui,
    )

    # 6. Pygame 実演デモ
    if not no_gui:
        run_visual_demo(actor_ppo, num_demo_episodes=2)


if __name__ == "__main__":
    main()
