"""frozen_lake_cmp.py

Gymnasium の "FrozenLake-v1"（4×4 の凍った湖）環境を用いて、
「モンテカルロ法 (Monte Carlo Method)」と「Q-learning (Q学習)」の学習の進み方の違いを
アニメーションと状態価値 V(s) のヒートマップで視覚的に比較する実験プログラムです。

【主な機能とキーボード操作（画面ボタンのクリックにも対応）】
  - [Space] / [Enter] : 1エピソードを実行し、エージェントの動きをアニメーション表示する
                        （※ アニメーション実行中に押すと、そのエピソードの残りを即座に完了）
  - [F]               : 100エピソードをまとめて高速実行する
  - [G]               : 次に「価値が変化する（またはゴールする）エピソード」まで進めてアニメーション表示する
  - [1]               : モンテカルロ法に切り替える（学習は初期状態にリセット）
  - [2]               : Q-learning に切り替える（学習は初期状態にリセット）
  - [M] / [Tab]       : モンテカルロ法 ⇄ Q-learning を交互に切り替える（学習は初期状態にリセット）
  - [S]               : 氷の設定（滑らない氷 / 滑る氷）を切り替える（学習は初期状態にリセット）
  - [R]               : 現在の設定のまま学習データを初期状態（0エピソード）にリセットする
  - [ESC]             : プログラムを終了する
"""

from collections import deque
import math
import os
import random
import sys
import gymnasium as gym
import numpy as np
import pygame


ACTION_NAMES = {
    0: "← Left",
    1: "↓ Down",
    2: "→ Right",
    3: "↑ Up",
}
ACTION_ARROWS = {
    0: "←",
    1: "↓",
    2: "→",
    3: "↑",
}
ACTION_DIRS = {
    0: (-1, 0),
    1: (0, 1),
    2: (1, 0),
    3: (0, -1),
}


def load_japanese_font(size: int) -> pygame.font.Font:
    """macOS, Windows, Linux の日本語フォントを探して読み込む。"""
    candidates = [
        # macOS (日本語フォントを最優先)
        "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
        "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        # Windows
        "C:\\Windows\\Fonts\\meiryo.ttc",
        "C:\\Windows\\Fonts\\msgothic.ttc",
        "C:\\Windows\\Fonts\\yu-gothic.ttc",
        "C:\\Windows\\Fonts\\yugothm.ttc",
        "C:\\Windows\\Fonts\\BIZ-UDGothicR.ttc",
        "C:\\Windows\\Fonts\\msmincho.ttc",
        # Linux
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/fonts-japanese-gothic.ttf",
    ]

    for path in candidates:
        if os.path.exists(path):
            try:
                return pygame.font.Font(path, size)
            except Exception:
                continue

    for name in ["hiraginosans", "meiryo", "msgothic", "yugothic", "bizudgothic", "notosanscjkjp"]:
        sys_font_path = pygame.font.match_font(name)
        if sys_font_path and os.path.exists(sys_font_path):
            try:
                return pygame.font.Font(sys_font_path, size)
            except Exception:
                continue

    return pygame.font.Font(None, size)


def value_to_heatmap_color(v: float) -> tuple[int, int, int]:
    """状態価値 V(s) ∈ [0.0, 1.0] をヒートマップの背景色 (R, G, B) に変換する。
    V = 0.00 は冷たい氷の水色、V > 0 になると即座に暖色（黄 → オレンジ → 濃い赤橙）へ変化する。
    """
    if v <= 1e-5:
        return (235, 245, 255)  # 未学習・価値0：冷たい氷色

    val = max(0.0, min(1.0, v))
    stops = [
        (0.00, (254, 243, 199)),  # 薄い暖色クリームイエロー (V > 0 になった瞬間はっきり色づく)
        (0.25, (253, 216, 88)),   # イエロー
        (0.55, (251, 146, 60)),   # オレンジ
        (0.80, (234, 88, 12)),    # 濃いオレンジ
        (1.00, (205, 36, 36)),    # ディープレッド
    ]
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        if val <= p1:
            t = 0.0 if p1 == p0 else (val - p0) / (p1 - p0)
            r = int(round(c0[0] + (c1[0] - c0[0]) * t))
            g = int(round(c0[1] + (c1[1] - c0[1]) * t))
            b = int(round(c0[2] + (c1[2] - c0[2]) * t))
            return (r, g, b)
    return stops[-1][1]


class FrozenLakeComparatorApp:
    """Frozen Lake におけるモンテカルロ法と Q-learning の視覚比較アプリケーション。"""

    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Frozen Lake 視覚比較：モンテカルロ法 vs Q-learning")

        self.width = 980
        self.height = 670
        self.screen = pygame.display.set_mode((self.width, self.height))
        # IME（日本語入力・macOS InputMethodKit）との不要な連携を抑止し、直接キー操作を受け付ける
        pygame.key.stop_text_input()
        self.clock = pygame.time.Clock()
        self.fps = 60

        # フォント設定
        self.font_title = load_japanese_font(19)
        self.font_large = load_japanese_font(15)
        self.font_medium = load_japanese_font(13)
        self.font_small = load_japanese_font(12)
        self.font_tiny = load_japanese_font(11)

        # 強化学習のハイパーパラメータ
        self.gamma = 0.90
        self.epsilon = 0.20
        self.alpha = 0.30  # Q-learning の学習率

        # アルゴリズムモード ("MC": モンテカルロ法, "QL": Q-learning)
        self.algo_mode = "MC"
        # 氷の滑り設定 (False: 滑らない決定的な氷, True: Gymnasium標準の滑る氷)
        self.is_slippery = False

        # マップレイアウト設定 (4×4 グリッド)
        self.grid_rows = 4
        self.grid_cols = 4
        self.cell_size = 90
        self.cell_gap = 6
        self.grid_origin_x = 42
        self.grid_origin_y = 164

        # アニメーションフレーム数 (60fps で軽快に観察できる速度)
        self.move_total_frames = 14
        self.pause_total_frames = 5
        self.end_hold_frames = 18

        # クリック可能な UI ボタン領域（draw 時に登録）
        self.ui_buttons: dict[str, pygame.Rect] = {}

        # 環境構築と学習初期化
        self.env = None
        self.desc = None
        self.holes: set[int] = set()
        self.goal_state = 15
        self._rebuild_env_and_reset()

    def _rebuild_env_and_reset(self):
        """Gymnasium の FrozenLake-v1 環境を再構築し、学習データを初期状態に戻す。"""
        if self.env is not None:
            self.env.close()
        self.env = gym.make("FrozenLake-v1", is_slippery=self.is_slippery)
        raw_desc = self.env.unwrapped.desc
        self.desc = [[raw_desc[r, c].decode("utf-8") for c in range(4)] for r in range(4)]
        self.holes = {
            r * 4 + c
            for r in range(4)
            for c in range(4)
            if self.desc[r][c] == "H"
        }
        self.goal_state = 15
        self.reset_learning()

    def switch_algorithm(self, new_mode: str):
        """モンテカルロ法 ('MC') と Q-learning ('QL') を切り替え、学習を初期状態に戻す。"""
        self.algo_mode = new_mode
        self.reset_learning()

    def toggle_algorithm(self):
        """現在のアルゴリズムをもう一方へ切り替え、学習を初期状態に戻す。"""
        new_mode = "QL" if self.algo_mode == "MC" else "MC"
        self.switch_algorithm(new_mode)

    def toggle_slippery(self):
        """氷の滑り（滑らない氷 / 滑る氷）を切り替え、学習を初期状態に戻す。"""
        self.is_slippery = not self.is_slippery
        self._rebuild_env_and_reset()

    def reset_learning(self):
        """学習データ（Qテーブル、訪問回数、エピソード数）をすべて初期状態（0）にリセットする。"""
        self.episode_count = 0
        self.goal_count = 0
        self.recent_outcomes = deque(maxlen=100)

        self.q_table = np.zeros((16, 4), dtype=np.float64)
        self.mc_counts = np.zeros((16, 4), dtype=np.int64)

        # 各マスの更新フラッシュ演出タイマー (0.0 〜 1.0)
        self.cell_flash = np.zeros(16, dtype=np.float64)

        # 右パネル表示用のモニター情報
        algo_label = "モンテカルロ法" if self.algo_mode == "MC" else "Q-learning"
        self.status_message = (
            f"初期状態（{algo_label}）：[Space] で 1 エピソード実行、[F] で +100 エピソード実行します"
        )
        self.status_tone = "INFO"  # "INFO", "UPDATE", "GOAL", "HOLE"

        self.last_ql_step_info = None
        self.last_mc_batch_info = None
        self.last_batch_summary = None

        self._prepare_idle_at_start()

    def _prepare_idle_at_start(self):
        """エージェントをスタートマス S(0) に配置して待機状態にする。"""
        self.current_state = 0
        cx, cy = self.cell_center(0)
        self.agent_x = float(cx)
        self.agent_y = float(cy)

        self.anim_phase = "IDLE"  # "IDLE", "MOVING", "PAUSE", "END_HOLD"
        self.anim_frame = 0
        self.anim_type = "MOVE"  # "MOVE" or "BOUNCE"
        self.anim_start_pos = (self.agent_x, self.agent_y)
        self.anim_target_pos = (self.agent_x, self.agent_y)
        self.anim_bounce_vec = (0.0, 0.0)

        # 現在実行中エピソードの記録
        self.live_trajectory = []  # list of (s, a, ns, r, term, trunc)
        self.replay_queue = None   # [G] キー用の事前サンプリング済みステップ列
        self.pending_step = None   # 現在アニメーション中の (s, a, ns, r, term, trunc)
        self.end_effect = None     # None, "GOAL", "HOLE", "TRUNC"

    def cell_rect(self, state: int) -> pygame.Rect:
        """状態番号 (0〜15) に対応するマスの Rect を返す。"""
        r, c = divmod(state, 4)
        x = self.grid_origin_x + c * (self.cell_size + self.cell_gap)
        y = self.grid_origin_y + r * (self.cell_size + self.cell_gap)
        return pygame.Rect(x, y, self.cell_size, self.cell_size)

    def cell_center(self, state: int) -> tuple[int, int]:
        """状態番号 (0〜15) におけるエージェントの描画中心座標 (x, y) を返す（数値バッジと重ならない下部位置）。"""
        rect = self.cell_rect(state)
        return rect.centerx, rect.y + 66

    def state_value(self, state: int) -> float:
        """その時点での状態 s の推定状態価値 V(s) = max_a Q(s, a) を返す（終端状態は 0.0）。"""
        if state in self.holes or state == self.goal_state:
            return 0.0
        return float(np.max(self.q_table[state]))

    def select_action(self, state: int) -> int:
        """ε-greedy 方策に従って行動 (0:Left, 1:Down, 2:Right, 3:Up) を選択する。"""
        if random.random() < self.epsilon:
            return random.randint(0, 3)
        q_row = self.q_table[state]
        max_q = float(np.max(q_row))
        best_actions = [a for a in range(4) if abs(q_row[a] - max_q) < 1e-12]
        return random.choice(best_actions)

    # =====================================================================
    # 学習更新ロジック（Q-learning の1歩更新 / モンテカルロ法のエピソード終了時一括更新）
    # =====================================================================
    def _apply_qlearning_step_update(self, s: int, a: int, ns: int, r: float, term: bool, trigger_flash: bool = True):
        """Q-learning：1歩進んだ瞬間に、移動先の最大Q値 max_a' Q(s', a') を使って即座に更新する。"""
        old_q = float(self.q_table[s, a])
        next_max_q = 0.0 if term else float(np.max(self.q_table[ns]))
        target = r + self.gamma * next_max_q
        new_q = old_q + self.alpha * (target - old_q)
        self.q_table[s, a] = new_q

        changed = abs(new_q - old_q) > 1e-7
        if trigger_flash:
            self.last_ql_step_info = {
                "s": s,
                "a": a,
                "ns": ns,
                "r": r,
                "term": term,
                "next_max_q": next_max_q,
                "target": target,
                "old_q": old_q,
                "new_q": new_q,
                "changed": changed,
            }
            if changed:
                self.cell_flash[s] = 1.0
        return changed

    def _apply_mc_episode_update(self, trajectory, trigger_flash: bool = True):
        """モンテカルロ法（初回訪問 MC）：エピソード終了後に逆向きに収益 G_t を計算し、一括更新する。"""
        T = len(trajectory)
        returns = [0.0] * T
        g = 0.0
        for t in range(T - 1, -1, -1):
            _, _, _, r, _, _ = trajectory[t]
            g = r + self.gamma * g
            returns[t] = g

        visited_sa = set()
        updated_states = []
        any_changed = False
        sample_updates = []

        for t, (s, a, _, _, _, _) in enumerate(trajectory):
            if (s, a) not in visited_sa:
                visited_sa.add((s, a))
                old_q = float(self.q_table[s, a])
                self.mc_counts[s, a] += 1
                new_q = old_q + (returns[t] - old_q) / self.mc_counts[s, a]
                self.q_table[s, a] = new_q
                if abs(new_q - old_q) > 1e-7 or returns[t] > 0:
                    any_changed = True
                if s not in updated_states:
                    updated_states.append(s)
                sample_updates.append((s, a, returns[t], old_q, new_q))

        if trigger_flash:
            for st in updated_states:
                if any_changed:
                    self.cell_flash[st] = 1.0
            self.last_mc_batch_info = {
                "steps": T,
                "final_r": trajectory[-1][3] if trajectory else 0.0,
                "g0": returns[0] if returns else 0.0,
                "updated_count": len(updated_states),
                "any_changed": any_changed,
                "samples": sample_updates[:4],
            }
        return any_changed

    # =====================================================================
    # エピソード実行（1エピソードアニメーション / +100エピソード高速実行 / 次の更新エピソード再生）
    # =====================================================================
    def start_one_animated_episode(self, precomputed_steps=None, skipped_episodes: int = 0):
        """1エピソードのアニメーション実行を開始する。"""
        if precomputed_steps is None:
            s, _ = self.env.reset()
            self.current_state = int(s)
            self.replay_queue = None
        else:
            self.replay_queue = deque(precomputed_steps)
            self.current_state = int(precomputed_steps[0][0])

        cx, cy = self.cell_center(self.current_state)
        self.agent_x = float(cx)
        self.agent_y = float(cy)
        self.live_trajectory = []
        self.pending_step = None
        self.end_effect = None
        self.last_mc_batch_info = None
        self.last_ql_step_info = None
        self.last_batch_summary = None

        if skipped_episodes > 0:
            prefix = f"（変化のない {skipped_episodes} 回を高速通過）"
        else:
            prefix = ""
        self.status_message = f"{prefix}エピソード #{self.episode_count + 1} 開始：スタート S(0) から移動します"
        self.status_tone = "INFO"

        self._begin_next_animated_step()

    def _begin_next_animated_step(self):
        """現在進行中のエピソードの次の1ステップ移動アニメーションを開始する。"""
        if self.replay_queue is not None:
            if not self.replay_queue:
                self._finalize_animated_episode()
                return
            s, a, ns, r, term, trunc = self.replay_queue.popleft()
        else:
            s = self.current_state
            a = self.select_action(s)
            ns, r, term, trunc, _ = self.env.step(a)
            ns = int(ns)
            r = float(r)

        self.pending_step = (s, a, ns, r, term, trunc)
        start_cx, start_cy = self.cell_center(s)
        target_cx, target_cy = self.cell_center(ns)
        self.anim_start_pos = (float(start_cx), float(start_cy))
        self.anim_target_pos = (float(target_cx), float(target_cy))

        if ns == s:
            self.anim_type = "BOUNCE"
            dx, dy = ACTION_DIRS[a]
            self.anim_bounce_vec = (dx * 22.0, dy * 22.0)
        else:
            self.anim_type = "MOVE"
            self.anim_bounce_vec = (0.0, 0.0)

        self.anim_phase = "MOVING"
        self.anim_frame = 0

        step_no = len(self.live_trajectory) + 1
        if self.algo_mode == "MC":
            self.status_message = (
                f"ステップ {step_no}: 状態 {s} で [{ACTION_NAMES[a]}] を選択 → 状態 {ns} へ"
                f"（モンテカルロ法：終了まで価値は更新しません）"
            )
            self.status_tone = "INFO"
        else:
            self.status_message = (
                f"ステップ {step_no}: 状態 {s} で [{ACTION_NAMES[a]}] を選択 → 状態 {ns} へ移動中..."
            )
            self.status_tone = "INFO"

    def _complete_current_step(self, trigger_flash: bool = True):
        """1ステップの移動完了時の処理（Q-learning ならこの瞬間に Q テーブルを更新！）。"""
        if self.pending_step is None:
            return

        s, a, ns, r, term, trunc = self.pending_step
        self.pending_step = None
        self.live_trajectory.append((s, a, ns, r, term, trunc))
        self.current_state = ns
        cx, cy = self.cell_center(ns)
        self.agent_x = float(cx)
        self.agent_y = float(cy)

        if self.algo_mode == "QL":
            changed = self._apply_qlearning_step_update(s, a, ns, r, term, trigger_flash=trigger_flash)
            if trigger_flash and self.last_ql_step_info is not None:
                info = self.last_ql_step_info
                if changed:
                    self.status_message = (
                        f"★ Q-learning 1歩更新！ 状態 {s} ({ACTION_ARROWS[a]}): "
                        f"Q = {info['old_q']:.3f} → {info['new_q']:.3f} "
                        f"（報酬 {r:+.1f} + γ・maxQ({ns})={self.gamma * info['next_max_q']:.3f} を即座に反映）"
                    )
                    self.status_tone = "UPDATE"

        if term or trunc:
            self._finalize_animated_episode(trigger_flash=trigger_flash)
        else:
            self.anim_phase = "PAUSE"
            self.anim_frame = 0

    def _finalize_animated_episode(self, trigger_flash: bool = True):
        """アニメーション実行していた1エピソードの終了処理。"""
        if not self.live_trajectory:
            self.anim_phase = "IDLE"
            return

        _, _, last_ns, last_r, term, trunc = self.live_trajectory[-1]
        self.episode_count += 1
        reached_goal = bool(term and last_r > 0.0)
        if reached_goal:
            self.goal_count += 1
            self.end_effect = "GOAL"
        elif term and last_ns in self.holes:
            self.end_effect = "HOLE"
        else:
            self.end_effect = "TRUNC"
        self.recent_outcomes.append(1 if reached_goal else 0)

        if self.algo_mode == "MC":
            any_changed = self._apply_mc_episode_update(self.live_trajectory, trigger_flash=trigger_flash)
            visited_unique = len({st for st, _, _, _, _, _ in self.live_trajectory})
            if reached_goal:
                g0 = self.last_mc_batch_info["g0"] if self.last_mc_batch_info else 0.0
                self.status_message = (
                    f"★ ゴール到達！ モンテカルロ法：終了時に逆向き計算し、通った {visited_unique} マスを一括更新！"
                    f" (初期収益 G_0 = {g0:.3f})"
                )
                self.status_tone = "GOAL"
            elif self.end_effect == "HOLE":
                if any_changed:
                    self.status_message = (
                        f"穴 H({last_ns}) に落下（報酬 0）：通った {visited_unique} マスに G_t = 0 を記録して平均値を一括更新"
                    )
                else:
                    self.status_message = (
                        f"穴 H({last_ns}) に落下（報酬 0）：まだゴール経験がないため全マスの価値は 0.00 のままです"
                    )
                self.status_tone = "HOLE"
            else:
                self.status_message = f"制限ステップ到達（報酬 0）：通った {visited_unique} マスの平均を更新しました"
                self.status_tone = "INFO"
        else:
            # Q-learning の終了メッセージ
            if reached_goal:
                s_prev, a_prev = self.live_trajectory[-1][0], self.live_trajectory[-1][1]
                self.status_message = (
                    f"★ ゴール到達！ Q-learning：直前のマス {s_prev} ({ACTION_ARROWS[a_prev]}) が報酬 +1.0 で更新されました！"
                )
                self.status_tone = "GOAL"
            elif self.end_effect == "HOLE":
                # 途中で1つでも更新があったかをチェック
                self.status_message = (
                    f"穴 H({last_ns}) に落下（報酬 0）：エピソード終了（途中のステップで行ったバケツリレー更新は保持されます！）"
                )
                self.status_tone = "HOLE"
            else:
                self.status_message = "制限ステップ到達によりエピソード終了"
                self.status_tone = "INFO"

        self.anim_phase = "END_HOLD"
        self.anim_frame = 0

    def finish_current_animation_instantly(self):
        """現在アニメーション中のエピソードの残りステップを一気に完了させる。"""
        if self.anim_phase == "IDLE":
            return
        if self.anim_phase == "END_HOLD":
            self.anim_phase = "IDLE"
            return

        safety = 0
        while self.anim_phase in ("MOVING", "PAUSE") and safety < 200:
            safety += 1
            if self.anim_phase == "MOVING":
                self._complete_current_step(trigger_flash=True)
            elif self.anim_phase == "PAUSE":
                self._begin_next_animated_step()
        if self.anim_phase == "END_HOLD":
            self.anim_phase = "IDLE"

    def run_batch_episodes(self, num_episodes: int = 100):
        """アニメーションを省略して num_episodes 回分のエピソードをまとめて高速実行する。"""
        if self.anim_phase != "IDLE":
            self.finish_current_animation_instantly()

        q_before_batch = self.q_table.copy()
        batch_goals = 0

        for _ in range(num_episodes):
            s, _ = self.env.reset()
            s = int(s)
            traj = []
            done = False
            while not done:
                a = self.select_action(s)
                ns, r, term, trunc, _ = self.env.step(a)
                ns = int(ns)
                r = float(r)
                done = term or trunc
                if self.algo_mode == "QL":
                    self._apply_qlearning_step_update(s, a, ns, r, term, trigger_flash=False)
                traj.append((s, a, ns, r, term, trunc))
                s = ns

            self.episode_count += 1
            reached_goal = bool(traj and traj[-1][4] and traj[-1][3] > 0.0)
            if reached_goal:
                self.goal_count += 1
                batch_goals += 1
            self.recent_outcomes.append(1 if reached_goal else 0)

            if self.algo_mode == "MC":
                self._apply_mc_episode_update(traj, trigger_flash=False)

        # 価値が変化したマスを軽くフラッシュ表示する
        for st in range(16):
            if st not in self.holes and st != self.goal_state:
                if np.max(np.abs(self.q_table[st] - q_before_batch[st])) > 1e-6:
                    self.cell_flash[st] = 0.85

        self._prepare_idle_at_start()
        self.last_mc_batch_info = None
        self.last_ql_step_info = None
        algo_label = "モンテカルロ法" if self.algo_mode == "MC" else "Q-learning"
        lit_cells = sum(
            1 for st in range(16) if st not in self.holes and st != self.goal_state and self.state_value(st) > 1e-5
        )
        self.last_batch_summary = (
            f"直前に +{num_episodes} エピソードまとめて学習（ゴール: {batch_goals} 回 / 色づき: {lit_cells}/11）"
        )
        self.status_message = (
            f"★ +{num_episodes} エピソードまとめて実行完了！（{algo_label} / 今回のゴール到達: {batch_goals} 回 / "
            f"色づいた氷マス: {lit_cells}/11）"
        )
        self.status_tone = "UPDATE"

    def run_next_meaningful_episode_animated(self, max_search: int = 500):
        """価値 Q(s, a) が変化する（またはゴールに到達する）次のエピソードまで進めてアニメーション再生する。"""
        if self.anim_phase != "IDLE":
            self.finish_current_animation_instantly()

        skipped = 0
        for _ in range(max_search):
            q_snap = self.q_table.copy()
            n_snap = self.mc_counts.copy()
            ep_snap = self.episode_count
            goal_snap = self.goal_count
            recent_snap = deque(self.recent_outcomes, maxlen=100)

            s, _ = self.env.reset()
            s = int(s)
            steps_recorded = []
            done = False
            while not done:
                a = self.select_action(s)
                ns, r, term, trunc, _ = self.env.step(a)
                ns = int(ns)
                r = float(r)
                done = term or trunc
                if self.algo_mode == "QL":
                    self._apply_qlearning_step_update(s, a, ns, r, term, trigger_flash=False)
                steps_recorded.append((s, a, ns, r, term, trunc))
                s = ns

            reached_goal = bool(steps_recorded and steps_recorded[-1][4] and steps_recorded[-1][3] > 0.0)
            if self.algo_mode == "MC":
                self._apply_mc_episode_update(steps_recorded, trigger_flash=False)

            q_diff = float(np.max(np.abs(self.q_table - q_snap)))
            if q_diff > 1e-7 or reached_goal:
                # 更新前のスナップショットに戻し、このエピソードを1歩ずつアニメーション再生する！
                self.q_table = q_snap
                self.mc_counts = n_snap
                self.episode_count = ep_snap
                self.goal_count = goal_snap
                self.recent_outcomes = recent_snap
                self.start_one_animated_episode(precomputed_steps=steps_recorded, skipped_episodes=skipped)
                return

            # 価値が全く変化しなかったエピソードはバックグラウンド完了としてカウントを進める
            self.episode_count = ep_snap + 1
            self.recent_outcomes.append(0)
            skipped += 1

        # max_search 回試しても変化がなかった場合は最後のエピソードをそのまま表示
        self._prepare_idle_at_start()
        self.status_message = f"{max_search} エピソード試行しましたがゴールに到達できませんでした（もう一度 [G] または [F] を押してください）"
        self.status_tone = "INFO"

    def update_animation(self):
        """毎フレームのアニメーション座標とフラッシュ減衰を更新する。"""
        # フラッシュ演出の減衰
        self.cell_flash = np.maximum(0.0, self.cell_flash - 0.032)

        if self.anim_phase == "MOVING":
            self.anim_frame += 1
            progress = min(1.0, self.anim_frame / self.move_total_frames)
            # Smoothstep イージング
            t = progress * progress * (3.0 - 2.0 * progress)

            sx, sy = self.anim_start_pos
            tx, ty = self.anim_target_pos
            if self.anim_type == "MOVE":
                self.agent_x = sx + (tx - sx) * t
                self.agent_y = sy + (ty - sy) * t
            else:
                bx, by = self.anim_bounce_vec
                wave = math.sin(math.pi * progress)
                self.agent_x = sx + bx * wave
                self.agent_y = sy + by * wave

            if progress >= 1.0:
                self._complete_current_step(trigger_flash=True)

        elif self.anim_phase == "PAUSE":
            self.anim_frame += 1
            if self.anim_frame >= self.pause_total_frames:
                self._begin_next_animated_step()

        elif self.anim_phase == "END_HOLD":
            self.anim_frame += 1
            if self.anim_frame >= self.end_hold_frames:
                self.anim_phase = "IDLE"

    # =====================================================================
    # 画面描画処理
    # =====================================================================
    def draw(self):
        """ウィンドウ全体を描画する。"""
        self.ui_buttons.clear()
        self.screen.fill((244, 247, 251))

        self._draw_header_and_tabs()
        self._draw_status_banner()
        self._draw_grid_panel()
        self._draw_right_monitor_panel()
        self._draw_bottom_controls()

        pygame.display.flip()

    def _draw_header_and_tabs(self):
        """上部タイトルとアルゴリズム切り替えタブを描画する。"""
        title_surf = self.font_title.render(
            "Frozen Lake 視覚比較：モンテカルロ法 vs Q-learning", True, (15, 23, 42)
        )
        self.screen.blit(title_surf, (28, 14))

        # モンテカルロ法タブ / Q-learning タブ
        mc_rect = pygame.Rect(540, 10, 200, 36)
        ql_rect = pygame.Rect(752, 10, 200, 36)
        self.ui_buttons["TAB_MC"] = mc_rect
        self.ui_buttons["TAB_QL"] = ql_rect

        # Tab 1: MC
        if self.algo_mode == "MC":
            pygame.draw.rect(self.screen, (234, 88, 12), mc_rect, border_radius=8)
            pygame.draw.rect(self.screen, (154, 52, 18), mc_rect, width=2, border_radius=8)
            mc_txt = self.font_medium.render("● [1] モンテカルロ法", True, (255, 255, 255))
        else:
            pygame.draw.rect(self.screen, (255, 255, 255), mc_rect, border_radius=8)
            pygame.draw.rect(self.screen, (203, 213, 225), mc_rect, width=1, border_radius=8)
            mc_txt = self.font_medium.render("○ [1] モンテカルロ法", True, (100, 116, 139))
        self.screen.blit(mc_txt, (mc_rect.centerx - mc_txt.get_width() // 2, mc_rect.centery - mc_txt.get_height() // 2))

        # Tab 2: QL
        if self.algo_mode == "QL":
            pygame.draw.rect(self.screen, (29, 78, 216), ql_rect, border_radius=8)
            pygame.draw.rect(self.screen, (30, 58, 138), ql_rect, width=2, border_radius=8)
            ql_txt = self.font_medium.render("● [2] Q-learning", True, (255, 255, 255))
        else:
            pygame.draw.rect(self.screen, (255, 255, 255), ql_rect, border_radius=8)
            pygame.draw.rect(self.screen, (203, 213, 225), ql_rect, width=1, border_radius=8)
            ql_txt = self.font_medium.render("○ [2] Q-learning", True, (100, 116, 139))
        self.screen.blit(ql_txt, (ql_rect.centerx - ql_txt.get_width() // 2, ql_rect.centery - ql_txt.get_height() // 2))

    def _draw_status_banner(self):
        """エピソード統計とリアルタイムステータスバーを描画する。"""
        banner = pygame.Rect(28, 54, 924, 62)
        pygame.draw.rect(self.screen, (255, 255, 255), banner, border_radius=8)
        border_col = (251, 146, 60) if self.algo_mode == "MC" else (96, 165, 250)
        pygame.draw.rect(self.screen, border_col, banner, width=2, border_radius=8)

        recent_rate = (
            f"{(sum(self.recent_outcomes) / len(self.recent_outcomes) * 100.0):.0f}%"
            if self.recent_outcomes
            else "-"
        )
        slip_str = "滑る氷 (確率1/3)" if self.is_slippery else "滑らない氷 (決定的)"
        param_str = f"γ={self.gamma:.2f}, ε={self.epsilon:.2f}" + (
            f", α={self.alpha:.2f}" if self.algo_mode == "QL" else ""
        )
        line1 = (
            f"エピソード数: {self.episode_count} 回  ｜  "
            f"ゴール到達: {self.goal_count} 回 (直近成功率: {recent_rate})  ｜  "
            f"氷 [S]: {slip_str}  ｜  {param_str}"
        )
        t1 = self.font_medium.render(line1, True, (30, 41, 59))
        self.screen.blit(t1, (banner.x + 14, banner.y + 9))

        tone_colors = {
            "INFO": (71, 85, 105),
            "UPDATE": (21, 128, 61),
            "GOAL": (194, 65, 12),
            "HOLE": (185, 28, 28),
        }
        msg_col = tone_colors.get(self.status_tone, (71, 85, 105))
        t2 = self.font_small.render(self.status_message, True, msg_col)
        self.screen.blit(t2, (banner.x + 14, banner.y + 35))

    def _draw_direction_arrow_icon(self, cx: int, cy: int, action: int, color: tuple[int, int, int]):
        """フォント依存のない美しいベクター矢印アイコン (0:Left, 1:Down, 2:Right, 3:Up) を描画する。"""
        if action == 0:  # Left
            pygame.draw.line(self.screen, color, (cx + 5, cy), (cx - 3, cy), 2)
            pygame.draw.polygon(self.screen, color, [(cx - 6, cy), (cx - 1, cy - 4), (cx - 1, cy + 4)])
        elif action == 1:  # Down
            pygame.draw.line(self.screen, color, (cx, cy - 5), (cx, cy + 3), 2)
            pygame.draw.polygon(self.screen, color, [(cx, cy + 6), (cx - 4, cy + 1), (cx + 4, cy + 1)])
        elif action == 2:  # Right
            pygame.draw.line(self.screen, color, (cx - 5, cy), (cx + 3, cy), 2)
            pygame.draw.polygon(self.screen, color, [(cx + 6, cy), (cx + 1, cy - 4), (cx + 1, cy + 4)])
        elif action == 3:  # Up
            pygame.draw.line(self.screen, color, (cx, cy + 5), (cx, cy - 3), 2)
            pygame.draw.polygon(self.screen, color, [(cx, cy - 6), (cx - 4, cy - 1), (cx + 4, cy - 1)])

    def _draw_grid_panel(self):
        """左側の 4×4 Frozen Lake グリッドと状態価値ヒートマップ・カラーバーを描画する。"""
        card = pygame.Rect(28, 126, 514, 432)
        pygame.draw.rect(self.screen, (255, 255, 255), card, border_radius=10)
        pygame.draw.rect(self.screen, (203, 213, 225), card, width=2, border_radius=10)

        hdr = self.font_large.render("氷の湖 (4×4) と状態価値 V(s) ヒートマップ", True, (15, 23, 42))
        self.screen.blit(hdr, (card.x + 14, card.y + 10))
        sub = self.font_tiny.render("V(s) = max_a Q(s, a)", True, (100, 116, 139))
        self.screen.blit(sub, (card.right - sub.get_width() - 16, card.y + 14))

        # モンテカルロ法の移動中履歴（足跡ハイライト用）
        visited_in_current_ep = {st for st, _, _, _, _, _ in self.live_trajectory}

        # 4×4 マスの描画
        for state in range(16):
            rect = self.cell_rect(state)
            r, c = divmod(state, 4)
            tile_type = self.desc[r][c]

            if tile_type == "H":
                # 穴 (Hole) マス：上部にラベル、下部に氷の穴を描画して重ならないようにする
                pygame.draw.rect(self.screen, (30, 58, 95), rect, border_radius=8)
                pygame.draw.rect(self.screen, (15, 23, 42), rect, width=2, border_radius=8)

                idx_t = self.font_tiny.render(f"{state}", True, (148, 163, 184))
                self.screen.blit(idx_t, (rect.x + 6, rect.y + 4))
                h_t = self.font_medium.render("H (穴)", True, (226, 232, 240))
                self.screen.blit(h_t, (rect.centerx - h_t.get_width() // 2, rect.y + 18))
                r_t = self.font_tiny.render("報酬 0", True, (147, 197, 253))
                self.screen.blit(r_t, (rect.right - r_t.get_width() - 6, rect.y + 4))

                # 穴の水面（エージェントの落下位置 rect.y + 66 に合わせる）
                pygame.draw.ellipse(
                    self.screen, (12, 26, 52), pygame.Rect(rect.centerx - 24, rect.y + 48, 48, 30)
                )
                pygame.draw.ellipse(
                    self.screen, (96, 165, 250), pygame.Rect(rect.centerx - 24, rect.y + 48, 48, 30), width=1
                )

            elif tile_type == "G":
                # ゴール (Goal) マス
                pygame.draw.rect(self.screen, (236, 253, 245), rect, border_radius=8)
                pygame.draw.rect(self.screen, (22, 163, 74), rect, width=3, border_radius=8)

                idx_t = self.font_tiny.render(f"{state}", True, (21, 128, 61))
                self.screen.blit(idx_t, (rect.x + 6, rect.y + 4))
                r_t = self.font_tiny.render("+1.0", True, (21, 128, 61))
                self.screen.blit(r_t, (rect.right - r_t.get_width() - 6, rect.y + 4))

                g_t = self.font_medium.render("G ★ GOAL", True, (21, 128, 61))
                self.screen.blit(g_t, (rect.centerx - g_t.get_width() // 2, rect.y + 24))
                pygame.draw.circle(self.screen, (187, 247, 208), (rect.centerx, rect.y + 66), 16)
                pygame.draw.circle(self.screen, (22, 163, 74), (rect.centerx, rect.y + 66), 16, width=1)

            else:
                # S (スタート) または F (凍った湖面)：状態価値ヒートマップ表示
                v_val = self.state_value(state)
                bg_col = value_to_heatmap_color(v_val)
                pygame.draw.rect(self.screen, bg_col, rect, border_radius=8)

                # MC でエピソード実行中に通過済みのマスには「記録中」の枠を表示
                if self.algo_mode == "MC" and self.anim_phase in ("MOVING", "PAUSE") and state in visited_in_current_ep:
                    pygame.draw.rect(self.screen, (245, 158, 11), rect, width=2, border_radius=8)
                else:
                    border_c = (148, 163, 184) if v_val <= 1e-5 else (180, 83, 9)
                    pygame.draw.rect(self.screen, border_c, rect, width=1, border_radius=8)

                # 更新フラッシュ演出リング
                flash = float(self.cell_flash[state])
                if flash > 0.02:
                    ring_col = (22, 163, 74) if self.algo_mode == "QL" else (234, 88, 12)
                    pygame.draw.rect(self.screen, ring_col, rect.inflate(4, 4), width=4, border_radius=10)

                # 状態ラベル (左上)
                dark_bg = v_val >= 0.68
                label_col = (255, 255, 255) if dark_bg else (51, 65, 85)
                lbl_str = "S (0)" if tile_type == "S" else f"{state}"
                lbl_surf = self.font_tiny.render(lbl_str, True, label_col)
                self.screen.blit(lbl_surf, (rect.x + 6, rect.y + 4))

                # 推奨行動のベクター矢印バッジ (右上：エージェントと重ならない)
                q_row = self.q_table[state]
                max_q = float(np.max(q_row))
                if max_q > 1e-6:
                    best_a = int(np.argmax(q_row))
                    badge = pygame.Rect(rect.right - 22, rect.y + 4, 17, 15)
                    pygame.draw.rect(self.screen, (255, 255, 255), badge, border_radius=4)
                    self._draw_direction_arrow_icon(badge.centerx, badge.centery, best_a, (180, 83, 9))

                # 状態価値 V(s) の数値バッジ (上中央：エージェント位置 y+66 と絶対に重ならない)
                pill_rect = pygame.Rect(rect.x + 9, rect.y + 22, rect.width - 18, 24)
                pill_bg = (255, 255, 255) if not dark_bg else (255, 250, 245)
                pygame.draw.rect(self.screen, pill_bg, pill_rect, border_radius=5)
                v_text_col = (15, 23, 42) if v_val > 1e-5 else (100, 116, 139)
                v_surf = self.font_medium.render(f"{v_val:.2f}", True, v_text_col)
                self.screen.blit(
                    v_surf,
                    (pill_rect.centerx - v_surf.get_width() // 2, pill_rect.centery - v_surf.get_height() // 2),
                )

                # 下部スペース（エージェントがいないときは推奨方向または「未学習」を控えめに表示）
                if max_q <= 1e-6:
                    arr_surf = self.font_tiny.render("未学習", True, (148, 163, 184))
                    self.screen.blit(arr_surf, (rect.centerx - arr_surf.get_width() // 2, rect.y + 58))

        # 現在のエピソードの移動軌跡ライン
        if self.live_trajectory:
            pts = [self.cell_center(self.live_trajectory[0][0])]
            for _, _, ns, _, _, _ in self.live_trajectory:
                pts.append(self.cell_center(ns))
            if len(pts) >= 2:
                line_col = (234, 88, 12) if self.algo_mode == "MC" else (37, 99, 235)
                pygame.draw.lines(self.screen, line_col, False, pts, width=3)

        # エージェント (円アイコン：マスの下部 y+66 を移動するため V(s) の数値を隠さない)
        ax, ay = int(round(self.agent_x)), int(round(self.agent_y))
        if self.anim_phase == "END_HOLD" and self.end_effect == "HOLE":
            pygame.draw.circle(self.screen, (147, 197, 253), (ax, ay), 20, width=3)
            pygame.draw.circle(self.screen, (59, 130, 246), (ax, ay), 11)
        elif self.anim_phase == "END_HOLD" and self.end_effect == "GOAL":
            pygame.draw.circle(self.screen, (250, 204, 21), (ax, ay), 20)
            pygame.draw.circle(self.screen, (22, 163, 74), (ax, ay), 14)
            ai_t = self.font_tiny.render("★", True, (255, 255, 255))
            self.screen.blit(ai_t, (ax - ai_t.get_width() // 2, ay - ai_t.get_height() // 2))
        else:
            pygame.draw.circle(self.screen, (255, 255, 255), (ax, ay), 16)
            agent_fill = (234, 88, 12) if self.algo_mode == "MC" else (29, 78, 216)
            pygame.draw.circle(self.screen, agent_fill, (ax, ay), 13)
            ai_t = self.font_tiny.render("AI", True, (255, 255, 255))
            self.screen.blit(ai_t, (ax - ai_t.get_width() // 2, ay - ai_t.get_height() // 2))

        # 右端のカラーバー（状態価値 0.00 〜 1.00 の凡例）
        bar_x = 452
        bar_y = 180
        bar_w = 20
        bar_h = 330
        cb_title = self.font_tiny.render("価値 V(s)", True, (51, 65, 85))
        self.screen.blit(cb_title, (bar_x - 4, bar_y - 18))

        steps_bar = 110
        strip_h = bar_h / steps_bar
        for i in range(steps_bar):
            v_sample = 1.0 - (i / (steps_bar - 1))
            col = value_to_heatmap_color(v_sample)
            ry = int(round(bar_y + i * strip_h))
            rh = int(math.ceil(strip_h)) + 1
            pygame.draw.rect(self.screen, col, pygame.Rect(bar_x, ry, bar_w, rh))
        pygame.draw.rect(self.screen, (148, 163, 184), pygame.Rect(bar_x, bar_y, bar_w, bar_h), width=1)

        for tick_v in [1.0, 0.75, 0.5, 0.25, 0.0]:
            ty = int(round(bar_y + (1.0 - tick_v) * bar_h))
            pygame.draw.line(self.screen, (100, 116, 139), (bar_x + bar_w, ty), (bar_x + bar_w + 5, ty), 1)
            lbl = "0 (氷)" if tick_v == 0.0 else f"{tick_v:.2f}"
            t_surf = self.font_tiny.render(lbl, True, (71, 85, 105))
            self.screen.blit(t_surf, (bar_x + bar_w + 8, ty - t_surf.get_height() // 2))

    def _draw_right_monitor_panel(self):
        """右側のアルゴリズム解説＆リアルタイム更新モニターパネルを描画する。"""
        px = 556
        pw = 396

        # 1. 上段カード：現在のアルゴリズムの特徴
        card_a = pygame.Rect(px, 126, pw, 112)
        if self.algo_mode == "MC":
            pygame.draw.rect(self.screen, (255, 247, 237), card_a, border_radius=10)
            pygame.draw.rect(self.screen, (251, 146, 60), card_a, width=2, border_radius=10)
            h_col = (154, 52, 18)
            h_txt = "【モンテカルロ法】エピソード終了時に一括更新"
            b1 = "・移動中はヒートマップを更新せず、履歴だけを記録する"
            b2 = "・終了した瞬間に逆向きに収益 G_t を計算し平均を更新"
            b3 = "・1回ゴールすると「そのとき通った道全体」が一気に色づく"
        else:
            pygame.draw.rect(self.screen, (239, 246, 255), card_a, border_radius=10)
            pygame.draw.rect(self.screen, (96, 165, 250), card_a, width=2, border_radius=10)
            h_col = (30, 58, 138)
            h_txt = "【Q-learning】1歩進むたびにバケツリレー更新"
            b1 = "・1歩動くたび移動先の最大価値 max Q(s') から即座に更新"
            b2 = "・途中で穴に落ちても、それ以前のステップの学習は残る"
            b3 = "・ゴールの隣から1マスずつ波紋のように価値が広がっていく"

        self.screen.blit(self.font_medium.render(h_txt, True, h_col), (card_a.x + 12, card_a.y + 10))
        self.screen.blit(self.font_small.render(b1, True, (51, 65, 85)), (card_a.x + 14, card_a.y + 38))
        self.screen.blit(self.font_small.render(b2, True, (51, 65, 85)), (card_a.x + 14, card_a.y + 61))
        self.screen.blit(self.font_small.render(b3, True, h_col), (card_a.x + 14, card_a.y + 84))

        # 2. 中段カード：リアルタイム更新モニター
        card_b = pygame.Rect(px, 248, pw, 190)
        pygame.draw.rect(self.screen, (255, 255, 255), card_b, border_radius=10)
        pygame.draw.rect(self.screen, (203, 213, 225), card_b, width=2, border_radius=10)

        if self.algo_mode == "MC":
            title_b = self.font_medium.render("リアルタイム観察：エピソード履歴と一括更新", True, (154, 52, 18))
            self.screen.blit(title_b, (card_b.x + 12, card_b.y + 10))

            # 通過ルートの文字列化
            if not self.live_trajectory:
                trail_lines = ["まだエピソードが実行されていません"]
            else:
                tokens = [f"{s}{ACTION_ARROWS[a]}" for s, a, _, _, _, _ in self.live_trajectory]
                last_ns = self.live_trajectory[-1][2]
                tokens.append(f"[{last_ns}]")
                # 1行あたり最大7トークンずつ折り返し表示（最大2行）
                line_a = " → ".join(tokens[:7])
                if len(tokens) > 14:
                    line_b = " → ".join(tokens[7:13]) + f" → ... → {tokens[-1]}"
                elif len(tokens) > 7:
                    line_b = " → ".join(tokens[7:14])
                else:
                    line_b = ""
                trail_lines = [line_a] + ([line_b] if line_b else [])

            self.screen.blit(
                self.font_tiny.render(f"記録中の経路（ステップ数: {len(self.live_trajectory)}）:", True, (100, 116, 139)),
                (card_b.x + 14, card_b.y + 36),
            )
            for idx, tl in enumerate(trail_lines):
                self.screen.blit(self.font_small.render(tl, True, (30, 41, 59)), (card_b.x + 16, card_b.y + 54 + idx * 20))

            box_y = card_b.y + 100
            status_box = pygame.Rect(card_b.x + 12, box_y, card_b.width - 24, 78)
            if self.anim_phase in ("MOVING", "PAUSE"):
                pygame.draw.rect(self.screen, (254, 249, 195), status_box, border_radius=8)
                pygame.draw.rect(self.screen, (234, 179, 8), status_box, width=1, border_radius=8)
                self.screen.blit(
                    self.font_medium.render("【進行中】エピソード終了まで更新待機中", True, (161, 98, 7)),
                    (status_box.x + 12, status_box.y + 12),
                )
                self.screen.blit(
                    self.font_tiny.render("終端に到達するまでヒートマップの色・数値は変化しません", True, (113, 63, 18)),
                    (status_box.x + 12, status_box.y + 42),
                )
            elif self.last_mc_batch_info is not None:
                info = self.last_mc_batch_info
                is_g = info["final_r"] > 0
                bg = (255, 237, 213) if is_g else (241, 245, 249)
                bd = (234, 88, 12) if is_g else (148, 163, 184)
                pygame.draw.rect(self.screen, bg, status_box, border_radius=8)
                pygame.draw.rect(self.screen, bd, status_box, width=1, border_radius=8)
                head = (
                    f"★ 終了時に通った {info['updated_count']} マスを一括更新！(G_0={info['g0']:.3f})"
                    if is_g
                    else f"終了時に通った {info['updated_count']} マスを G_t=0.00 で平均更新"
                )
                self.screen.blit(
                    self.font_small.render(head, True, (154, 52, 18) if is_g else (51, 65, 85)),
                    (status_box.x + 10, status_box.y + 10),
                )
                if info["samples"]:
                    ex_strs = [f"Q({s},{ACTION_ARROWS[a]}):{oq:.2f}→{nq:.2f}" for s, a, _, oq, nq in info["samples"][:2]]
                    self.screen.blit(
                        self.font_tiny.render("更新例: " + " / ".join(ex_strs), True, (71, 85, 105)),
                        (status_box.x + 10, status_box.y + 36),
                    )
                    if len(info["samples"]) > 2:
                        ex_strs2 = [f"Q({s},{ACTION_ARROWS[a]}):{oq:.2f}→{nq:.2f}" for s, a, _, oq, nq in info["samples"][2:4]]
                        self.screen.blit(
                            self.font_tiny.render("        " + " / ".join(ex_strs2), True, (71, 85, 105)),
                            (status_box.x + 10, status_box.y + 54),
                        )
            else:
                pygame.draw.rect(self.screen, (248, 250, 252), status_box, border_radius=8)
                pygame.draw.rect(self.screen, (203, 213, 225), status_box, width=1, border_radius=8)
                msg_idle = self.last_batch_summary or "[Space] または [G] で1エピソードの動きを観察しよう"
                self.screen.blit(
                    self.font_tiny.render(msg_idle, True, (71, 85, 105)),
                    (status_box.x + 10, status_box.y + 32),
                )

        else:
            # Q-learning の1歩更新モニター
            title_b = self.font_medium.render("リアルタイム観察：直前の1歩のバケツリレー更新", True, (30, 58, 138))
            self.screen.blit(title_b, (card_b.x + 12, card_b.y + 10))

            if self.last_ql_step_info is None:
                status_box = pygame.Rect(card_b.x + 12, card_b.y + 42, card_b.width - 24, 134)
                pygame.draw.rect(self.screen, (248, 250, 252), status_box, border_radius=8)
                pygame.draw.rect(self.screen, (203, 213, 225), status_box, width=1, border_radius=8)
                if self.last_batch_summary:
                    self.screen.blit(
                        self.font_tiny.render(self.last_batch_summary, True, (30, 58, 138)),
                        (status_box.x + 12, status_box.y + 34),
                    )
                    self.screen.blit(
                        self.font_small.render("[Space] を押すと、現在のヒートマップの上を歩く", True, (71, 85, 105)),
                        (status_box.x + 12, status_box.y + 64),
                    )
                    self.screen.blit(
                        self.font_small.render("1歩ごとの更新プロセスを観察できます。", True, (71, 85, 105)),
                        (status_box.x + 12, status_box.y + 88),
                    )
                else:
                    self.screen.blit(
                        self.font_small.render("[Space] または [G] キーを押すと、1歩進むごとの", True, (100, 116, 139)),
                        (status_box.x + 16, status_box.y + 42),
                    )
                    self.screen.blit(
                        self.font_small.render("リアルタイム更新計算がここに表示されます。", True, (100, 116, 139)),
                        (status_box.x + 16, status_box.y + 68),
                    )
            else:
                info = self.last_ql_step_info
                trans_str = f"遷移: 状態 {info['s']}  ──[ {ACTION_NAMES[info['a']]} ]──→  次状態 {info['ns']}"
                self.screen.blit(self.font_medium.render(trans_str, True, (15, 23, 42)), (card_b.x + 14, card_b.y + 38))

                detail_box = pygame.Rect(card_b.x + 12, card_b.y + 66, card_b.width - 24, 112)
                bg = (240, 253, 244) if info["changed"] else (248, 250, 252)
                bd = (22, 163, 74) if info["changed"] else (203, 213, 225)
                pygame.draw.rect(self.screen, bg, detail_box, border_radius=8)
                pygame.draw.rect(self.screen, bd, detail_box, width=2 if info["changed"] else 1, border_radius=8)

                r_line = f"① 直後の報酬 r              :  {info['r']:+.2f}"
                if info["term"]:
                    m_line = f"② 移動先は終端状態          :  max Q({info['ns']}) = 0.000"
                else:
                    m_line = (
                        f"② 移動先の最高見込み γ·maxQ :  "
                        f"{self.gamma:.2f} × {info['next_max_q']:.3f} = {self.gamma * info['next_max_q']:.3f}"
                    )
                q_col = (21, 128, 61) if info["changed"] else (71, 85, 105)
                tag = " ★即更新!" if info["changed"] else " (変化なし)"
                u_line = f"③ Q({info['s']}, {ACTION_ARROWS[info['a']]}) :  {info['old_q']:.3f}  ──→  {info['new_q']:.3f}{tag}"

                self.screen.blit(self.font_small.render(r_line, True, (51, 65, 85)), (detail_box.x + 12, detail_box.y + 12))
                self.screen.blit(self.font_small.render(m_line, True, (51, 65, 85)), (detail_box.x + 12, detail_box.y + 42))
                self.screen.blit(self.font_medium.render(u_line, True, q_col), (detail_box.x + 12, detail_box.y + 74))

        # 3. 下段カード：ヒートマップの広がりサマリー
        card_c = pygame.Rect(px, 448, pw, 110)
        pygame.draw.rect(self.screen, (255, 255, 255), card_c, border_radius=10)
        pygame.draw.rect(self.screen, (203, 213, 225), card_c, width=2, border_radius=10)

        lit_count = sum(
            1 for st in range(16) if st not in self.holes and st != self.goal_state and self.state_value(st) > 1e-5
        )
        self.screen.blit(
            self.font_medium.render(f"価値が広がった氷マス数 (V > 0):  {lit_count} / 11 マス", True, (15, 23, 42)),
            (card_c.x + 14, card_c.y + 10),
        )

        # 進捗バー
        pbar_bg = pygame.Rect(card_c.x + 14, card_c.y + 35, card_c.width - 28, 12)
        pygame.draw.rect(self.screen, (226, 232, 240), pbar_bg, border_radius=6)
        fill_w = int(round(pbar_bg.width * (lit_count / 11.0)))
        if fill_w > 0:
            p_col = (234, 88, 12) if self.algo_mode == "MC" else (37, 99, 235)
            pygame.draw.rect(self.screen, p_col, pygame.Rect(pbar_bg.x, pbar_bg.y, fill_w, 12), border_radius=6)

        v_start = self.state_value(0)
        v_near_goal = self.state_value(14)
        opt_s = "0.59" if not self.is_slippery else "0.07"
        opt_14 = "1.00" if not self.is_slippery else "0.64"
        s_line = f"スタート S(0) の価値: V(0) = {v_start:.2f} （最適理論値 V* ≈ {opt_s}）"
        g_line = f"ゴール隣 (14) の価値: V(14) = {v_near_goal:.2f} （最適理論値 V* ≈ {opt_14}）"
        self.screen.blit(self.font_small.render(s_line, True, (51, 65, 85)), (card_c.x + 14, card_c.y + 56))
        self.screen.blit(self.font_small.render(g_line, True, (51, 65, 85)), (card_c.x + 14, card_c.y + 80))

    def _draw_bottom_controls(self):
        """下部のキーボード＆クリック操作パネルを描画する。"""
        panel = pygame.Rect(28, 568, 924, 90)
        pygame.draw.rect(self.screen, (238, 242, 255), panel, border_radius=10)
        pygame.draw.rect(self.screen, (165, 180, 252), panel, width=2, border_radius=10)

        btn_specs = [
            ("BTN_STEP", "[Space] 1エピソード", 160, (29, 78, 216), (255, 255, 255)),
            ("BTN_FAST", "[F] +100エピソード", 158, (21, 128, 61), (255, 255, 255)),
            ("BTN_NEXT_UPD", "[G] 次の更新を再生", 162, (180, 83, 9), (255, 255, 255)),
            ("BTN_MODE", "[M] 手法切替(初期化)", 168, (255, 255, 255), (30, 41, 59)),
            ("BTN_SLIP", "[S] 氷の滑り切替", 132, (255, 255, 255), (30, 41, 59)),
            ("BTN_RESET", "[R] リセット", 94, (255, 255, 255), (185, 28, 28)),
        ]

        bx = panel.x + 10
        by = panel.y + 10
        bh = 38
        for key, label, bw, bg_col, fg_col in btn_specs:
            rect = pygame.Rect(bx, by, bw, bh)
            self.ui_buttons[key] = rect
            pygame.draw.rect(self.screen, bg_col, rect, border_radius=7)
            border_c = (30, 58, 138) if bg_col != (255, 255, 255) else (148, 163, 184)
            pygame.draw.rect(self.screen, border_c, rect, width=1, border_radius=7)
            t_surf = self.font_small.render(label, True, fg_col)
            self.screen.blit(t_surf, (rect.centerx - t_surf.get_width() // 2, rect.centery - t_surf.get_height() // 2))
            bx += bw + 8

        note = (
            "操作ガイド：[Space] 次の1エピソードをアニメ実行 ｜ [F] 100エピソードまとめて実行 ｜ "
            "[1] モンテカルロ法 / [2] Q-learning（切替時は学習が初期状態に戻ります）"
        )
        n_surf = self.font_tiny.render(note, True, (55, 65, 81))
        self.screen.blit(n_surf, (panel.x + 14, panel.y + 58))

    # =====================================================================
    # イベント処理とメインループ
    # =====================================================================
    def handle_action_command(self, cmd: str):
        """キーボードまたは画面ボタンから発行された操作コマンドを実行する。"""
        if cmd == "STEP":
            if self.anim_phase == "IDLE":
                self.start_one_animated_episode()
            else:
                self.finish_current_animation_instantly()
        elif cmd == "FAST_100":
            self.run_batch_episodes(100)
        elif cmd == "NEXT_MEANINGFUL":
            self.run_next_meaningful_episode_animated()
        elif cmd == "SET_MC":
            if self.algo_mode != "MC":
                self.switch_algorithm("MC")
            else:
                self.reset_learning()
        elif cmd == "SET_QL":
            if self.algo_mode != "QL":
                self.switch_algorithm("QL")
            else:
                self.reset_learning()
        elif cmd == "TOGGLE_MODE":
            self.toggle_algorithm()
        elif cmd == "TOGGLE_SLIP":
            self.toggle_slippery()
        elif cmd == "RESET":
            self.reset_learning()

    def run(self):
        """メインループ。"""
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif hasattr(pygame, "WINDOWFOCUSGAINED") and event.type == pygame.WINDOWFOCUSGAINED:
                    pygame.key.stop_text_input()
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key in (pygame.K_SPACE, pygame.K_RETURN):
                        self.handle_action_command("STEP")
                    elif event.key == pygame.K_f:
                        self.handle_action_command("FAST_100")
                    elif event.key == pygame.K_g:
                        self.handle_action_command("NEXT_MEANINGFUL")
                    elif event.key == pygame.K_1:
                        self.handle_action_command("SET_MC")
                    elif event.key == pygame.K_2:
                        self.handle_action_command("SET_QL")
                    elif event.key in (pygame.K_m, pygame.K_TAB):
                        self.handle_action_command("TOGGLE_MODE")
                    elif event.key == pygame.K_s:
                        self.handle_action_command("TOGGLE_SLIP")
                    elif event.key == pygame.K_r:
                        self.handle_action_command("RESET")
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    mx, my = event.pos
                    if "TAB_MC" in self.ui_buttons and self.ui_buttons["TAB_MC"].collidepoint(mx, my):
                        self.handle_action_command("SET_MC")
                    elif "TAB_QL" in self.ui_buttons and self.ui_buttons["TAB_QL"].collidepoint(mx, my):
                        self.handle_action_command("SET_QL")
                    elif "BTN_STEP" in self.ui_buttons and self.ui_buttons["BTN_STEP"].collidepoint(mx, my):
                        self.handle_action_command("STEP")
                    elif "BTN_FAST" in self.ui_buttons and self.ui_buttons["BTN_FAST"].collidepoint(mx, my):
                        self.handle_action_command("FAST_100")
                    elif "BTN_NEXT_UPD" in self.ui_buttons and self.ui_buttons["BTN_NEXT_UPD"].collidepoint(mx, my):
                        self.handle_action_command("NEXT_MEANINGFUL")
                    elif "BTN_MODE" in self.ui_buttons and self.ui_buttons["BTN_MODE"].collidepoint(mx, my):
                        self.handle_action_command("TOGGLE_MODE")
                    elif "BTN_SLIP" in self.ui_buttons and self.ui_buttons["BTN_SLIP"].collidepoint(mx, my):
                        self.handle_action_command("TOGGLE_SLIP")
                    elif "BTN_RESET" in self.ui_buttons and self.ui_buttons["BTN_RESET"].collidepoint(mx, my):
                        self.handle_action_command("RESET")

            self.update_animation()
            self.draw()
            self.clock.tick(self.fps)

        if self.env is not None:
            self.env.close()
        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    app = FrozenLakeComparatorApp()
    app.run()
