"""ball_catch_env.py

第10回で作成した「斜めボールキャッチ」ゲーム（ball_catch_game.py）を、
Gymnasium の標準環境クラス（gymnasium.Env）としてラップした環境と動作確認テスト。

※ 第10回の ball_catch_game.py と同じフォルダに保存して実行してください。

直接実行（python ball_catch_env.py / python3 ball_catch_env.py）すると、以下を実行します：
  1. Gymnasium 公式の環境チェッカー（check_env）による規格チェック
  2. ランダム方策エージェントによる 100 エピソードの動作テストとベースライン成績の集計
  3. Pygame ウィンドウでのランダム方策エージェントの実演（2 エピソード）
"""

import random
import sys
import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env
import numpy as np
import pygame

try:
    from ball_catch_game import BallCatchGame, load_japanese_font
except ImportError:
    print(
        "エラー: ball_catch_game.py が見つかりません。\n"
        "第10回で作成した ball_catch_game.py をこのファイルと同じフォルダに置いてから再実行してください。"
    )
    sys.exit(1)


class BallCatchEnv(gym.Env):
    """斜めボールキャッチゲームの Gymnasium 環境クラス。

    - 行動空間 (action_space): Discrete(3)
        0: 左移動, 1: 静止, 2: 右移動
    - 状態空間 (observation_space): Box（5個の正規化された連続値, shape=(5,), float32）
        [0] パッド左端の横位置 (0.0 〜 1.0)
        [1] ボールの X 座標    (0.0 〜 1.0)
        [2] ボールの Y 座標    (0.0 〜 1.0)
        [3] ボールの横速度 vx  (-1.0 〜 1.0)
        [4] ボールの縦速度 vy  (0.0 〜 1.0)
    - 報酬 (reward):
        キャッチ成功: +1.0 / ミス（落下）: -1.0 / その他: 0.0
    - 終了条件:
        terminated: スコア 10 到達（CLEAR）または ライフ 0（GAMEOVER）
        truncated : ステップ数が max_steps（既定 2,000）に到達
    """

    metadata = {
        "render_modes": ["human"],
        "render_fps": BallCatchGame.FPS,
    }

    def __init__(self, render_mode=None, max_steps: int = 2000):
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"未対応の render_mode です: {render_mode}")

        self.render_mode = render_mode
        self.max_steps = max_steps
        self.game = BallCatchGame()

        # 1. 行動空間：0=左移動, 1=静止, 2=右移動 の3択
        self.action_space = spaces.Discrete(3)

        # 2. 状態空間：5次元の正規化された連続値
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, 0.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # Pygame 描画用リソース（render_mode="human" のときのみ初期化）
        self._screen = None
        self._clock = None
        self._fonts = None

    def _get_obs(self) -> np.ndarray:
        """BallCatchGame の内部状態を [0, 1] / [-1, 1] に正規化した float32 配列へ変換する。"""
        paddle_x, ball_x, ball_y, ball_vx, ball_vy = self.game.get_state()
        max_paddle_x = self.game.WIDTH - self.game.PADDLE_WIDTH

        obs = np.array(
            [
                np.clip(paddle_x / max_paddle_x, 0.0, 1.0),
                np.clip(ball_x / self.game.WIDTH, 0.0, 1.0),
                np.clip(ball_y / self.game.HEIGHT, 0.0, 1.0),
                np.clip(ball_vx / self.game.BALL_VX_MAX, -1.0, 1.0),
                np.clip(ball_vy / self.game.BALL_VY_MAX, 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        return obs

    def _get_info(self, event=None) -> dict:
        """補助情報（スコア・残りライフ・状態など）を返す。"""
        return {
            "status": self.game.status,
            "score": self.game.score,
            "lives": self.game.lives,
            "steps": self.game.step_count,
            "event": event,
        }

    def reset(self, seed=None, options=None):
        """環境を初期状態にリセットし、(初期状態, info) を返す。"""
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)

        self.game.reset()
        obs = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self.render()

        return obs, info

    def step(self, action):
        """AI が選んだ行動 action でゲームを1ステップ進める。"""
        _, reward, done, game_info = self.game.step(int(action))

        terminated = bool(done)
        truncated = (not terminated) and (self.game.step_count >= self.max_steps)

        obs = self._get_obs()
        info = self._get_info(event=game_info.get("event"))

        if self.render_mode == "human":
            self.render()

        return obs, float(reward), terminated, truncated, info

    def render(self):
        """現在のゲーム画面を Pygame ウィンドウに描画する。"""
        if self.render_mode != "human":
            return

        if self._screen is None:
            pygame.init()
            self._screen = pygame.display.set_mode((BallCatchGame.WIDTH, BallCatchGame.HEIGHT))
            pygame.display.set_caption("BallCatchEnv（Gymnasium 環境・AI テスト）")
            self._clock = pygame.time.Clock()
            self._fonts = {
                "large": load_japanese_font(32),
                "medium": load_japanese_font(18),
                "small": load_japanese_font(13),
            }

        # ウィンドウの応答を維持し、閉じるボタン / ESC キーで終了できるようにする
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (
                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            ):
                self.close()
                sys.exit(0)

        self.game.draw(self._screen, self._fonts)
        pygame.display.flip()
        self._clock.tick(self.metadata["render_fps"])

    def close(self):
        """Pygame ウィンドウが開いていれば安全に閉じる。"""
        if self._screen is not None:
            pygame.quit()
            self._screen = None
            self._clock = None
            self._fonts = None


def run_random_test(num_episodes: int = 100, seed: int = 42):
    """環境チェックとランダム方策による動作テストを実行する。"""
    print("=" * 64)
    print("  BallCatchEnv 動作テスト（Gymnasium 環境化の確認）")
    print("=" * 64)

    # 1. Gymnasium 公式の環境チェッカーで規格適合を確認
    env = BallCatchEnv(render_mode=None)
    print(f"action_space      : {env.action_space}")
    print(f"observation_space : {env.observation_space}")
    check_env(env, skip_render_check=True)
    print("[OK] Gymnasium check_env() をエラーなしで通過しました！")

    # 2. ランダム方策で num_episodes 回実行し、ベースライン成績を集計
    env.action_space.seed(seed)
    rewards_list = []
    steps_list = []
    scores_list = []
    clear_count = 0

    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed + ep)
        assert env.observation_space.contains(obs), f"初期状態が範囲外です: {obs}"

        total_reward = 0.0
        done = False

        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            assert env.observation_space.contains(obs), f"状態が範囲外です: {obs}"
            total_reward += reward
            done = terminated or truncated

        rewards_list.append(total_reward)
        steps_list.append(info["steps"])
        scores_list.append(info["score"])
        if info["status"] == "CLEAR":
            clear_count += 1

    env.close()

    print(f"\n--- ランダム方策による {num_episodes} エピソードテスト結果 ---")
    print(f"  完走エピソード数   : {num_episodes} / {num_episodes} 回（エラーなし）")
    print(f"  平均総報酬         : {np.mean(rewards_list):+.2f}")
    print(f"  平均維持ステップ数 : {np.mean(steps_list):.1f} ステップ")
    print(f"  平均キャッチ数     : {np.mean(scores_list):.2f} 個 / {BallCatchGame.CLEAR_SCORE} 個")
    print(f"  クリア回数（率）   : {clear_count} 回 ({clear_count / num_episodes * 100:.1f}%)")
    print("-" * 64)


def run_visual_demo(num_episodes: int = 2):
    """ランダム方策エージェントの動きを Pygame ウィンドウで実演する。"""
    print(f"\nPygame ウィンドウでランダム方策の動きを {num_episodes} エピソード実演します...")
    print("（途中で終了したい場合は ESC キーまたはウィンドウの閉じるボタンを押してください）")

    env = BallCatchEnv(render_mode="human")
    try:
        for ep in range(1, num_episodes + 1):
            _, _ = env.reset(seed=100 + ep)
            done = False
            total_reward = 0.0
            while not done:
                action = env.action_space.sample()
                _, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                done = terminated or truncated

            print(
                f"  実演エピソード {ep}: 結果={info['status']}, "
                f"スコア={info['score']}, 総報酬={total_reward:+.1f}, "
                f"ステップ数={info['steps']}"
            )
            # 終了画面を少しだけ見せる（約1秒）
            for _ in range(60):
                env.render()
    finally:
        env.close()


if __name__ == "__main__":
    run_random_test(num_episodes=100, seed=42)
    run_visual_demo(num_episodes=2)
