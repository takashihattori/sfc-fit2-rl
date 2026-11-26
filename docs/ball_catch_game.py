"""ball_catch_game.py

上から斜めに落ちてくるボールを、画面下部のパッドをキーボードで左右に動かして
受け取る「斜めボールキャッチ」ゲーム（Pygame プロトタイプ）。

操作方法:
  - ← / → キー（または A / D キー）: パッドを左右に移動
  - R キー: ゲームをリスタート
  - ESC キー: 終了

※ 将来的に Gymnasium 環境（gymnasium.Env）へ変換しやすいよう、
   ゲームの1ステップ更新処理（BallCatchGame.step）と描画処理（BallCatchGame.draw）を
   分けて実装しています。
"""

import os
import random
import sys
import pygame


def load_japanese_font(size: int) -> pygame.font.Font:
    """macOS, Windows, Linux で日本語が文字化けしないフォントを探して読み込む。"""
    candidates = [
        # macOS
        "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
        "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
        # Windows
        "C:\\Windows\\Fonts\\meiryo.ttc",
        "C:\\Windows\\Fonts\\YuGothM.ttc",
        "C:\\Windows\\Fonts\\yugothm.ttc",
        "C:\\Windows\\Fonts\\yu-gothic.ttc",
        "C:\\Windows\\Fonts\\msgothic.ttc",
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

    for name in ["hiraginosans", "meiryo", "yugothic", "msgothic", "notosanscjkjp"]:
        sys_font_path = pygame.font.match_font(name)
        if sys_font_path and os.path.exists(sys_font_path):
            try:
                return pygame.font.Font(sys_font_path, size)
            except Exception:
                continue

    return pygame.font.Font(None, size)


class BallCatchGame:
    """斜めボールキャッチゲームのロジックと描画を管理するクラス。"""

    # 画面・ゲーム設定
    WIDTH = 600
    HEIGHT = 500
    HUD_HEIGHT = 52
    FPS = 60

    # パッド設定
    PADDLE_WIDTH = 100
    PADDLE_HEIGHT = 16
    PADDLE_Y = HEIGHT - 44
    PADDLE_SPEED = 8.0

    # ボール設定
    BALL_RADIUS = 12
    BALL_VX_MIN = 2.5
    BALL_VX_MAX = 5.0
    BALL_VY_MIN = 4.0
    BALL_VY_MAX = 5.6

    # ルール設定
    INITIAL_LIVES = 3
    CLEAR_SCORE = 10

    # カラーパレット
    BG_COLOR = (15, 23, 42)
    GRID_COLOR = (30, 41, 59)
    HUD_BG_COLOR = (30, 41, 59)
    HUD_BORDER_COLOR = (71, 85, 105)
    TEXT_COLOR = (241, 245, 249)
    SUBTEXT_COLOR = (148, 163, 184)
    PADDLE_COLOR = (56, 189, 248)
    PADDLE_CATCH_COLOR = (74, 222, 128)
    BALL_COLOR = (251, 191, 36)
    BALL_OUTLINE_COLOR = (254, 243, 199)
    LIFE_ACTIVE_COLOR = (248, 113, 113)
    LIFE_EMPTY_COLOR = (71, 85, 105)

    def __init__(self):
        self.reset()

    def reset(self):
        """ゲームを初期状態に戻し、初期状態タプルを返す。"""
        self.paddle_x = (self.WIDTH - self.PADDLE_WIDTH) / 2.0
        self.score = 0
        self.lives = self.INITIAL_LIVES
        self.total_balls = 0
        self.step_count = 0
        self.status = "PLAYING"  # "PLAYING", "CLEAR", "GAMEOVER"

        # 視覚エフェクト用
        self.trail = []
        self.effect_timer = 0
        self.effect_type = None  # "CATCH" or "MISS"
        self.effect_text = ""
        self.effect_pos = (self.WIDTH // 2, self.HEIGHT // 2)

        self._spawn_ball()
        return self.get_state()

    def _spawn_ball(self):
        """画面上部のランダムな位置から、斜め下向きにボールを出現させる。"""
        margin = self.BALL_RADIUS + 20
        self.ball_x = random.uniform(margin, self.WIDTH - margin)
        self.ball_y = float(self.HUD_HEIGHT + self.BALL_RADIUS + 8)

        direction = random.choice([-1.0, 1.0])
        self.ball_vx = direction * random.uniform(self.BALL_VX_MIN, self.BALL_VX_MAX)
        self.ball_vy = random.uniform(self.BALL_VY_MIN, self.BALL_VY_MAX)
        self.trail = []
        self.total_balls += 1

    def get_state(self):
        """現在のゲーム状態（パッド位置、ボール位置・速度）を返す。"""
        return (
            self.paddle_x,
            self.ball_x,
            self.ball_y,
            self.ball_vx,
            self.ball_vy,
        )

    def step(self, action: int):
        """ゲームを1ステップ進める。

        Args:
            action: 0 = 左移動, 1 = 静止, 2 = 右移動

        Returns:
            (state, reward, done, info)
        """
        if self.status != "PLAYING":
            return self.get_state(), 0.0, True, {"status": self.status}

        self.step_count += 1
        reward = 0.0
        event = None

        # エフェクトタイマーの更新
        if self.effect_timer > 0:
            self.effect_timer -= 1
            if self.effect_timer == 0:
                self.effect_type = None

        # 1. パッドの移動（画面端でクランプ）
        if action == 0:
            self.paddle_x -= self.PADDLE_SPEED
        elif action == 2:
            self.paddle_x += self.PADDLE_SPEED

        self.paddle_x = max(0.0, min(self.WIDTH - self.PADDLE_WIDTH, self.paddle_x))

        # 2. ボールの軌跡記録と移動
        self.trail.append((self.ball_x, self.ball_y))
        if len(self.trail) > 10:
            self.trail.pop(0)

        self.ball_x += self.ball_vx
        self.ball_y += self.ball_vy

        # 3. 左右の壁での跳ね返り（反射）
        if self.ball_x - self.BALL_RADIUS <= 0:
            self.ball_x = float(self.BALL_RADIUS)
            self.ball_vx = abs(self.ball_vx)
        elif self.ball_x + self.BALL_RADIUS >= self.WIDTH:
            self.ball_x = float(self.WIDTH - self.BALL_RADIUS)
            self.ball_vx = -abs(self.ball_vx)

        # 4. パッドとの当たり判定（円と長方形の交差判定）
        paddle_left = self.paddle_x
        paddle_right = self.paddle_x + self.PADDLE_WIDTH
        paddle_top = float(self.PADDLE_Y)
        paddle_bottom = float(self.PADDLE_Y + self.PADDLE_HEIGHT)

        closest_x = max(paddle_left, min(self.ball_x, paddle_right))
        closest_y = max(paddle_top, min(self.ball_y, paddle_bottom))
        dx = self.ball_x - closest_x
        dy = self.ball_y - closest_y

        if dx * dx + dy * dy <= self.BALL_RADIUS * self.BALL_RADIUS:
            # キャッチ成功
            self.score += 1
            reward = 1.0
            event = "CATCH"
            self.effect_type = "CATCH"
            self.effect_timer = 24
            self.effect_text = "CATCH! +1"
            self.effect_pos = (
                int(max(60, min(self.WIDTH - 60, self.ball_x))),
                self.PADDLE_Y - 26,
            )

            if self.score >= self.CLEAR_SCORE:
                self.status = "CLEAR"
            else:
                self._spawn_ball()

        # 5. 画面下端への落下判定（ミス）
        elif self.ball_y - self.BALL_RADIUS > self.HEIGHT:
            self.lives -= 1
            reward = -1.0
            event = "MISS"
            self.effect_type = "MISS"
            self.effect_timer = 28
            self.effect_text = "MISS!"
            self.effect_pos = (
                int(max(60, min(self.WIDTH - 60, self.ball_x))),
                self.HEIGHT - 70,
            )

            if self.lives <= 0:
                self.status = "GAMEOVER"
            else:
                self._spawn_ball()

        done = self.status != "PLAYING"
        info = {
            "status": self.status,
            "score": self.score,
            "lives": self.lives,
            "event": event,
        }
        return self.get_state(), reward, done, info

    def draw(self, screen: pygame.Surface, fonts: dict):
        """現在のゲーム状態を画面に描画する。"""
        # 背景と補助グリッド
        screen.fill(self.BG_COLOR)
        for gx in range(60, self.WIDTH, 60):
            pygame.draw.line(screen, self.GRID_COLOR, (gx, self.HUD_HEIGHT), (gx, self.HEIGHT), 1)
        for gy in range(self.HUD_HEIGHT + 60, self.HEIGHT, 60):
            pygame.draw.line(screen, self.GRID_COLOR, (0, gy), (self.WIDTH, gy), 1)

        # ミス時の赤い下部フラッシュ
        if self.effect_type == "MISS" and self.effect_timer > 0:
            flash_surf = pygame.Surface((self.WIDTH, 70), pygame.SRCALPHA)
            alpha = int(120 * (self.effect_timer / 28))
            flash_surf.fill((239, 68, 68, alpha))
            screen.blit(flash_surf, (0, self.HEIGHT - 70))

        # ボールの軌跡（トレイル）
        for i, (tx, ty) in enumerate(self.trail):
            ratio = (i + 1) / (len(self.trail) + 1)
            r = max(2, int(self.BALL_RADIUS * 0.75 * ratio))
            trail_surf = pygame.Surface((r * 2 + 2, r * 2 + 2), pygame.SRCALPHA)
            alpha = int(130 * ratio)
            pygame.draw.circle(trail_surf, (251, 191, 36, alpha), (r + 1, r + 1), r)
            screen.blit(trail_surf, (int(tx) - r - 1, int(ty) - r - 1))

        # ボール本体
        if self.status == "PLAYING":
            bx, by = int(self.ball_x), int(self.ball_y)
            pygame.draw.circle(screen, self.BALL_COLOR, (bx, by), self.BALL_RADIUS)
            pygame.draw.circle(screen, self.BALL_OUTLINE_COLOR, (bx, by), self.BALL_RADIUS, 2)

        # パッド本体
        paddle_color = (
            self.PADDLE_CATCH_COLOR
            if self.effect_type == "CATCH" and self.effect_timer > 12
            else self.PADDLE_COLOR
        )
        paddle_rect = pygame.Rect(
            int(self.paddle_x),
            self.PADDLE_Y,
            self.PADDLE_WIDTH,
            self.PADDLE_HEIGHT,
        )
        pygame.draw.rect(screen, paddle_color, paddle_rect, border_radius=8)
        pygame.draw.rect(screen, (224, 242, 254), paddle_rect, width=2, border_radius=8)

        # キャッチ / ミスのフローティングメッセージ
        if self.effect_timer > 0 and self.effect_text:
            msg_color = (74, 222, 128) if self.effect_type == "CATCH" else (248, 113, 113)
            msg_surf = fonts["medium"].render(self.effect_text, True, msg_color)
            offset_y = int((28 - self.effect_timer) * 0.7)
            msg_rect = msg_surf.get_rect(
                center=(self.effect_pos[0], self.effect_pos[1] - offset_y)
            )
            screen.blit(msg_surf, msg_rect)

        # 上部 HUD バー
        pygame.draw.rect(screen, self.HUD_BG_COLOR, (0, 0, self.WIDTH, self.HUD_HEIGHT))
        pygame.draw.line(
            screen,
            self.HUD_BORDER_COLOR,
            (0, self.HUD_HEIGHT),
            (self.WIDTH, self.HUD_HEIGHT),
            2,
        )

        # スコア表示
        score_surf = fonts["medium"].render(
            f"スコア: {self.score} / {self.CLEAR_SCORE}", True, self.TEXT_COLOR
        )
        screen.blit(score_surf, (16, 14))

        # ライフ表示（アイコン）
        life_label = fonts["medium"].render("ライフ:", True, self.TEXT_COLOR)
        screen.blit(life_label, (190, 14))
        for i in range(self.INITIAL_LIVES):
            cx = 268 + i * 24
            cy = 26
            color = self.LIFE_ACTIVE_COLOR if i < self.lives else self.LIFE_EMPTY_COLOR
            pygame.draw.circle(screen, color, (cx, cy), 8)
            if i < self.lives:
                pygame.draw.circle(screen, (254, 202, 202), (cx - 2, cy - 2), 2)

        # 操作説明（右寄せ）
        ctrl_surf = fonts["small"].render("←→ / A・D: 移動  R: やり直し", True, self.SUBTEXT_COLOR)
        ctrl_rect = ctrl_surf.get_rect(right=self.WIDTH - 14, centery=self.HUD_HEIGHT // 2)
        screen.blit(ctrl_surf, ctrl_rect)

        # ゲームクリア / ゲームオーバーのオーバーレイ
        if self.status != "PLAYING":
            overlay = pygame.Surface((self.WIDTH, self.HEIGHT), pygame.SRCALPHA)
            overlay.fill((15, 23, 42, 185))
            screen.blit(overlay, (0, 0))

            card = pygame.Rect(90, 150, self.WIDTH - 180, 200)
            pygame.draw.rect(screen, (30, 41, 59), card, border_radius=14)
            border_col = (74, 222, 128) if self.status == "CLEAR" else (248, 113, 113)
            pygame.draw.rect(screen, border_col, card, width=3, border_radius=14)

            if self.status == "CLEAR":
                title_text = "ゲームクリア！"
                sub_text = f"{self.CLEAR_SCORE} 個のボールをキャッチしました！"
            else:
                title_text = "ゲームオーバー"
                sub_text = f"最終スコア: {self.score} / {self.CLEAR_SCORE}"

            title_surf = fonts["large"].render(title_text, True, border_col)
            title_rect = title_surf.get_rect(center=(self.WIDTH // 2, 202))
            screen.blit(title_surf, title_rect)

            sub_surf = fonts["medium"].render(sub_text, True, self.TEXT_COLOR)
            sub_rect = sub_surf.get_rect(center=(self.WIDTH // 2, 252))
            screen.blit(sub_surf, sub_rect)

            hint_surf = fonts["small"].render(
                "R キーでリスタート  /  ESC キーで終了", True, self.SUBTEXT_COLOR
            )
            hint_rect = hint_surf.get_rect(center=(self.WIDTH // 2, 304))
            screen.blit(hint_surf, hint_rect)


def main():
    """Pygame ウィンドウを起動し、人間のキーボード操作でゲームを実行する。"""
    pygame.init()
    screen = pygame.display.set_mode((BallCatchGame.WIDTH, BallCatchGame.HEIGHT))
    pygame.display.set_caption("斜めボールキャッチ（ミニプロジェクト プロトタイプ例）")
    clock = pygame.time.Clock()

    fonts = {
        "large": load_japanese_font(32),
        "medium": load_japanese_font(18),
        "small": load_japanese_font(13),
    }

    game = BallCatchGame()
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    game.reset()

        # キー入力を行動番号（0: 左, 1: 静止, 2: 右）に変換
        keys = pygame.key.get_pressed()
        move_left = keys[pygame.K_LEFT] or keys[pygame.K_a]
        move_right = keys[pygame.K_RIGHT] or keys[pygame.K_d]

        if move_left and not move_right:
            action = 0
        elif move_right and not move_left:
            action = 2
        else:
            action = 1

        game.step(action)
        game.draw(screen, fonts)
        pygame.display.flip()
        clock.tick(BallCatchGame.FPS)

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()
