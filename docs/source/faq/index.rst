from manim import *
import random

# Настройка вертикального формата для YouTube Shorts (9:16)
config.pixel_width = 1080
config.pixel_height = 1920
config.frame_width = 9.0
config.frame_height = 16.0

class KidsCountingShorts(Scene):
    def construct(self):
        # 1. СОЗДАНИЕ ФОНА (Детская площадка и деревья)
        sky = Rectangle(width=9, height=16, fill_color="#87CEEB", fill_opacity=1, stroke_width=0)
        sun = Circle(radius=1.1, fill_color="#FFD700", fill_opacity=1, stroke_width=0).move_to([3.0, 6.2, 0])
        grass = Rectangle(width=9, height=5.5, fill_color="#66BB6A", fill_opacity=1, stroke_width=0).move_to([0, -5.25, 0])
        
        # Деревья по бокам
        left_trunk = Rectangle(width=0.45, height=2.2, fill_color="#795548", fill_opacity=1, stroke_width=0).move_to([-3.4, -2.0, 0])
        left_leaves = VGroup(
            Circle(radius=1.1, fill_color="#2E7D32", fill_opacity=1, stroke_width=0).move_to([-3.4, -0.5, 0]),
            Circle(radius=0.85, fill_color="#388E3C", fill_opacity=1, stroke_width=0).move_to([-2.7, -0.9, 0]),
            Circle(radius=0.85, fill_color="#388E3C", fill_opacity=1, stroke_width=0).move_to([-4.1, -0.9, 0]),
        )
        
        right_trunk = Rectangle(width=0.45, height=2.2, fill_color="#795548", fill_opacity=1, stroke_width=0).move_to([3.4, -2.0, 0])
        right_leaves = VGroup(
            Circle(radius=1.1, fill_color="#2E7D32", fill_opacity=1, stroke_width=0).move_to([3.4, -0.5, 0]),
            Circle(radius=0.85, fill_color="#388E3C", fill_opacity=1, stroke_width=0).move_to([2.7, -0.9, 0]),
            Circle(radius=0.85, fill_color="#388E3C", fill_opacity=1, stroke_width=0).move_to([4.1, -0.9, 0]),
        )

        # Простая горка на заднем плане
        slide_ladder = Line([-1.8, -2.6, 0], [-1.8, -0.6, 0], color="#FF7043", stroke_width=10)
        slide_ramp = Line([-1.8, -0.6, 0], [0.2, -2.6, 0], color="#FFCA28", stroke_width=14)

        background = VGroup(sky, sun, grass, slide_ladder, slide_ramp, left_trunk, left_leaves, right_trunk, right_leaves)
        self.add(background)

        # 2. ВСТУПЛЕНИЕ (0:00 - 0:03)
        intro_animal = Text("🐶", font_size=180).move_to([0, 1.5, 0])
        intro_box = RoundedRectangle(corner_radius=0.4, width=7.6, height=2.2, fill_color="#FFFFFF", fill_opacity=0.95, stroke_color="#FF9800", stroke_width=6).move_to([0, -4.8, 0])
        intro_text = Text("Let's count!\n(Давайте посчитаем!)", font_size=44, color="#333333", font="Arial", weight=BOLD).move_to(intro_box.get_center())

        self.play(FadeIn(intro_animal, shift=UP), FadeIn(intro_box), Write(intro_text), run_time=0.8)
        self.play(Wiggle(intro_animal), run_time=1.0)
        self.wait(0.8)
        self.play(FadeOut(intro_animal), FadeOut(intro_box), FadeOut(intro_text), run_time=0.4)

        # 3. ДАННЫЕ ДЛЯ СЧЕТА ОТ 0 ДО 10 (Животное, Цифра, Цвет, Англ. слово, Транскрипция)
        items = [
            ("🐱", "0", "#FFFFFF", "ZERO", "[зи́роу]"),
            ("🐥", "1", "#FF3B30", "ONE", "[уа́н]"),
            ("🐰", "2", "#007AFF", "TWO", "[ту]"),
            ("🐿️", "3", "#34C759", "THREE", "[фри / сри]"),
            ("🐻", "4", "#FFCC00", "FOUR", "[фо]"),
            ("🦊", "5", "#AF52DE", "FIVE", "[фа́йв]"),
            ("🐷", "6", "#FF9500", "SIX", "[сикс]"),
            ("🦒", "7", "#FF2D55", "SEVEN", "[сэ́вн]"),
            ("🐵", "8", "#5AC8FA", "EIGHT", "[эйт]"),
            ("🐘", "9", "#A2E635", "NINE", "[на́йн]"),
            ("🦜", "10", "#FFD700", "TEN", "[тэн]"),
        ]

        # Анимация каждой цифры
        for emoji, num, color, word, trans in items:
            # Животное
            animal = Text(emoji, font_size=170).move_to([0, 3.6, 0])
            
            # Деревянная табличка с разноцветной цифрой
            sign_board = RoundedRectangle(corner_radius=0.35, width=4.4, height=4.4, fill_color="#D7A86E", fill_opacity=1, stroke_color="#8D6E63", stroke_width=10).move_to([0, -0.2, 0])
            sign_stick = Rectangle(width=0.35, height=1.5, fill_color="#8D6E63", fill_opacity=1, stroke_width=0).move_to([0, -3.1, 0])
            
            # Темная обводка для светлых цифр (белой, желтой), чтобы хорошо читались
            number_text = Text(num, font_size=190, color=color, font="Arial", weight=BOLD).move_to(sign_board.get_center())
            number_text.set_stroke(color="#333333", width=4, background=True)
            
            sign_group = VGroup(sign_stick, sign_board, number_text)

            # Нижняя плашка с текстом и транскрипцией
            bottom_box = RoundedRectangle(corner_radius=0.4, width=7.8, height=2.2, fill_color="#FFFFFF", fill_opacity=0.95, stroke_color=color, stroke_width=8).move_to([0, -5.3, 0])
            word_label = Text(f"{word}  {trans}", font_size=52, color="#222222", font="Arial", weight=BOLD).move_to(bottom_box.get_center())
            bottom_group = VGroup(bottom_box, word_label)

            # Появление на экране
            self.play(
                GrowFromCenter(animal),
                FadeIn(sign_group, shift=UP),
                FadeIn(bottom_group, shift=UP),
                run_time=0.6
            )
            # Легкое покачивание персонажа
            self.play(Indicate(number_text, scale_factor=1.15), run_time=0.7)
            self.wait(1.1)
            
            # Исчезновение перед следующей цифрой
            self.play(
                FadeOut(animal),
                FadeOut(sign_group),
                FadeOut(bottom_group),
                run_time=0.35
            )

        # 4. ФИНАЛ И КОНФЕТТИ
        final_animals = Text("🐶 🐱 🐰 🐻 🦊 🐘", font_size=100).move_to([0, 1.5, 0])
        final_box = RoundedRectangle(corner_radius=0.4, width=7.6, height=2.2, fill_color="#FFFFFF", fill_opacity=0.95, stroke_color="#4CAF50", stroke_width=6).move_to([0, -4.8, 0])
        final_text = Text("Great job!\n(Отличная работа!)", font_size=46, color="#2E7D32", font="Arial", weight=BOLD).move_to(final_box.get_center())

        # Генерация разноцветного конфетти
        confetti = VGroup()
        colors = ["#FF3B30", "#FFCC00", "#34C759", "#007AFF", "#AF52DE", "#FF2D55"]
        for _ in range(60):
            dot = Dot(
                point=[random.uniform(-4.2, 4.2), random.uniform(2.0, 8.0), 0],
                radius=random.uniform(0.08, 0.16),
                color=random.choice(colors)
            )
            confetti.add(dot)

        self.play(FadeIn(final_animals, scale=0.8), FadeIn(final_box), Write(final_text), FadeIn(confetti), run_time=0.8)
        self.play(confetti.animate.shift(DOWN * 6), Wiggle(final_animals), run_time=2.2)
        self.wait(0.5)
