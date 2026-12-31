"""A CLI utility helping to diagnose problems with
your Manim installation.

"""

from __future__ import annotations

import sys
import timeit

import click
import cloup

from manim.cli.checkhealth.checks import HEALTH_CHECKS, HealthCheckFunction

__all__ = ["checkhealth"]


@cloup.command(
    context_settings=None,
)
def checkhealth() -> None:
    """This subcommand checks whether Manim is installed correctly
    and has access to its required (and optional) system dependencies.
    """
    click.echo(f"Python executable: {sys.executable}\n")
    click.echo("Checking whether your installation of Manim Community is healthy...")
    failed_checks: list[HealthCheckFunction] = []

    for check in HEALTH_CHECKS:
        click.echo(f"- {check.description} ... ", nl=False)
        if any(
            failed_check.__name__ in check.skip_on_failed
            for failed_check in failed_checks
        ):
            click.secho("SKIPPED", fg="blue")
            continue
        check_result = check()
        if check_result:
            click.secho("PASSED", fg="green")
        else:
            click.secho("FAILED", fg="red")
            failed_checks.append(check)

    click.echo()

    if failed_checks:
        click.echo(
            "There are problems with your installation, "
            "here are some recommendations to fix them:"
        )
        for ind, failed_check in enumerate(failed_checks):
            click.echo(failed_check.recommendation)
            if ind + 1 < len(failed_checks):
                click.confirm("Continue with next recommendation?")

    else:  # no problems detected!
        click.echo("No problems detected, your installation seems healthy!")
        render_test_scene = click.confirm(
            "Would you like to render and preview a test scene?"
        )
        if render_test_scene:
            from manim._config import tempconfig
            from manim.animation.creation import Write
            from manim.animation.fading import FadeOut
            from manim.animation.logo import CreateManimBanner
            from manim.constants import DOWN, RIGHT, UP
            from manim.mobject.logo import ManimBanner
            from manim.mobject.text.tex_mobject import MathTex
            from manim.mobject.text.text_mobject import Text
            from manim.mobject.types.vectorized_mobject import VGroup
            from manim.scene.scene import Scene

            class CheckHealthDemo(Scene):
                def _inner_construct(self) -> None:
                    banner = ManimBanner().shift(UP * 0.5)
                    self.add(banner)
                    self.play(CreateManimBanner(banner))
                    self.wait(0.5)
                    self.play(banner.expand())
                    self.wait(0.5)
                    text_left = Text("All systems operational!")
                    formula_right = MathTex(r"\oint_{\gamma} f(z)~dz = 0")
                    text_tex_group = VGroup(text_left, formula_right)
                    text_tex_group.arrange(RIGHT, buff=1).next_to(banner, DOWN)
                    self.add(text_tex_group)
                    self.play(Write(text_tex_group))
                    self.wait(0.5)
                    self.play(
                        FadeOut(banner, shift=UP),
                        FadeOut(text_tex_group, shift=DOWN),
                    )
                    self.remove(banner, text_tex_group)

                def construct(self) -> None:
                    self.execution_time = timeit.timeit(self._inner_construct, number=1)

            with tempconfig({"preview": True, "disable_caching": True}):
                scene = CheckHealthDemo()
                scene.render()

                click.echo(f"Scene rendered in {scene.execution_time:.2f} seconds.")
