import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "page_name",
    ["index.html", "new-projects.html", "causal-dag.html", "activity-health-demo.html"],
)
def test_static_pages_keep_personal_site_navigation(page_name):
    html = (ROOT / page_name).read_text(encoding="utf-8")

    assert "Nick Rezaee" in html
    assert "Experience" in html
    assert "Skills" in html
    assert "Contact" in html


@pytest.mark.parametrize(
    "forbidden",
    [
        "Unable to load histogram.",
        "Sensor not found",
        "Home Assistant",
        "Saving DAG",
        "Choose from DAG",
        "Advanced results",
        "Effect estimate distribution",
        "effect distribution",
        "direction is uncertain",
        "Independent Variable",
        "Dependent Variable",
        "Mood Score",
    ],
)
def test_static_causal_dag_snapshot_excludes_removed_or_confusing_copy(forbidden):
    html = (ROOT / "causal-dag.html").read_text(encoding="utf-8")

    assert forbidden not in html


def test_static_causal_dag_snapshot_default_graph_is_panas_sleep_steps():
    html = (ROOT / "causal-dag.html").read_text(encoding="utf-8")
    labels = re.findall(r'<strong class="dag-node-title" data-node-title>(.*?)</strong>', html)
    edges = set(
        re.findall(
            r'name="edge_source" value="([^"]+)" data-edge-source>\s+<input name="edge_target" value="([^"]+)"',
            html,
        )
    )

    assert labels == ["PANAS Score (t-1)", "Sleep", "Steps", "PANAS Score"]
    assert edges == {
        ("derived.nick_r_mood_score_lag1", "sensor.nick_r_sleep_minutes_asleep"),
        ("derived.nick_r_mood_score_lag1", "sensor.nick_r_steps"),
        ("sensor.nick_r_sleep_minutes_asleep", "sensor.nick_r_mood_score"),
        ("sensor.nick_r_steps", "sensor.nick_r_mood_score"),
    }


def test_static_causal_dag_analysis_method_has_single_clear_recommended_selection():
    html = (ROOT / "causal-dag.html").read_text(encoding="utf-8")
    select_match = re.search(r'<select name="analysis_method" data-analysis-method>(.*?)</select>', html, flags=re.S)

    assert select_match is not None
    select_html = select_match.group(1)
    assert 'value="g_formula" selected' in select_html
    assert select_html.count("selected") == 1
    assert "Recommended: G-formula / outcome model" in select_html
    assert "Default" not in select_html
    assert "dag_auto" not in select_html


def test_app_javascript_uses_run_analysis_copy_instead_of_saving_dag_copy():
    script = (ROOT / "sleep_causal_app" / "static" / "app.js").read_text(encoding="utf-8")

    assert "Running analysis" in script
    assert "Saving DAG" not in script


def test_app_javascript_finishes_guide_after_guided_analysis_run():
    script = (ROOT / "sleep_causal_app" / "static" / "app.js").read_text(encoding="utf-8")

    assert "onboardingResumeAfterAnalysis = true" in script
    assert "if (onboardingResumeAfterAnalysis)" in script
    assert "finishOnboarding();" in script
    assert 'nextLabel: "Run Analysis"' in script


def test_onboarding_styles_use_spotlight_dot_without_card_triangle():
    css = (ROOT / "sleep_causal_app" / "static" / "styles.css").read_text(encoding="utf-8")

    assert ".onboarding-spotlight::after" in css
    assert re.search(r"\.onboarding-card::(?:before|after)", css) is None
    assert "onboardingClick" in css


def test_homepage_links_to_matching_academic_engineering_sections():
    homepage = (ROOT / "index.html").read_text(encoding="utf-8")
    engineering = (ROOT / "engineering.html").read_text(encoding="utf-8")

    for page in (homepage, engineering):
        assert 'href="academic.css"' in page

    for section in ("experience", "skills", "projects"):
        assert f'href="engineering.html#{section}"' in homepage
        assert f'<section id="{section}"' in engineering

    for removed in ("activity-health-demo.html", "causal-dag.html", "new-projects.html"):
        assert f'href="{removed}"' not in homepage


def test_static_causal_dag_advanced_controls_stay_under_closed_advanced_toggle():
    html = (ROOT / "causal-dag.html").read_text(encoding="utf-8")

    assert '<details class="sidebar-advanced-settings">' in html
    assert "<summary>Advanced</summary>" in html
    assert "<summary>Advanced</summary>" in html.split("Daily aggregate", 1)[0]
    assert "Daily aggregate" in html
    assert "From time" in html
    assert "To time" in html
