import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
STATIC_PAGES = [
    ROOT / "index.html",
    ROOT / "new-projects.html",
    ROOT / "causal-dag.html",
    ROOT / "activity-health-demo.html",
    ROOT / "business-simulation-cases.html",
]


class AssetParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.assets = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "link" and attributes.get("rel") == "stylesheet":
            self.assets.append(attributes.get("href", ""))
        if tag == "script" and attributes.get("src"):
            self.assets.append(attributes["src"])
        if tag == "a" and attributes.get("href"):
            self.links.append(attributes["href"])


def resolve_asset(page, asset):
    parsed = urlsplit(asset)
    if parsed.scheme or parsed.netloc:
        return None
    path = parsed.path
    if not path:
        return None
    if path.startswith("/"):
        return ROOT / path.lstrip("/")
    return page.parent / path


def test_static_pages_exist_and_reference_existing_assets():
    for page in STATIC_PAGES:
        assert page.exists(), f"{page.name} should exist"
        parser = AssetParser()
        parser.feed(page.read_text(encoding="utf-8"))

        for asset in parser.assets:
            resolved = resolve_asset(page, asset)
            if resolved is None:
                continue
            assert resolved.exists(), f"{page.name} references missing asset {asset}"


def test_static_pages_reference_existing_internal_links():
    for page in STATIC_PAGES:
        parser = AssetParser()
        parser.feed(page.read_text(encoding="utf-8"))

        for link in parser.links:
            resolved = resolve_asset(page, link)
            if resolved is None:
                continue
            assert resolved.exists(), f"{page.name} links to missing page {link}"


def test_activity_health_demo_has_synthetic_data_disclosure_and_local_assets():
    html = (ROOT / "activity-health-demo.html").read_text(encoding="utf-8")

    assert "Synthetic people and virtual step data only" in html
    assert "Nothing is sent or stored" in html
    assert 'src="activity-health-demo.js?v=20260720.4"' in html
    assert 'href="activity-health-demo.css?v=20260719.1"' in html
    assert "Day comparison" not in html


def test_new_projects_page_shows_four_equal_bubble_cards():
    html = (ROOT / "new-projects.html").read_text(encoding="utf-8")
    css = (ROOT / "style.css").read_text(encoding="utf-8")

    assert html.count('class="new-project-card') == 4
    assert 'href="activity-health-demo.html"' in html
    assert "Activity Health Insights" in html
    assert 'href="business-simulation-cases.html"' in html
    assert "Business Simulation Cases" in html
    assert 'href="motr/"' in html
    assert "Model Twin Randomization" in html
    assert 'href="style.css?v=20260807.1"' in html
    assert "grid-template-columns: repeat(3, minmax(0, 1fr));" in css
    assert ".health-bubble {\n  --bubble-color: #6d5dfc;\n}" in css
    assert ".sim-bubble {\n  --bubble-color: #0ea5e9;\n}" in css
    # Four cards sit in a 2x2 block only above the single-column breakpoint.
    assert "@media (min-width: 981px) {" in css


def test_business_simulation_cases_page_is_self_contained():
    html = (ROOT / "business-simulation-cases.html").read_text(encoding="utf-8")
    script = (ROOT / "business-simulation-cases.js").read_text(encoding="utf-8")

    assert 'href="business-simulation-cases.css?v=20260806.1"' in html
    assert 'src="business-simulation-cases.js?v=20260806.1"' in html
    assert "Fictional companies and synthetic data generated in your browser" in html
    assert "https://github.com/resace3/Simulation_Cases_book" in html

    # One case per notebook in the source repository.
    assert script.count("    {\n      id: \"ch") == 18
    # Nothing may leave the browser.
    assert "fetch(" not in script
    assert "XMLHttpRequest" not in script
    assert "localStorage" not in script


def test_new_projects_decorations_and_mobile_header_stay_in_viewport():
    html = (ROOT / "new-projects.html").read_text(encoding="utf-8")
    css = (ROOT / "style.css").read_text(encoding="utf-8")

    assert 'href="style.css?v=20260807.1"' in html

    orb_rule = css.split(".new-projects-hero::before {", 1)[1].split("}", 1)[0]
    assert "right: 0;" in orb_rule

    mobile_rules = css.split("@media (max-width: 680px) {", 1)[1]
    assert "grid-template-columns: 1fr;" in mobile_rules
    assert "grid-template-columns: repeat(3, minmax(0, 1fr));" in mobile_rules
    assert ".brand-group" in mobile_rules
    assert ".new-projects-badge" in mobile_rules


def test_activity_health_project_card_needle_matches_displayed_risk():
    html = (ROOT / "new-projects.html").read_text(encoding="utf-8")
    css = (ROOT / "style.css").read_text(encoding="utf-8")

    risk = float(re.search(r'class="health-mini-risk">([\d.]+)%', html).group(1))
    needle_rule = css.split(".health-mini-gauge i {", 1)[1].split("}", 1)[0]
    angle = float(re.search(r"transform: rotate\(([\d.]+)deg\);", needle_rule).group(1))

    assert angle == 180 + risk / 20 * 180
    assert 180 < angle < 270
    assert "transform-origin: left center;" in needle_rule


def test_page_transition_state_is_cleared_for_history_restores():
    script = (ROOT / "script.js").read_text(encoding="utf-8")

    assert "function resetPageTransition()" in script
    assert 'window.addEventListener("pagehide", resetPageTransition);' in script
    assert 'window.addEventListener("pageshow", resetPageTransition);' in script
    assert 'document.body.classList.remove("page-transition-out");' in script
    assert 'document.querySelectorAll(".page-transition-veil, .project-card-transition-clone")' in script
    assert 'document.querySelectorAll(".new-project-card.is-card-leaving")' in script
    assert "window.clearTimeout(transitionNavigationTimer);" in script
    assert 'document.body.classList.contains("page-transition-out")' in script

    for page_name in [
        "engineering.html",
        "new-projects.html",
        "activity-health-demo.html",
        "business-simulation-cases.html",
    ]:
        html = (ROOT / page_name).read_text(encoding="utf-8")
        assert 'src="script.js?v=20260720.1"' in html


def test_static_causal_dag_snapshot_intercepts_backend_histogram_calls():
    html = (ROOT / "causal-dag.html").read_text(encoding="utf-8")

    assert "window.personalWebsiteStaticDag = true" in html
    assert 'url.pathname === "/dag/node-histogram"' in html
    assert 'url.pathname === "/dag/autosave" || url.pathname === "/settings/autosave"' in html
    assert 'url.pathname === "/entities/search"' in html
    assert 'url.pathname === "/run"' in html
    assert "input instanceof URL" in html
    assert "document.documentElement.outerHTML" not in html


def test_static_causal_dag_snapshot_contains_analysis_result_payload():
    html = (ROOT / "causal-dag.html").read_text(encoding="utf-8")

    assert "staticAnalysisResultsDocument" in html
    assert 'data-analysis-results' in html
    assert "PANAS Score" in html
    assert "PANAS Score below 33" in html
    assert "Simulated daily PANAS summed score on a 10 to 50 scale" in html
    assert "value=\"33\"" in html
    assert "5.7" not in html
    assert "Mood score" not in html
    assert "Clinician summary" in html
    assert "Recommended: G-formula / outcome model" in html
    assert "Default (recommended): G-formula / outcome model" not in html
    assert "Already selected for this demo. Change only if you want a specific causal estimator." in html
    assert "Choose from DAG" not in html
    assert "PANAS Score (t-1)" in html
    assert "Sleep may contribute to current PANAS Score changes" in html
    assert "What the DAG says may cause what" in html
    assert "Prior PANAS Score may affect Sleep" in html
    assert "Prior PANAS Score may affect Steps" in html
    assert "Steps may contribute to current PANAS Score changes" in html
    assert "Show plots and technical details" in html
    assert "95% CI -0.54 to 1.99" in html
    assert "Predicted PANAS Score" in html
    assert "Estimated PANAS Score difference" in html
    assert "Advanced results" not in html
    assert "Effect estimate distribution" not in html
    assert "effect distribution" not in html
    assert "Sensor not found" not in html
    assert "Home Assistant" not in html


def test_static_causal_dag_sidebar_advanced_toggle_contains_aggregate_controls():
    html = (ROOT / "causal-dag.html").read_text(encoding="utf-8")

    assert "Simulated variable" in html
    assert '<details class="sidebar-advanced-settings">' in html
    assert "<summary>Advanced</summary>" in html
    assert html.index("<summary>Advanced</summary>") < html.index("Daily aggregate")
    assert html.index("Daily aggregate") < html.index("From time") < html.index("To time")
    assert "binary_sensor.pantry_door_window" not in html
    assert "sensor.nutribullet_plug_current" not in html


def test_static_causal_dag_snapshot_owns_static_analysis_submit_flow():
    html = (ROOT / "causal-dag.html").read_text(encoding="utf-8")

    assert "runStaticAnalysisInPage" in html
    assert 'document.addEventListener("submit", handleStaticAnalysisEvent, true)' in html
    assert 'document.addEventListener("click", handleStaticAnalysisEvent, true)' in html
    assert "event.stopImmediatePropagation()" in html
    assert "Running analysis" in html
    assert "Saving DAG" not in html


def test_static_causal_dag_snapshot_places_guide_button_before_title():
    html = (ROOT / "causal-dag.html").read_text(encoding="utf-8")

    guide_index = html.index('class="tab guide-tab brand-guide-tab"')
    title_index = html.index("<strong>N of 1 Causal Analysis Engine</strong>")

    assert guide_index < title_index
    assert '<span class="brand-mark">CAE</span>' not in html
    assert '<nav class="tabs" aria-label="Primary">' not in html
    assert ">Analysis</a>" not in html
    assert "Exposure (Independent)" in html
    assert "Outcome (Dependent)" in html
    assert "Independent Variable" not in html
    assert "Dependent Variable" not in html
    assert 'data-onboarding-skip>Skip "Guide Me"</button>' in html
